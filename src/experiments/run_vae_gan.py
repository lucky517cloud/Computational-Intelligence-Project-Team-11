"""Train ONE VAE-GAN run from configs/vae_gan.yaml (ready for Google Colab).

Uses the two Google Drive folders by default:
  - Dataset & splits: /content/drive/MyDrive/CI Images (auto-falls back to "CI images")
  - Checkpoints/runs: /content/drive/MyDrive/CI Project Checkpoints

Usage (from repository root on Colab after mounting Google Drive):
    python -m src.experiments.run_vae_gan
    python -m src.experiments.run_vae_gan --run_name vaegan_adv10 --adv_weight 10
    python -m src.experiments.run_vae_gan --run_name vaegan_adv50 --adv_weight 50 --disc_lr 0.0001
    python -m src.experiments.run_vae_gan --run_name vaegan_fm --feat_weight 10 --enable_fid_monitor

Only TRAIN and VAL are loaded. TEST indices are never read here.
Every run (including failed or NaN-aborted runs) writes a JSON record to
results/runs/<run_name>.json and mirrors a copy to Drive if available.
"""
import argparse
import json
import math
import os
import shutil
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
import yaml
from tensorflow import keras

from src.experiments.run_vae import (
    BetaWarmup,
    count_active_units,
    find_images_key,
    git_commit_hash,
    gpu_name,
    peak_gpu_memory_mb,
    read_index_file,
    reset_gpu_memory_stats,
    sha256_of_file,
    to_minus1_1,
    write_record,
)
from src.models.vae_gan.vae_gan import VAEGAN


# ---------------------------------------------------------------------------
# Command-line arguments & config loading
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Train one VAE-GAN run.")
    parser.add_argument("--config", default="configs/vae_gan.yaml", help="path to YAML config")
    parser.add_argument("--run_name", default=None, help="override run_name")
    parser.add_argument("--member", default=None, help="override member")
    parser.add_argument("--seed", type=int, default=None, help="override random seed")

    # Data & checkpoint path overrides (helpful for Colab or local tests)
    parser.add_argument("--dataset_path", default=None, help="override subset_64.npz path")
    parser.add_argument("--splits_dir", default=None, help="override splits folder path")
    parser.add_argument("--init_vae_weights", default=None, help="M1 VAE .weights.h5 path (use 'none' for scratch)")
    parser.add_argument("--skip_init_hash_check", action="store_true", help="skip SHA-256 check on M1 init weights")
    parser.add_argument("--checkpoint_dir", default=None, help="override checkpoint directory")
    parser.add_argument("--runs_dir", default=None, help="override local runs directory")
    parser.add_argument("--drive_runs_dir", default=None, help="override Drive runs mirror directory (use 'none' to disable)")
    parser.add_argument("--figures_dir", default=None, help="override figures directory")

    # Loss & stability knob overrides
    parser.add_argument("--latent_dim", type=int, default=None, help="override latent_dim")
    parser.add_argument("--beta", type=float, default=None, help="override KL beta")
    parser.add_argument("--recon_weight", type=float, default=None, help="override reconstruction weight")
    parser.add_argument("--adv_weight", type=float, default=None, help="override Hinge adversarial weight")
    parser.add_argument("--feat_weight", type=float, default=None, help="override discriminator feature-matching weight")
    parser.add_argument("--disc_warmup_epochs", type=int, default=None, help="epochs with adv_weight=0")
    parser.add_argument("--adv_warmup_epochs", type=int, default=None, help="epochs to ramp adv_weight")
    parser.add_argument("--use_spectral_norm", action=argparse.BooleanOptionalAction, default=None,
                        help="--use_spectral_norm or --no-use_spectral_norm")
    parser.add_argument("--use_prior_samples", action=argparse.BooleanOptionalAction, default=None,
                        help="--use_prior_samples or --no-use_prior_samples")
    parser.add_argument("--disc_dropout", type=float, default=None, help="override discriminator dropout")

    # Training overrides
    parser.add_argument("--epochs", type=int, default=None, help="override number of epochs")
    parser.add_argument("--batch_size", type=int, default=None, help="override batch size")
    parser.add_argument("--vae_lr", type=float, default=None, help="override VAE Adam learning rate")
    parser.add_argument("--disc_lr", type=float, default=None, help="override Discriminator Adam learning rate")
    parser.add_argument("--disc_steps", type=int, default=None, help="override disc_steps_per_vae_step")
    parser.add_argument("--grad_clip_norm", type=float, default=None, help="override global-norm grad clip")
    parser.add_argument("--enable_fid_monitor", action=argparse.BooleanOptionalAction, default=None,
                        help="enable/disable Member 1 FID monitor (src/evaluation/fid_monitor.py)")
    parser.add_argument("--fid_every_epochs", type=int, default=None,
                        help="evaluate FID monitor every N epochs (default from config)")
    parser.add_argument("--fid_cache_path", default=None,
                        help="path to Member 1's fid_real_stats_train.npz cache")
    parser.add_argument("--fid_out_csv", default=None,
                        help="output CSV path for FID-during-training points")
    parser.add_argument("--fresh", action="store_true",
                        help="ignore previous backup/history and start cleanly from epoch 1")
    return parser.parse_args()


def load_config(args):
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if args.run_name is not None:
        cfg["run_name"] = args.run_name
    if args.member is not None:
        cfg["member"] = args.member
    if args.seed is not None:
        cfg["seed"] = args.seed

    if args.dataset_path is not None:
        cfg["data"]["dataset_path"] = args.dataset_path
    if args.splits_dir is not None:
        cfg["data"]["splits_dir"] = args.splits_dir
    if args.init_vae_weights is not None:
        cfg["model"]["init_vae_weights"] = None if args.init_vae_weights.lower() == "none" else args.init_vae_weights
    if args.checkpoint_dir is not None:
        cfg["output"]["checkpoint_dir"] = args.checkpoint_dir
    if args.runs_dir is not None:
        cfg["output"]["runs_dir"] = args.runs_dir
    if args.drive_runs_dir is not None:
        cfg["output"]["drive_runs_dir"] = None if args.drive_runs_dir.lower() == "none" else args.drive_runs_dir
    if args.figures_dir is not None:
        cfg["output"]["figures_dir"] = args.figures_dir

    if args.latent_dim is not None:
        cfg["model"]["latent_dim"] = args.latent_dim
    if args.beta is not None:
        cfg["model"]["beta"] = args.beta
    if args.use_spectral_norm is not None:
        cfg["model"]["use_spectral_norm"] = args.use_spectral_norm
    if args.disc_dropout is not None:
        cfg["model"]["disc_dropout"] = args.disc_dropout

    if args.recon_weight is not None:
        cfg["loss"]["recon_weight"] = args.recon_weight
    if args.adv_weight is not None:
        cfg["loss"]["adv_weight"] = args.adv_weight
    if args.feat_weight is not None:
        cfg["loss"]["feat_weight"] = args.feat_weight
    if args.disc_warmup_epochs is not None:
        cfg["loss"]["disc_warmup_epochs"] = args.disc_warmup_epochs
    if args.adv_warmup_epochs is not None:
        cfg["loss"]["adv_warmup_epochs"] = args.adv_warmup_epochs
    if args.use_prior_samples is not None:
        cfg["loss"]["use_prior_samples"] = args.use_prior_samples

    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["training"]["batch_size"] = args.batch_size
    if args.vae_lr is not None:
        cfg["training"]["vae_learning_rate"] = args.vae_lr
    if args.disc_lr is not None:
        cfg["training"]["disc_learning_rate"] = args.disc_lr
    if args.disc_steps is not None:
        cfg["training"]["disc_steps_per_vae_step"] = args.disc_steps
    if args.grad_clip_norm is not None:
        cfg["training"]["grad_clip_norm"] = args.grad_clip_norm
    if args.enable_fid_monitor is not None:
        cfg["training"]["fid_monitor_enabled"] = args.enable_fid_monitor
    if args.fid_every_epochs is not None:
        cfg["training"]["fid_every_epochs"] = args.fid_every_epochs
    if args.fid_cache_path is not None:
        cfg["training"]["fid_cache_path"] = args.fid_cache_path
    if args.fid_out_csv is not None:
        cfg["training"]["fid_out_csv"] = args.fid_out_csv

    return cfg


# ---------------------------------------------------------------------------
# Drive path resolution & dataset loading (TRAIN and VAL only)
# ---------------------------------------------------------------------------

def resolve_drive_path(path):
    """Resolve Google Drive path, handling both 'CI Images' and 'CI images'."""
    if not path or os.path.exists(path):
        return path
    for src, dst in [("CI Images", "CI images"), ("CI images", "CI Images")]:
        if src in path:
            alt = path.replace(src, dst, 1)
            if os.path.exists(alt):
                print(f"Resolved Drive path '{path}' -> '{alt}'")
                return alt
    return path


def load_data(cfg):
    """Load TRAIN and VAL images in [-1, 1] float32 plus uint8 TRAIN for FIDMonitor.

    Never loads TEST indices. Keeping raw uint8 TRAIN preserves the exact checksum
    (stamp) expected by Member 1's cached fid_real_stats_train.npz.
    """
    d = cfg["data"]
    dataset_path = resolve_drive_path(d["dataset_path"])
    splits_dir = resolve_drive_path(d["splits_dir"])

    train_idx = read_index_file(os.path.join(splits_dir, d["train_indices"]))
    val_idx = read_index_file(os.path.join(splits_dir, d["val_indices"]))
    if len(set(train_idx) & set(val_idx)) > 0:
        raise ValueError("TRAIN and VAL indices overlap")

    # Copy NPZ to local Colab /tmp cache if reading from Drive (much faster I/O)
    load_path = dataset_path
    if dataset_path.startswith("/content/drive/") and os.path.exists(dataset_path):
        local_cache = os.path.join("/tmp", os.path.basename(dataset_path))
        if not os.path.exists(local_cache):
            print(f"Caching {dataset_path} -> {local_cache} for faster loading...")
            shutil.copy2(dataset_path, local_cache)
        load_path = local_cache

    with np.load(load_path) as npz:
        key = find_images_key(npz, d.get("images_key"))
        print(f"Using image array '{key}' from {load_path}")
        raw_images = npz[key]

    if raw_images.ndim != 4 or tuple(raw_images.shape[1:]) != (64, 64, 3):
        raise ValueError(f"expected (N, 64, 64, 3), got {raw_images.shape}")

    if raw_images.dtype == np.uint8:
        x_train_uint8 = raw_images[train_idx].copy()
        x_train = to_minus1_1(x_train_uint8)
        x_val = to_minus1_1(raw_images[val_idx])
    else:
        if raw_images.min() < -1.001 or raw_images.max() > 1.001:
            raise ValueError("images must be scaled to [-1, 1]")
        x_train = raw_images[train_idx].astype("float32")
        x_val = raw_images[val_idx].astype("float32")
        x_train_uint8 = np.clip(np.rint((x_train + 1.0) * 127.5), 0, 255).astype(np.uint8)

    del raw_images
    print(f"Loaded TRAIN {x_train.shape}, VAL {x_val.shape} (TEST untouched)")
    return x_train, x_val, x_train_uint8


# ---------------------------------------------------------------------------
# Schedules & training callbacks
# ---------------------------------------------------------------------------

def warmup_adv_weight(epoch, target_weight, disc_warmup_epochs, adv_warmup_epochs):
    """Compute adversarial weight for 0-based epoch index.

    - Epochs 0 .. disc_warmup_epochs - 1: 0.0 (D catches up to M1 VAE weights)
    - Next adv_warmup_epochs: linear ramp 0 -> target_weight
    - Thereafter: target_weight
    """
    if epoch < disc_warmup_epochs:
        return 0.0
    if adv_warmup_epochs <= 0:
        return float(target_weight)
    ramp_step = epoch - disc_warmup_epochs + 1
    return float(target_weight * min(1.0, ramp_step / adv_warmup_epochs))


class AdversarialWarmup(keras.callbacks.Callback):
    """Schedules model.adv_weight per epoch during warm-up."""

    def __init__(self, target_weight, disc_warmup_epochs=1, adv_warmup_epochs=5):
        super().__init__()
        self.target_weight = float(target_weight)
        self.disc_warmup_epochs = int(disc_warmup_epochs)
        self.adv_warmup_epochs = int(adv_warmup_epochs)

    def on_epoch_begin(self, epoch, logs=None):
        w = warmup_adv_weight(
            epoch, self.target_weight, self.disc_warmup_epochs, self.adv_warmup_epochs
        )
        self.model.adv_weight.assign(w)

    def on_train_end(self, logs=None):
        self.model.adv_weight.assign(self.target_weight)


class FailureDetector(keras.callbacks.Callback):
    """Stops training cleanly on NaN/Inf so failed runs are still logged & plotted."""

    def __init__(self):
        super().__init__()
        self.failed_reason = None

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        for k, v in logs.items():
            if v is None or not math.isfinite(float(v)):
                self.failed_reason = f"non_finite_metric_{k}_at_epoch_{epoch + 1}"
                print(f"[FailureDetector] Stopping early: {self.failed_reason}")
                self.model.stop_training = True
                return


class PerEpochRecordLogger(keras.callbacks.Callback):
    """Flushes per-epoch metrics and cumulative time to JSON (and Drive) every epoch.

    Prevents losing earlier epochs' curves if Google Colab disconnects mid-run
    and later resumes via BackupAndRestore.
    """

    def __init__(self, record, record_path, drive_runs_dir, previous_time, session_start):
        super().__init__()
        self.record = record
        self.record_path = record_path
        self.drive_runs_dir = drive_runs_dir
        self.previous_time = float(previous_time)
        self.session_start = float(session_start)

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        hist = self.record.setdefault("history", {})
        for k, v in logs.items():
            if v is None:
                continue
            series = hist.setdefault(k, [])
            val = float(v)
            if epoch < len(series):
                series[epoch] = val
            else:
                series.append(val)
        self.record["training_time_sec"] = self.previous_time + (time.time() - self.session_start)
        write_record(self.record_path, self.record)
        mirror_record_to_drive(self.record_path, self.drive_runs_dir)


class SampleGridLogger(keras.callbacks.Callback):
    """Saves a side-by-side grid of VAL reconstructions and prior samples."""

    def __init__(self, x_val_sample, out_dir, run_name, every_epochs=5, seed=42):
        super().__init__()
        self.x_val_sample = x_val_sample[:8]
        self.out_dir = out_dir
        self.run_name = run_name
        self.every_epochs = int(every_epochs)
        self.fixed_z = None
        self.seed = seed

    def on_train_begin(self, logs=None):
        rng = tf.random.Generator.from_seed(self.seed)
        self.fixed_z = rng.normal((8, self.model.latent_dim))

    def _save_grid(self, tag):
        os.makedirs(self.out_dir, exist_ok=True)
        x_hat, _, _ = self.model(self.x_val_sample, training=False)
        x_prior = self.model.decode(self.fixed_z)

        def to_01(arr):
            return np.clip((np.asarray(arr) + 1.0) * 0.5, 0.0, 1.0)

        rows = [
            ("VAL Real", to_01(self.x_val_sample)),
            ("VAL Recon", to_01(x_hat)),
            ("Prior Samples", to_01(x_prior)),
        ]
        n = len(self.x_val_sample)
        fig, axes = plt.subplots(3, n, figsize=(n * 1.5, 4.8))
        for r, (label, imgs) in enumerate(rows):
            for c in range(n):
                axes[r, c].imshow(imgs[c])
                axes[r, c].axis("off")
            axes[r, 0].set_title(label, fontsize=9, loc="left")
        fig.suptitle(f"{self.run_name} — {tag}", fontsize=11)
        plt.tight_layout()
        out_path = os.path.join(self.out_dir, f"{self.run_name}_{tag}.png")
        plt.savefig(out_path, dpi=130)
        plt.close(fig)

    def on_epoch_end(self, epoch, logs=None):
        if self.every_epochs > 0 and ((epoch + 1) % self.every_epochs == 0 or epoch == 0):
            self._save_grid(f"epoch_{epoch + 1:03d}")


def build_m1_fid_callbacks(model, x_train_uint8, cfg, fresh=False):
    """Create Member 1's FIDMonitor and fixed-noise SampleGridLogger callbacks.

    Uses src/evaluation/fid_monitor.py directly so all monitor FID/KID values
    share the exact project InceptionV3 pipeline and cached TRAIN statistics.
    """
    t, o = cfg["training"], cfg["output"]
    if not t.get("fid_monitor_enabled", False):
        return None, None

    from src.evaluation.fid_monitor import (
        FIDMonitor,
        SampleGridLogger as M1SampleGridLogger,
        make_prior_generator,
    )

    out_csv = t.get("fid_out_csv", "results/fid_during_training.csv")
    if fresh and os.path.exists(out_csv):
        os.remove(out_csv)

    cache_path = resolve_drive_path(
        t.get("fid_cache_path", "/content/drive/MyDrive/CI Project Checkpoints/fid_real_stats_train.npz")
    )
    gen_fid = make_prior_generator(
        model.decoder,
        latent_dim=model.latent_dim,
        n=int(t.get("fid_num_samples", 2048)),
        seed=0,
    )
    gen_grid = make_prior_generator(
        model.decoder,
        latent_dim=model.latent_dim,
        n=64,
        seed=1,
    )
    fid_mon = FIDMonitor(
        gen_fid,
        x_train_uint8,
        out_csv=out_csv,
        cache_path=cache_path,
        every_n_epochs=int(t.get("fid_every_epochs", 5)),
        total_epochs=int(t["epochs"]),
        batch_size=int(t.get("fid_batch_size", 32)),
    )
    m1_grid = M1SampleGridLogger(
        gen_grid,
        out_dir=os.path.join(o["figures_dir"], "sample_grids"),
        every_n_epochs=int(t.get("sample_grid_every", 5)),
        total_epochs=int(t["epochs"]),
    )
    print(
        f"[FIDMonitor] Connected (cache={cache_path}, every={fid_mon.every} epochs, "
        f"n_gen={t.get('fid_num_samples', 2048)}, real_stats_sec={fid_mon.real_stats_seconds:.1f}s)"
    )
    return fid_mon, m1_grid


# ---------------------------------------------------------------------------
# Plotting & Drive mirror helpers
# ---------------------------------------------------------------------------

def plot_vaegan_losses(history, out_path, run_name):
    """Save 4-panel training curves for VAE-GAN diagnostics."""
    if not history or "recon" not in history:
        return None
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    epochs = list(range(1, len(history["recon"]) + 1))

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    # Panel 1: Reconstruction & MSE_01
    ax = axes[0, 0]
    ax.plot(epochs, history["recon"], label="train recon")
    if "val_recon" in history:
        ax.plot(epochs, history["val_recon"], label="val recon")
    ax.set_title("Reconstruction Loss (Pixel SSE)")
    ax.set_xlabel("Epoch")
    ax.legend()
    ax.grid(alpha=0.3)

    # Panel 2: KL & neg_elbo
    ax = axes[0, 1]
    if "kl" in history:
        ax.plot(epochs, history["kl"], label="train kl")
    if "val_kl" in history:
        ax.plot(epochs, history["val_kl"], label="val kl")
    if "val_neg_elbo" in history:
        ax.plot(epochs, history["val_neg_elbo"], label="val neg_elbo", linestyle="--")
    ax.set_title("KL Divergence & Neg. ELBO")
    ax.set_xlabel("Epoch")
    ax.legend()
    ax.grid(alpha=0.3)

    # Panel 3: Discriminator & Generator Hinge losses
    ax = axes[1, 0]
    if "d_loss" in history:
        ax.plot(epochs, history["d_loss"], label="train d_loss")
    if "val_d_loss" in history:
        ax.plot(epochs, history["val_d_loss"], label="val d_loss", linestyle="--")
    if "g_adv" in history:
        ax.plot(epochs, history["g_adv"], label="train g_adv")
    ax.set_title("Adversarial Hinge Losses (D & G)")
    ax.set_xlabel("Epoch")
    ax.legend()
    ax.grid(alpha=0.3)

    # Panel 4: D(real) vs D(fake) scores with +/-1 Hinge margins
    ax = axes[1, 1]
    if "d_real_score" in history:
        ax.plot(epochs, history["d_real_score"], label="D(real)")
    if "d_fake_score" in history:
        ax.plot(epochs, history["d_fake_score"], label="D(fake)")
    ax.axhline(1.0, color="gray", linestyle=":", linewidth=1, label="Hinge margin (+1/-1)")
    ax.axhline(-1.0, color="gray", linestyle=":", linewidth=1)
    ax.set_title("Discriminator Logit Scores")
    ax.set_xlabel("Epoch")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.suptitle(f"VAE-GAN Training Curves — {run_name}", fontsize=13)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def mirror_record_to_drive(record_path, drive_runs_dir):
    """Copy the run JSON to Google Drive's runs folder when available."""
    if not drive_runs_dir:
        return
    try:
        os.makedirs(drive_runs_dir, exist_ok=True)
        dst = os.path.join(drive_runs_dir, os.path.basename(record_path))
        shutil.copy2(record_path, dst)
    except Exception as exc:
        print(f"[Warn] Could not mirror run record to Drive ({drive_runs_dir}): {exc}")


# ---------------------------------------------------------------------------
# Main training entry point
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    cfg = load_config(args)
    run_name = cfg["run_name"]
    m, lo, t, o = cfg["model"], cfg["loss"], cfg["training"], cfg["output"]

    keras.utils.set_random_seed(cfg["seed"])

    os.makedirs(o["runs_dir"], exist_ok=True)
    os.makedirs(o["checkpoint_dir"], exist_ok=True)
    os.makedirs(o["figures_dir"], exist_ok=True)

    record_path = os.path.join(o["runs_dir"], f"{run_name}.json")
    drive_runs_dir = o.get("drive_runs_dir")
    backup_dir = os.path.join(o["checkpoint_dir"], "backup", run_name)
    if args.fresh and os.path.isdir(backup_dir):
        shutil.rmtree(backup_dir)
    resumed = (not args.fresh) and os.path.isdir(backup_dir) and len(os.listdir(backup_dir)) > 0

    previous_time, previous_history = 0.0, {}
    if resumed:
        prev_record_path = record_path
        if (not os.path.exists(prev_record_path)) and drive_runs_dir:
            drive_candidate = os.path.join(drive_runs_dir, f"{run_name}.json")
            if os.path.exists(drive_candidate):
                prev_record_path = drive_candidate
        if os.path.exists(prev_record_path):
            with open(prev_record_path) as f:
                old = json.load(f)
            previous_time = old.get("training_time_sec", 0.0)
            previous_history = old.get("history", {})

    record = {
        "run_name": run_name,
        "study": "vaegan_development",
        "model": "conv_vaegan_hinge",
        "member": cfg["member"],
        "git_commit": git_commit_hash(),
        "status": "running",
        "failure_reason": None,
        "config": cfg,
        "seed": cfg["seed"],
        "hardware": gpu_name(),
        "resumed": resumed,
        "training_time_sec": previous_time,
        "peak_gpu_memory_mb": None,
        "init_vae_weights_used": None,
        "init_vae_sha256_verified": None,
        "metrics_val": None,
        "fid_during_training": [],
        "history": previous_history,
    }
    write_record(record_path, record)
    mirror_record_to_drive(record_path, drive_runs_dir)

    session_start = time.time()
    try:
        x_train, x_val, x_train_uint8 = load_data(cfg)
        train_ds = (
            tf.data.Dataset.from_tensor_slices(x_train)
            .shuffle(len(x_train), seed=cfg["seed"])
            .batch(t["batch_size"])
            .prefetch(tf.data.AUTOTUNE)
        )
        val_ds = tf.data.Dataset.from_tensor_slices(x_val).batch(t["batch_size"])

        model = VAEGAN(
            latent_dim=m["latent_dim"],
            beta=m["beta"],
            recon_weight=lo["recon_weight"],
            adv_weight=lo["adv_weight"],
            feat_weight=lo["feat_weight"],
            use_prior_samples=lo["use_prior_samples"],
            disc_filters=tuple(m["disc_filters"]),
            use_spectral_norm=m["use_spectral_norm"],
            disc_dropout=m["disc_dropout"],
            disc_steps_per_vae_step=t["disc_steps_per_vae_step"],
            grad_clip_norm=t["grad_clip_norm"],
        )
        model._build_all_submodels()

        # Warm-start encoder & decoder from frozen M1 VAE weights (only on fresh run)
        init_path = m.get("init_vae_weights")
        if init_path and not resumed:
            init_path = resolve_drive_path(init_path)
            if not os.path.exists(init_path):
                raise FileNotFoundError(
                    f"M1 VAE weights not found at '{init_path}'. "
                    "Mount Google Drive or pass --init_vae_weights <path> (or 'none' for scratch)."
                )
            actual_sha = sha256_of_file(init_path)
            expected_sha = m.get("init_vae_sha256")
            if expected_sha and not args.skip_init_hash_check and actual_sha != expected_sha:
                raise ValueError(
                    f"SHA-256 mismatch on M1 VAE weights '{init_path}':\n"
                    f"  expected: {expected_sha}\n  found:    {actual_sha}"
                )
            model.load_m1_vae_weights(init_path)
            record["init_vae_weights_used"] = init_path
            record["init_vae_sha256_verified"] = actual_sha
            print(f"Loaded M1 VAE weights from {init_path} (sha256 {actual_sha[:16]}...)")

        vae_opt = keras.optimizers.Adam(
            learning_rate=t["vae_learning_rate"],
            beta_1=t["adam_beta_1"],
            beta_2=t["adam_beta_2"],
        )
        disc_opt = keras.optimizers.Adam(
            learning_rate=t["disc_learning_rate"],
            beta_1=t["adam_beta_1"],
            beta_2=t["adam_beta_2"],
        )
        model.compile(vae_optimizer=vae_opt, disc_optimizer=disc_opt)

        failure_cb = FailureDetector()
        fid_mon, m1_grid = build_m1_fid_callbacks(
            model, x_train_uint8, cfg, fresh=args.fresh
        )
        epoch_logger_cb = PerEpochRecordLogger(
            record=record,
            record_path=record_path,
            drive_runs_dir=drive_runs_dir,
            previous_time=previous_time,
            session_start=session_start,
        )
        callbacks = [
            AdversarialWarmup(
                lo["adv_weight"],
                disc_warmup_epochs=lo.get("disc_warmup_epochs", 1),
                adv_warmup_epochs=lo.get("adv_warmup_epochs", 5),
            ),
            BetaWarmup(m["beta"], lo.get("kl_warmup_epochs", 0), lo.get("kl_warmup", False)),
            failure_cb,
            SampleGridLogger(
                x_val,
                out_dir=os.path.join(o["figures_dir"], "vaegan_samples"),
                run_name=run_name,
                every_epochs=t.get("sample_grid_every", 5),
                seed=cfg["seed"],
            ),
        ]
        if fid_mon is not None:
            callbacks.append(fid_mon)
        if m1_grid is not None:
            callbacks.append(m1_grid)
        # Put PerEpochRecordLogger AFTER fid_mon so logs["fid"] is also captured in history
        callbacks.append(epoch_logger_cb)
        callbacks.append(keras.callbacks.BackupAndRestore(backup_dir))

        reset_gpu_memory_stats()
        model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=t["epochs"],
            callbacks=callbacks,
            verbose=2,
        )

        merged = record.get("history", {})
        fid_history = fid_mon.history if fid_mon is not None else []
        fid_monitor_sec = float(fid_mon.total_seconds) if fid_mon is not None else 0.0
        fid_plot_path = None
        if fid_mon is not None:
            fid_plot_path = os.path.join(o["figures_dir"], "fid_during_training.png")
            fid_mon.plot(path=fid_plot_path, title=f"FID during VAE-GAN training ({run_name})")

        loss_plot_path = plot_vaegan_losses(
            merged,
            out_path=os.path.join(o["figures_dir"], f"{run_name}_losses.png"),
            run_name=run_name,
        )

        if failure_cb.failed_reason is not None:
            total_wall = previous_time + (time.time() - session_start)
            record.update(
                {
                    "status": "failed",
                    "failure_reason": failure_cb.failed_reason,
                    "training_time_sec": total_wall,
                    "pure_training_time_sec": max(0.0, total_wall - fid_monitor_sec),
                    "fid_monitor_seconds": fid_monitor_sec,
                    "peak_gpu_memory_mb": peak_gpu_memory_mb(),
                    "fid_during_training": fid_history,
                    "fid_plot": fid_plot_path,
                    "history": merged,
                    "loss_plot": loss_plot_path,
                }
            )
            write_record(record_path, record)
            mirror_record_to_drive(record_path, drive_runs_dir)
            print(f"Run '{run_name}' marked FAILED ({failure_cb.failed_reason}). Record saved.")
            return

        # Final VAL evaluation at target beta & adv_weight
        model.beta.assign(m["beta"])
        model.adv_weight.assign(lo["adv_weight"])
        val_metrics = model.evaluate(val_ds, return_dict=True, verbose=0)
        means, _ = model.encoder.predict(x_val, batch_size=t["batch_size"], verbose=0)
        val_metrics["active_units"] = count_active_units(means, t["active_unit_threshold"])
        val_metrics["latent_dim"] = m["latent_dim"]

        # Save all three checkpoint formats to Google Drive / checkpoint_dir
        full_vaegan_path = os.path.join(o["checkpoint_dir"], f"{run_name}_vaegan.weights.h5")
        vae_compat_path = os.path.join(o["checkpoint_dir"], f"{run_name}.weights.h5")
        encoder_path = os.path.join(o["checkpoint_dir"], f"{run_name}_encoder.weights.h5")

        model.save_weights(full_vaegan_path)
        model.save_vae_weights(vae_compat_path)
        model.save_encoder_weights(encoder_path)

        total_wall = previous_time + (time.time() - session_start)
        record.update(
            {
                "status": "completed",
                "training_time_sec": total_wall,
                "pure_training_time_sec": max(0.0, total_wall - fid_monitor_sec),
                "fid_monitor_seconds": fid_monitor_sec,
                "fid_best": float(fid_mon.best_fid) if (fid_mon is not None and math.isfinite(fid_mon.best_fid)) else None,
                "fid_best_epoch": fid_mon.best_step if fid_mon is not None else None,
                "peak_gpu_memory_mb": peak_gpu_memory_mb(),
                "metrics_val": {k: float(v) for k, v in val_metrics.items()},
                "fid_during_training": fid_history,
                "fid_plot": fid_plot_path,
                "history": merged,
                "loss_plot": loss_plot_path,
                "checkpoint": vae_compat_path,
                "checkpoint_sha256": sha256_of_file(vae_compat_path),
                "vaegan_full_checkpoint": full_vaegan_path,
                "vaegan_full_sha256": sha256_of_file(full_vaegan_path),
                "encoder_checkpoint": encoder_path,
                "encoder_sha256": sha256_of_file(encoder_path),
            }
        )
        write_record(record_path, record)
        mirror_record_to_drive(record_path, drive_runs_dir)
        print(
            f"Completed '{run_name}' in {record['training_time_sec']:.1f}s | "
            f"val_mse_01={val_metrics['mse_01']:.5f} | "
            f"val_d_loss={val_metrics['d_loss']:.4f}"
        )

    except Exception as exc:
        record["status"] = "failed"
        record["failure_reason"] = repr(exc)
        record["training_time_sec"] = previous_time + (time.time() - session_start)
        write_record(record_path, record)
        mirror_record_to_drive(record_path, drive_runs_dir)
        raise


if __name__ == "__main__":
    main()
