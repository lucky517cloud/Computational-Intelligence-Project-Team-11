"""Trial #8 (Option 3): Checkerboard-free UpSampling2D Residual Decoder VAE-GAN.

Addresses the two bottlenecks identified in Trials 1-7:
  1. Replaces M1's Conv2DTranspose(k=3, s=2) decoder (which triggered RGB checkerboards
     at adv_weight >= 20) with a residual UpSampling2D(bilinear) + Conv2D + GroupNorm
     decoder (src/models/vae_gan/decoder_v2.py), keeping M1's decoder.py untouched.
  2. Uses hybrid L1+L2 reconstruction (0.5*L2_SSE + 0.15*L1_SUM) + properly scaled
     per-image L1-sum from-scratch discriminator feature matching (feat_weight=0.5)
     + stronger Hinge adversarial weight (adv_weight=40, disc_lr=1e-4, SN=ON).

Zero pretrained networks are used in any loss term (strictly from scratch).
M1's frozen encoder weights (vae_z256_encoder.weights.h5) warm-start the encoder,
followed by a 10-epoch pure-VAE decoder warm-up and 70 epochs of VAE-GAN training.

Usage on Google Colab:
    python -u scripts/run_vaegan_v2.py
"""
import argparse
import json
import os
import shutil
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras

from src.evaluation.fid_monitor import FIDMonitor, make_prior_generator
from src.experiments.run_vae import (
    count_active_units,
    find_images_key,
    git_commit_hash,
    gpu_name,
    peak_gpu_memory_mb,
    read_index_file,
    reset_gpu_memory_stats,
    to_minus1_1,
)
from src.experiments.run_vae_gan import (
    FailureDetector,
    PerEpochRecordLogger,
    SampleGridLogger,
    mirror_record_to_drive,
    plot_vaegan_losses,
    resolve_drive_path,
    sha256_of_file,
    write_record,
)
from src.models.vae.vae import VAE
from src.models.vae_gan.decoder_v2 import build_upsample_decoder
from src.models.vae_gan.vae_gan import VAEGAN


class AdvAndFeatWarmup(keras.callbacks.Callback):
    """1-epoch D warm-up followed by linear ramp of both adv_weight and feat_weight."""

    def __init__(self, target_adv, target_feat, disc_warmup_epochs=1, ramp_epochs=10):
        super().__init__()
        self.target_adv = float(target_adv)
        self.target_feat = float(target_feat)
        self.disc_warmup_epochs = int(disc_warmup_epochs)
        self.ramp_epochs = int(ramp_epochs)

    def on_epoch_begin(self, epoch, logs=None):
        if epoch < self.disc_warmup_epochs:
            scale = 0.0
        elif self.ramp_epochs <= 0:
            scale = 1.0
        else:
            scale = min(1.0, (epoch - self.disc_warmup_epochs + 1) / self.ramp_epochs)
        self.model.adv_weight.assign(self.target_adv * scale)
        self.model.feat_weight.assign(self.target_feat * scale)

    def on_train_end(self, logs=None):
        self.model.adv_weight.assign(self.target_adv)
        self.model.feat_weight.assign(self.target_feat)


class BestFIDCheckpoint(keras.callbacks.Callback):
    """Saves VAE-compatible + encoder weights whenever FIDMonitor records a new best FID."""

    def __init__(self, fid_monitor, best_vae_path, best_enc_path):
        super().__init__()
        self.fid_monitor = fid_monitor
        self.best_vae_path = best_vae_path
        self.best_enc_path = best_enc_path
        self.saved_best_fid = float("inf")
        self.saved_best_epoch = None

    def on_epoch_end(self, epoch, logs=None):
        if self.fid_monitor is None or not self.fid_monitor.history:
            return
        last = self.fid_monitor.history[-1]
        if int(last["epoch"]) == epoch + 1 and float(last["fid"]) < self.saved_best_fid:
            self.saved_best_fid = float(last["fid"])
            self.saved_best_epoch = int(last["epoch"])
            self.model.save_vae_weights(self.best_vae_path)
            self.model.save_encoder_weights(self.best_enc_path)
            print(
                f"  [BestFID] New best FID={self.saved_best_fid:.2f} at GAN epoch "
                f"{self.saved_best_epoch} -> saved {os.path.basename(self.best_vae_path)}"
            )


def parse_args():
    p = argparse.ArgumentParser(description="Run Trial #8 checkerboard-free UpSampling2D VAE-GAN.")
    p.add_argument("--run_name", default="vaegan_v2_upsample")
    p.add_argument("--latent_dim", type=int, default=256)
    p.add_argument("--warmup_epochs", type=int, default=10)
    p.add_argument("--gan_epochs", type=int, default=70)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--adv_weight", type=float, default=40.0)
    p.add_argument("--feat_weight", type=float, default=0.5)
    p.add_argument("--vae_lr", type=float, default=0.0002)
    p.add_argument("--disc_lr", type=float, default=0.0001)
    p.add_argument("--warmup_lr", type=float, default=0.0003)
    p.add_argument("--fid_every_epochs", type=int, default=5)
    p.add_argument("--fid_num_samples", type=int, default=2048)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dataset_path", default="/content/drive/MyDrive/CI Images/subset_64.npz")
    p.add_argument("--splits_dir", default="/content/drive/MyDrive/CI Images")
    p.add_argument("--checkpoint_dir", default="/content/drive/MyDrive/CI Project Checkpoints/checkpoints")
    p.add_argument("--drive_runs_dir", default="/content/drive/MyDrive/CI Project Checkpoints/runs")
    p.add_argument("--figures_dir", default="/content/drive/MyDrive/CI Project Checkpoints/figures_m2")
    p.add_argument("--fid_cache_path", default="/content/drive/MyDrive/CI Project Checkpoints/fid_real_stats_train.npz")
    return p.parse_args()


def to_01(arr):
    return np.clip((np.asarray(arr) + 1.0) * 0.5, 0.0, 1.0)


def compute_det_val_mse(encoder, decoder, x_val, batch_size=128):
    sq, n = 0.0, 0
    for i in range(0, len(x_val), batch_size):
        xb = x_val[i : i + batch_size]
        mu, _ = encoder(xb, training=False)
        xh = decoder(mu, training=False).numpy()
        diff = to_01(xb) - to_01(xh)
        sq += float(np.sum(diff ** 2))
        n += diff.size
    return sq / n


def main():
    args = parse_args()
    keras.utils.set_random_seed(args.seed)

    os.makedirs("results/runs", exist_ok=True)
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(args.figures_dir, exist_ok=True)

    dataset_path = resolve_drive_path(args.dataset_path)
    splits_dir = resolve_drive_path(args.splits_dir)
    fid_cache = resolve_drive_path(args.fid_cache_path)

    train_idx = read_index_file(os.path.join(splits_dir, "train_indices.csv"))
    val_idx = read_index_file(os.path.join(splits_dir, "val_indices.csv"))

    load_path = dataset_path
    if dataset_path.startswith("/content/drive/") and os.path.exists(dataset_path):
        tmp_npz = os.path.join("/tmp", os.path.basename(dataset_path))
        if not os.path.exists(tmp_npz):
            shutil.copy2(dataset_path, tmp_npz)
        load_path = tmp_npz

    with np.load(load_path) as npz:
        raw = npz[find_images_key(npz)]
    x_train_uint8 = raw[train_idx].copy()
    x_train = to_minus1_1(raw[train_idx]).astype("float32")
    x_val = to_minus1_1(raw[val_idx]).astype("float32")
    del raw
    print(f"Loaded TRAIN {x_train.shape}, VAL {x_val.shape} (TEST untouched)")

    train_ds = (
        tf.data.Dataset.from_tensor_slices(x_train)
        .shuffle(len(x_train), seed=args.seed)
        .batch(args.batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )
    val_ds = tf.data.Dataset.from_tensor_slices(x_val).batch(args.batch_size)

    # Build VAEGAN with upgraded UpSampling2D residual decoder
    decoder_v2 = build_upsample_decoder(latent_dim=args.latent_dim)
    model = VAEGAN(
        latent_dim=args.latent_dim,
        beta=1.0,
        recon_weight=1.0,
        adv_weight=args.adv_weight,
        feat_weight=args.feat_weight,
        use_prior_samples=True,
        disc_filters=(64, 128, 256, 512),
        use_spectral_norm=True,
        disc_dropout=0.0,
        disc_steps_per_vae_step=1,
        grad_clip_norm=5.0,
        recon_loss_type="l1_l2",
        feat_loss_mode="l1_sum",
        decoder=decoder_v2,
    )
    model._build_all_submodels()

    # Warm-start encoder from frozen M1 vae_z256_encoder.weights.h5
    enc_init_path = os.path.join(args.checkpoint_dir, "vae_z256_encoder.weights.h5")
    enc_init_sha = None
    if os.path.exists(enc_init_path):
        model.load_m1_encoder_weights(enc_init_path)
        enc_init_sha = sha256_of_file(enc_init_path)
        print(f"Warm-started encoder from {enc_init_path} (sha256 {enc_init_sha[:16]}...)")
    else:
        print(f"[Warn] {enc_init_path} not found; training encoder from scratch too.")

    record_path = os.path.join("results/runs", f"{args.run_name}.json")
    record = {
        "run_name": args.run_name,
        "study": "vaegan_development",
        "model": "conv_vaegan_hinge_upsample_v2",
        "member": "Raed Hassan (Member 2)",
        "git_commit": git_commit_hash(),
        "status": "running",
        "failure_reason": None,
        "config": vars(args),
        "seed": args.seed,
        "hardware": gpu_name(),
        "resumed": False,
        "init_encoder_weights": enc_init_path if enc_init_sha else None,
        "init_encoder_sha256": enc_init_sha,
        "decoder_architecture": "residual_upsampling2d_bilinear_conv2d_groupnorm",
        "history": {},
    }
    write_record(record_path, record)
    mirror_record_to_drive(record_path, args.drive_runs_dir)

    reset_gpu_memory_stats()
    t0 = time.time()

    # ---- Phase 1: Pure VAE warm-up for the fresh UpSampling2D decoder ----
    print(f"\n=== Phase 1: Pure VAE decoder warm-up ({args.warmup_epochs} epochs) ===")
    vae_stage1 = VAE(
        latent_dim=args.latent_dim,
        beta=1.0,
        encoder=model.encoder,
        decoder=model.decoder,
    )
    vae_stage1.compile(optimizer=keras.optimizers.Adam(learning_rate=args.warmup_lr))
    hist_warmup = vae_stage1.fit(
        train_ds, validation_data=val_ds, epochs=args.warmup_epochs, verbose=2
    )
    warmup_sec = time.time() - t0
    record["warmup_time_sec"] = warmup_sec
    record["warmup_final_val_mse01"] = float(hist_warmup.history["val_mse_01"][-1])
    print(
        f"Phase 1 done in {warmup_sec:.1f}s | val_mse_01={record['warmup_final_val_mse01']:.5f}"
    )

    # ---- Phase 2: Full Hinge VAE-GAN + L1/L2 Recon + L1-Sum D Feature Matching ----
    print(
        f"\n=== Phase 2: VAE-GAN training ({args.gan_epochs} epochs, "
        f"adv={args.adv_weight}, feat={args.feat_weight}, disc_lr={args.disc_lr}) ==="
    )
    vae_opt = keras.optimizers.Adam(learning_rate=args.vae_lr, beta_1=0.5, beta_2=0.999)
    disc_opt = keras.optimizers.Adam(learning_rate=args.disc_lr, beta_1=0.5, beta_2=0.999)
    model.compile(vae_optimizer=vae_opt, disc_optimizer=disc_opt)

    fid_csv = os.path.join(args.figures_dir, "fid_during_training_v2.csv")
    if os.path.exists(fid_csv):
        os.remove(fid_csv)
    gen_fid = make_prior_generator(
        model.decoder, latent_dim=args.latent_dim, n=args.fid_num_samples, seed=0
    )
    fid_mon = FIDMonitor(
        gen_fid,
        x_train_uint8,
        out_csv=fid_csv,
        cache_path=fid_cache,
        every_n_epochs=args.fid_every_epochs,
        total_epochs=args.gan_epochs,
        batch_size=32,
    )
    best_vae_path = os.path.join(args.checkpoint_dir, f"{args.run_name}_best_fid.weights.h5")
    best_enc_path = os.path.join(args.checkpoint_dir, f"{args.run_name}_best_fid_encoder.weights.h5")
    best_ckpt_cb = BestFIDCheckpoint(fid_mon, best_vae_path, best_enc_path)
    failure_cb = FailureDetector()
    epoch_logger_cb = PerEpochRecordLogger(
        record=record,
        record_path=record_path,
        drive_runs_dir=args.drive_runs_dir,
        previous_time=warmup_sec,
        session_start=time.time(),
    )

    callbacks = [
        AdvAndFeatWarmup(
            args.adv_weight, args.feat_weight, disc_warmup_epochs=1, ramp_epochs=10
        ),
        failure_cb,
        SampleGridLogger(
            x_val,
            out_dir=os.path.join(args.figures_dir, "vaegan_samples"),
            run_name=args.run_name,
            every_epochs=5,
            seed=args.seed,
        ),
        fid_mon,
        best_ckpt_cb,
        epoch_logger_cb,
    ]

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.gan_epochs,
        callbacks=callbacks,
        verbose=2,
    )

    total_wall = time.time() - t0
    fid_sec = float(fid_mon.total_seconds)
    pure_sec = max(0.0, total_wall - fid_sec)

    fid_plot_path = os.path.join(args.figures_dir, "fid_during_training_v2.png")
    fid_mon.plot(path=fid_plot_path, title=f"FID during VAE-GAN v2 training ({args.run_name})")
    loss_plot_path = plot_vaegan_losses(
        record.get("history", {}),
        out_path=os.path.join(args.figures_dir, f"{args.run_name}_losses.png"),
        run_name=args.run_name,
    )

    # Final evaluation + deterministic VAL MSE
    val_metrics = model.evaluate(val_ds, return_dict=True, verbose=0)
    val_metrics = {k: float(v) for k, v in val_metrics.items()}
    active, total_dim = count_active_units(model, val_ds, threshold=0.01)
    val_metrics["active_units"] = float(active)
    val_metrics["latent_dim"] = float(total_dim)
    val_metrics["det_mse_01"] = float(compute_det_val_mse(model.encoder, model.decoder, x_val))

    # Save final epoch weights + SHA-256 hashes
    final_vae_path = os.path.join(args.checkpoint_dir, f"{args.run_name}.weights.h5")
    final_enc_path = os.path.join(args.checkpoint_dir, f"{args.run_name}_encoder.weights.h5")
    final_full_path = os.path.join(args.checkpoint_dir, f"{args.run_name}_vaegan.weights.h5")
    model.save_vae_weights(final_vae_path)
    model.save_encoder_weights(final_enc_path)
    model.save_weights(final_full_path)

    record.update(
        {
            "status": "failed" if failure_cb.failed_reason else "completed",
            "failure_reason": failure_cb.failed_reason,
            "training_time_sec": total_wall,
            "pure_training_time_sec": pure_sec,
            "fid_monitor_seconds": fid_sec,
            "peak_gpu_memory_mb": peak_gpu_memory_mb(),
            "metrics_val": val_metrics,
            "fid_during_training": fid_mon.history,
            "fid_best": float(fid_mon.best_fid),
            "fid_best_epoch": int(fid_mon.best_step),
            "fid_plot": fid_plot_path,
            "loss_plot": loss_plot_path,
            "checkpoint": final_vae_path,
            "checkpoint_sha256": sha256_of_file(final_vae_path),
            "encoder_checkpoint": final_enc_path,
            "encoder_sha256": sha256_of_file(final_enc_path),
            "vaegan_full_checkpoint": final_full_path,
            "vaegan_full_sha256": sha256_of_file(final_full_path),
            "best_fid_checkpoint": best_vae_path if os.path.exists(best_vae_path) else None,
            "best_fid_sha256": sha256_of_file(best_vae_path) if os.path.exists(best_vae_path) else None,
            "best_fid_encoder_sha256": sha256_of_file(best_enc_path) if os.path.exists(best_enc_path) else None,
        }
    )
    write_record(record_path, record)
    mirror_record_to_drive(record_path, args.drive_runs_dir)

    print("\n" + "=" * 64)
    print(f"FINISHED {args.run_name} ({record['status']})")
    print(f"  Best FID (2048): {record['fid_best']:.2f} @ GAN epoch {record['fid_best_epoch']}")
    if fid_mon.history:
        last = fid_mon.history[-1]
        print(f"  Final FID (2048): {last['fid']:.2f} | KID: {last['kid_mean']:.4f} +/- {last['kid_std']:.4f}")
    print(f"  Det VAL MSE [0,1]: {val_metrics['det_mse_01']:.6f} | Active units: {active}/{total_dim}")
    print(f"  Pure training time: {pure_sec:.1f}s (total {total_wall:.1f}s)")
    print(f"  Final SHA-256:    {record['checkpoint_sha256']}")
    if record["best_fid_sha256"]:
        print(f"  Best-FID SHA-256: {record['best_fid_sha256']}")
    print("=" * 64)


if __name__ == "__main__":
    main()
