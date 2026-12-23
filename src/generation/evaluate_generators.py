"""Table 2.3 for the VAE and the VAE-GAN: samples, FID/KID, classifier agreement (Member 1, Milestone 2).

For each generator (the Milestone 1 VAE and the frozen VAE-GAN) and each sampling method:
    prior            z ~ N(0, I), decode
    class-conditional one Gaussian per class fitted to the latent MEANS of ALL TRAIN images of that class
                      (the same method as the augmentation banks, src/generation/conditional_generation.py)
it makes 10,000 images, scores them with FID and KID against the TRAIN images (same Inception
implementation as everywhere else, src/evaluation/fid_kid.py), and classifies the class-conditional
images with the best classifier to get the classifier agreement. VAL and TEST are never used for FID/KID.

Steps (run them in this order; each one saves its result, so you can stop and resume):
    samples    make and cache the 4 sets of 10,000 images, the figures, timing and reconstruction MSE
    fid        FID and KID of the 4 sets against TRAIN
    agreement  classifier agreement of the 2 class-conditional sets (needs --classifier_config/--classifier_weights)
    table      write results/tables/table_2_3.csv and .md

Colab, from the repo root, after mounting Drive (see the notebook cells):
    python -m src.generation.evaluate_generators --steps samples fid
    python -m src.generation.evaluate_generators --steps agreement table \
        --classifier_config results/runs/effnet_t08_lr3e-3_nose_config.yaml \
        --classifier_weights "<path of the classifier's best .weights.h5 on Drive>"
"""
import argparse
import csv
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from src.data.dataset import load_split
from src.generation.conditional_generation import fit_gaussian, make_bank, save_grid
from src.generation.sampling import grid_8x8, prior_images, to_uint8

DRIVE = "/content/drive/MyDrive"
GENERATORS = {
    "vae": {"run": "vae_z256", "label": "VAE (Milestone 1, vae_z256)"},
    "vaegan": {"run": "vaegan_adv10_dlr1e4", "label": "VAE-GAN (vaegan_adv10_dlr1e4)"},
}
SETS = [("vae", "prior"), ("vae", "class"), ("vaegan", "prior"), ("vaegan", "class")]


def resolve(path):
    """The Drive folder is called 'CI Images' or 'CI images' depending on who shared it."""
    p = str(path)
    if Path(p).exists():
        return p
    for a, b in (("CI Images", "CI images"), ("CI images", "CI Images")):
        if a in p and Path(p.replace(a, b, 1)).exists():
            return p.replace(a, b, 1)
    return p


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def gpu_name():
    import tensorflow as tf
    g = tf.config.list_physical_devices("GPU")
    return tf.config.experimental.get_device_details(g[0]).get("device_name", "GPU") if g else "CPU"


def peak_gpu_mb():
    import tensorflow as tf
    try:
        return tf.config.experimental.get_memory_info("GPU:0")["peak"] / 2**20
    except Exception:
        return None


def registered_sha(run_name, csv_path="results/checkpoints.csv"):
    """SHA-256 listed in results/checkpoints.csv for a run (None if the file or row is missing)."""
    try:
        with open(csv_path, newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if row["run_name"] == run_name and row["kind"] in ("full_vae", "vaegan_generator"):
                    return row["sha256"]
    except FileNotFoundError:
        pass
    return None


def load_model(name, args):
    from src.models.vae.vae import VAE
    run = GENERATORS[name]["run"]
    weights = Path(resolve(args.checkpoint_dir)) / f"{run}.weights.h5"
    expected, got = registered_sha(run), sha256(weights)
    if expected and expected != got:
        raise SystemExit(f"{weights} has SHA-256 {got}, but results/checkpoints.csv lists {expected}. Wrong file?")
    model = VAE(latent_dim=256)
    model(np.zeros((1, 64, 64, 3), np.float32))
    model.load_weights(str(weights))
    return model, got


def write_record(args, name, payload):
    out = Path(args.runs_dir) / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"run": name, "member": args.member, "commit": git_commit(), "gpu": gpu_name(), **payload}
    out.write_text(json.dumps(payload, indent=2, default=float))
    return out


def cache_path(args, gen, kind):
    return Path(args.cache_dir) / f"gen_{gen}_{kind}.npz"


# ----------------------------------------------------------------------------------------- samples
def step_samples(args):
    from src.evaluation.cost import time_generation
    figs = Path(args.figures_dir)
    figs.mkdir(parents=True, exist_ok=True)
    Path(args.cache_dir).mkdir(parents=True, exist_ok=True)
    x_tr, y_tr = load_split(resolve(args.data), Path(resolve(args.splits_dir)) / "train_indices.csv", "[-1,1]")
    x_va, _ = load_split(resolve(args.data), Path(resolve(args.splits_dir)) / "val_indices.csv", "[-1,1]")
    for gen in GENERATORS:
        model, weights_sha = load_model(gen, args)
        t0 = time.time()
        prior = prior_images(model, args.n, args.seed)
        np.savez_compressed(cache_path(args, gen, "prior"), images=prior)
        grid_8x8(prior, figs / f"{gen}_prior_samples.png")                       # 64 samples (required figure)
        per_class = args.n // 10
        images, labels = make_bank(model, x_tr, y_tr, per_class, args.shrink, args.seed)
        np.savez_compressed(cache_path(args, gen, "class"), images=images, labels=labels)
        save_grid(images, labels, figs / f"{gen}_class_samples.png")             # one row per class
        # reconstruction MSE per pixel on VAL, images in [0, 1], from the encoder MEANS (no sampling)
        mean_z = model.encoder.predict(x_va, batch_size=128, verbose=0)[0]
        rec = model.decoder.predict(mean_z, batch_size=128, verbose=0)
        mse = float(np.mean(((rec + 1) / 2 - (x_va + 1) / 2) ** 2))
        ms = time_generation(model.decoder, 256)                                   # same protocol as Table 2.6
        run_rec = json.loads(Path(f"results/runs/{GENERATORS[gen]['run']}.json").read_text()) \
            if Path(f"results/runs/{GENERATORS[gen]['run']}.json").exists() else {}
        out = write_record(args, f"geneval_{gen}_samples", {
            "config": {"weights": GENERATORS[gen]["run"], "weights_sha256": weights_sha, "n": args.n,
                       "seed": args.seed, "shrink": args.shrink, "class_gaussians_fitted_on": "all TRAIN labels"},
            "metrics": {"recon_mse_val_01_det": mse,
                        "recon_mse_val_01_sampled": (run_rec.get("metrics_val") or {}).get("mse_01"),
                        "generation_ms_per_image": ms,
                        "training_time_s": run_rec.get("pure_training_time_sec", run_rec.get("training_time_sec"))},
            "seconds": time.time() - t0, "peak_gpu_mb": peak_gpu_mb()})
        print(f"[{gen}] samples cached, figures saved, MSE {mse:.5f}, {ms:.3f} ms/image -> {out}")


# ----------------------------------------------------------------------------------------- fid
def step_fid(args):
    from src.evaluation.fid_kid import activation_stats, frechet_distance, inception_features, kid_from_features
    from src.evaluation.fid_monitor import load_or_compute_real_stats
    x_tr, _ = load_split(resolve(args.data), Path(resolve(args.splits_dir)) / "train_indices.csv", "uint8")
    mu_r, sig_r, feats_r, n_real = load_or_compute_real_stats(x_tr, cache_path=resolve(args.fid_cache))
    if feats_r is None:
        feats_r = inception_features(x_tr, "uint8")
    for gen, kind in SETS:
        t0 = time.time()
        imgs = np.load(cache_path(args, gen, kind))["images"]
        feats = inception_features(imgs, "uint8")
        mu, sig = activation_stats(feats)
        fid = float(frechet_distance(mu, sig, mu_r, sig_r))
        kid_m, kid_s = kid_from_features(feats_r, feats)
        write_record(args, f"geneval_{gen}_{kind}_fid", {
            "config": {"n_generated": len(imgs), "n_real_train": n_real, "reference": "TRAIN only",
                       "implementation": "Keras InceptionV3 (src/evaluation/fid_kid.py)", "seed": args.seed},
            "metrics": {"fid": fid, "kid_mean": float(kid_m), "kid_std": float(kid_s)},
            "seconds": time.time() - t0, "peak_gpu_mb": peak_gpu_mb()})
        print(f"[{gen} {kind}] N={len(imgs)}  FID {fid:.2f}  KID {kid_m:.4f} +- {kid_s:.4f}")


# ----------------------------------------------------------------------------------------- agreement
def step_agreement(args):
    import yaml
    from PIL import Image
    from src.experiments.run_augmentation import build_classifier_from_config
    if not (args.classifier_config and args.classifier_weights):
        raise SystemExit("--classifier_config and --classifier_weights are required for this step")
    cfg = yaml.safe_load(open(args.classifier_config))
    clf, _, _ = build_classifier_from_config(cfg)
    clf.load_weights(resolve(args.classifier_weights))
    clf_name = Path(args.classifier_config).name.replace("_config.yaml", "")

    def predict(u8):
        x = u8.astype(np.float32) / 127.5 - 1.0                                   # classifiers take [-1, 1]
        return np.concatenate([np.argmax(clf(x[i:i + 256], training=False).numpy(), 1)
                               for i in range(0, len(x), 256)])

    x_va, y_va = load_split(resolve(args.data), Path(resolve(args.splits_dir)) / "val_indices.csv", "[-1,1]")
    real_val_acc = float(np.mean(np.argmax(clf.predict(x_va, batch_size=256, verbose=0), 1) == y_va))
    for gen in GENERATORS:
        d = np.load(cache_path(args, gen, "class"))
        images, labels = d["images"], d["labels"]
        pred = predict(images)
        ok = pred == labels
        per_class = [float(ok[labels == c].mean()) for c in range(10)]
        conf = np.zeros((10, 10), int)
        for t, p in zip(labels, pred):
            conf[t, p] += 1
        np.savetxt(Path(args.tables_dir) / f"agreement_confusion_{gen}.csv", conf, fmt="%d", delimiter=",")
        # figure: for each intended class, 8 samples the classifier put in ANOTHER class (failure cases)
        rows = []
        for c in range(10):
            bad = images[(labels == c) & ~ok][:8]
            if len(bad) < 8:
                bad = np.concatenate([bad, np.zeros((8 - len(bad), 64, 64, 3), np.uint8)])
            rows.append(np.concatenate(list(bad), axis=1))
        Image.fromarray(np.concatenate(rows, 0)).save(Path(args.figures_dir) / f"{gen}_offclass_samples.png")
        write_record(args, f"geneval_{gen}_agreement", {
            "config": {"classifier_run": clf_name, "classifier_config": args.classifier_config,
                       "classifier_weights_sha256": sha256(resolve(args.classifier_weights)),
                       "n_samples": len(labels)},
            "metrics": {"agreement": float(ok.mean()), "per_class_agreement": per_class,
                        "classifier_val_accuracy_on_real_images": real_val_acc}})
        print(f"[{gen}] agreement {100 * ok.mean():.1f}%  (same classifier on real VAL images: {100 * real_val_acc:.1f}%)")
        print("   per class:", " ".join(f"{100 * a:.0f}" for a in per_class))


# ----------------------------------------------------------------------------------------- table
def step_table(args):
    def rec(name):
        p = Path(args.runs_dir) / f"{name}.json"
        return json.loads(p.read_text()) if p.exists() else None

    rows = []
    for gen, kind in SETS:
        s, f, a = rec(f"geneval_{gen}_samples"), rec(f"geneval_{gen}_{kind}_fid"), rec(f"geneval_{gen}_agreement")
        sm, fm = (s or {}).get("metrics", {}), (f or {}).get("metrics", {})
        rows.append({
            "generator": GENERATORS[gen]["label"],
            "sampling": "prior N(0,I)" if kind == "prior" else "class-conditional (per-class Gaussian on latent means)",
            "n_generated": (f or {}).get("config", {}).get("n_generated", ""),
            "fid": round(fm["fid"], 2) if fm else "", "kid_mean": round(fm["kid_mean"], 4) if fm else "",
            "kid_std": round(fm["kid_std"], 4) if fm else "",
            "classifier_agreement_pct": round(100 * a["metrics"]["agreement"], 1) if (a and kind == "class") else "",
            "classifier": a["config"]["classifier_run"] if (a and kind == "class") else "",
            "recon_mse_val_01_det": round(sm["recon_mse_val_01_det"], 5) if sm else "",
            "recon_mse_val_01_sampled": round(sm["recon_mse_val_01_sampled"], 5)
            if sm and sm.get("recon_mse_val_01_sampled") else "",
            "training_time_s": round(sm["training_time_s"], 1) if sm and sm.get("training_time_s") else "",
            "generation_ms_per_image": round(sm["generation_ms_per_image"], 3) if sm else ""})
    out = Path(args.tables_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "table_2_3.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    md = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0])]
    md += ["| " + " | ".join(str(v) for v in r.values()) + " |" for r in rows]
    (out / "table_2_3.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--steps", nargs="+", choices=["samples", "fid", "agreement", "table"], required=True)
    p.add_argument("--data", default=f"{DRIVE}/CI Images/subset_64.npz")
    p.add_argument("--splits_dir", default=f"{DRIVE}/CI Images")
    p.add_argument("--checkpoint_dir", default=f"{DRIVE}/CI Project Checkpoints/checkpoints")
    p.add_argument("--fid_cache", default=f"{DRIVE}/CI Project Checkpoints/fid_real_stats_train.npz")
    p.add_argument("--cache_dir", default=f"{DRIVE}/CI Project Checkpoints/gen_eval")
    p.add_argument("--runs_dir", default="results/runs")
    p.add_argument("--tables_dir", default="results/tables")
    p.add_argument("--figures_dir", default="results/figures")
    p.add_argument("--n", type=int, default=10000, help="images per set (brief: 10,000)")
    p.add_argument("--shrink", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--member", default="Member 1")
    p.add_argument("--classifier_config", default=None)
    p.add_argument("--classifier_weights", default=None)
    args = p.parse_args()
    for d in (args.runs_dir, args.tables_dir, args.figures_dir):
        Path(d).mkdir(parents=True, exist_ok=True)
    for s in ("samples", "fid", "agreement", "table"):
        if s in args.steps:
            {"samples": step_samples, "fid": step_fid, "agreement": step_agreement, "table": step_table}[s](args)


if __name__ == "__main__":
    main()
