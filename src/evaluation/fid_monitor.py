"""FID-during-training monitor and sample-grid logger (Member 1, Milestone 2, week 13).

Brief (Milestone 2, Required figures): "Generator, discriminator, and reconstruction loss
curves, and FID during training (at least 2,048 generated images per point)."

What this file gives Member 2 (VAE-GAN training)
------------------------------------------------
1. FIDMonitor        - computes FID (and optionally KID) of generated images vs TRAIN images
                       every N epochs, appends one row per point to a CSV, keeps the best
                       point, and draws results/figures/fid_during_training.png.
2. SampleGridLogger  - saves a fixed-noise grid of generated images every N epochs, so the
                       report can show how samples evolve during training.
3. make_prior_generator - turns any decoder into the `generator_fn` the monitor needs.

Design rules (so the curve is meaningful and the protocol is respected)
-----------------------------------------------------------------------
* Real images are TRAIN ONLY (never VAL, never TEST). The Inception statistics of the real
  images are computed once and cached in an .npz file (put it on Drive), so every later
  Colab session and every FID point reuses them.
* The latent vectors are FIXED (drawn once from a seed): every point on the curve decodes
  the same noise, so the curve shows the model changing, not sampling noise.
* The number of generated images is the SAME at every point (default 2048). FID is biased
  upwards for small N (see fid_kid.py), so values are only comparable at equal N. These
  monitor values are for watching training; the final Table 2.3 uses 10,000 images.
* Same Inception implementation as the rest of the project (fid_kid.inception_features).
* The monitor never touches the model weights and never changes training. It only calls
  the generator. Its time is measured and saved, so it can be reported separately.

Data contract (ICD): images are (N, 64, 64, 3), NHWC. Real images are uint8 as stored in
subset_64.npz; generated images are in [-1, 1] (tanh output of the decoder).
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

try:                                                    # normal case: run from repo root
    from .fid_kid import (activation_stats, fid_from_features, frechet_distance,
                          inception_features, kid_from_features)
except ImportError:                                     # file imported directly
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from fid_kid import (activation_stats, fid_from_features, frechet_distance,   # noqa: E402
                         inception_features, kid_from_features)

try:                                                    # Keras only needed for the callbacks
    from tensorflow import keras
    _Callback = keras.callbacks.Callback
except Exception:                                       # allows tests/CPU use without TF
    keras = None

    class _Callback:                                    # minimal stand-in
        def set_model(self, model):
            self.model = model

CSV_COLUMNS = ["step", "epoch", "fid", "kid_mean", "kid_std", "n_generated", "n_real",
               "seconds", "is_best"]


# ----------------------------------------------------------------------------- generators
def make_prior_generator(decoder, latent_dim, n=2048, seed=0, batch_size=256):
    """Return generator_fn() -> (n, 64, 64, 3) float32 in [-1, 1] from FIXED prior noise.

    decoder: any callable that maps (B, latent_dim) -> (B, 64, 64, 3), e.g. vae.decoder or
             vae_gan.decoder. It is called with training=False when it accepts that argument.
    The noise z ~ N(0, I) is drawn ONCE here, so every call decodes the same z.
    """
    z_all = np.random.default_rng(seed).standard_normal((n, latent_dim)).astype(np.float32)

    def generator_fn():
        out = []
        for i in range(0, n, batch_size):
            z = z_all[i:i + batch_size]
            try:
                imgs = decoder(z, training=False)
            except TypeError:
                imgs = decoder(z)
            out.append(np.asarray(imgs))
        return np.concatenate(out).astype(np.float32)

    generator_fn.latents = z_all
    return generator_fn


def make_placeholder_generator(n=2048, seed=0):
    """Random-noise 'generator' so Member 2 can test the plumbing before a checkpoint exists
    (team rule: consumers work on a placeholder). FID of this is large (~400): that is correct."""
    def generator_fn():
        r = np.random.default_rng(seed)
        return r.uniform(-1.0, 1.0, (n, 64, 64, 3)).astype(np.float32)
    return generator_fn


# ----------------------------------------------------------------------------- real stats
def load_or_compute_real_stats(real_images, cache_path=None, feature_fn=inception_features,
                               batch_size=50, weights="imagenet", force=False):
    """Mean and covariance of the Inception features of the REAL (TRAIN) images, cached.

    real_images: uint8 (N, 64, 64, 3) TRAIN images. cache_path: .npz file, e.g. on Drive.
    The cache stores N and a checksum of the images, so a cache made from different images
    (for example a different subset) is detected and recomputed instead of silently reused.
    Returns (mu, sigma, features_or_None, n_real).
    """
    real_images = np.asarray(real_images)
    stamp = int(real_images.sum(dtype=np.uint64) % (2 ** 61)) if real_images.size else 0
    if cache_path and Path(cache_path).exists() and not force:
        c = np.load(cache_path)
        if int(c["n"]) == len(real_images) and int(c["stamp"]) == stamp:
            return c["mu"], c["sigma"], (c["features"] if "features" in c.files else None), int(c["n"])
        print(f"[fid_monitor] cache {cache_path} does not match these images: recomputing")
    feats = feature_fn(real_images, "uint8", batch_size=batch_size, weights=weights)
    mu, sigma = activation_stats(feats)
    if cache_path:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        # features are kept (about 11.5k x 2048 float32 = 90 MB) only so KID can be computed
        np.savez(cache_path, mu=mu, sigma=sigma, n=len(real_images), stamp=stamp,
                 features=feats.astype(np.float32))
    return mu, sigma, feats, len(real_images)


# ----------------------------------------------------------------------------- the monitor
class FIDMonitor(_Callback):
    """Keras callback (and plain object) that logs FID during training.

    Parameters
    ----------
    generator_fn : callable () -> (n, 64, 64, 3) images in [-1, 1]. See make_prior_generator.
    real_images  : uint8 TRAIN images (load with dataset.load_split(..., "uint8")).
    out_csv      : one row per evaluated point (default results/fid_during_training.csv).
    cache_path   : .npz with the real-image statistics (put it on Drive).
    every_n_epochs : evaluate after epochs 1, 1+k, 1+2k ... (and always at the last epoch if
                   total_epochs is given). Use evaluate(step=...) for a custom loop.
    compute_kid  : also log KID (needs the real features; cheap at 2,048 images).
    n_generated  : generated images per point. Must be >= 2048 (brief).
    """

    def __init__(self, generator_fn, real_images, out_csv="results/fid_during_training.csv",
                 cache_path="fid_real_stats_train.npz", every_n_epochs=1, total_epochs=None,
                 compute_kid=True, batch_size=32, weights="imagenet",
                 feature_fn=inception_features, min_images=2048, log_name="fid"):
        super().__init__()
        self.generator_fn = generator_fn
        self.out_csv = Path(out_csv)
        self.every = max(1, int(every_n_epochs))
        self.total_epochs = total_epochs
        self.compute_kid = compute_kid
        self.batch_size = batch_size
        self.weights = weights
        self.feature_fn = feature_fn
        self.min_images = min_images
        self.log_name = log_name
        self.best_fid = float("inf")
        self.best_step = None
        self.history = []
        self.total_seconds = 0.0
        self._real_feats = None
        t0 = time.time()
        self.mu_r, self.sigma_r, self._real_feats, self.n_real = load_or_compute_real_stats(
            real_images, cache_path, feature_fn, batch_size, weights)
        self.real_stats_seconds = time.time() - t0
        self._resume_from_csv()

    # -- one evaluation --------------------------------------------------------------------
    def evaluate(self, step=None, epoch=None):
        """Generate, extract features, compute FID (+KID). Returns the row as a dict."""
        t0 = time.time()
        images = np.asarray(self.generator_fn())
        if len(images) < self.min_images:
            raise ValueError(f"FID monitor needs at least {self.min_images} generated images "
                             f"per point (brief), got {len(images)}")
        if images.ndim != 4 or images.shape[1:] != (64, 64, 3):
            raise ValueError(f"expected images (N, 64, 64, 3) NHWC, got {images.shape}")
        if not np.isfinite(images).all():
            # a diverged generator: report it instead of crashing training
            row = self._row(step, epoch, float("nan"), float("nan"), float("nan"),
                            len(images), time.time() - t0, False)
            self._append(row)
            print(f"[fid_monitor] step {step}: generated images contain NaN/Inf (diverged?)")
            return row
        feats = self.feature_fn(images, "[-1,1]", batch_size=self.batch_size,
                                weights=self.weights)
        mu_g, sigma_g = activation_stats(feats)
        fid = frechet_distance(self.mu_r, self.sigma_r, mu_g, sigma_g)
        kid_m = kid_s = float("nan")
        if self.compute_kid and self._real_feats is not None:
            kid_m, kid_s = kid_from_features(self._real_feats.astype(np.float64), feats,
                                             num_subsets=20, subset_size=1000)
        improved = fid < self.best_fid
        if improved:
            self.best_fid, self.best_step = fid, step
        row = self._row(step, epoch, fid, kid_m, kid_s, len(images), time.time() - t0, improved)
        self._append(row)
        return row

    # -- Keras hooks -----------------------------------------------------------------------
    def on_epoch_end(self, epoch, logs=None):
        e = epoch + 1                                   # Keras epochs start at 0
        last = self.total_epochs is not None and e == self.total_epochs
        if (e - 1) % self.every == 0 or last:
            row = self.evaluate(step=getattr(self, "global_step", e), epoch=e)
            if logs is not None:
                logs[self.log_name] = row["fid"]        # shows up in History / CSVLogger
            print(f"[fid_monitor] epoch {e}: FID {row['fid']:.2f}  "
                  f"KID {row['kid_mean']:.4f}  ({row['seconds']:.0f}s)")

    def on_train_end(self, logs=None):
        self.save_summary()
        self.plot()

    # -- outputs ---------------------------------------------------------------------------
    def plot(self, path="results/figures/fid_during_training.png", title=None):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        pts = [r for r in self.history if np.isfinite(r["fid"])]
        if not pts:
            return None
        xs = [r["epoch"] if r["epoch"] is not None else r["step"] for r in pts]
        fig, ax = plt.subplots(figsize=(6.4, 4))
        ax.plot(xs, [r["fid"] for r in pts], marker="o")
        if self.best_step is not None:
            b = min(pts, key=lambda r: r["fid"])
            ax.scatter([b["epoch"] if b["epoch"] is not None else b["step"]], [b["fid"]],
                       color="red", zorder=3, label=f"best {b['fid']:.1f}")
            ax.legend()
        ax.set_xlabel("epoch" if pts[0]["epoch"] is not None else "step")
        ax.set_ylabel(f"FID (N={pts[0]['n_generated']} generated vs TRAIN)")
        ax.set_title(title or "FID during VAE-GAN training")
        ax.grid(alpha=0.3)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(path, dpi=200)
        plt.close(fig)
        return path

    def save_summary(self, path=None):
        path = Path(path) if path else self.out_csv.with_suffix(".summary.json")
        valid = [r for r in self.history if np.isfinite(r["fid"])]
        summary = {
            "best_fid": self.best_fid if valid else None,
            "best_step": self.best_step,
            "n_points": len(self.history),
            "n_generated_per_point": self.history[-1]["n_generated"] if self.history else None,
            "n_real_train_images": self.n_real,
            "monitor_seconds_total": round(self.total_seconds, 1),
            "real_stats_seconds": round(self.real_stats_seconds, 1),
            "inception_weights": self.weights,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(summary, indent=2))
        return summary

    # -- internals -------------------------------------------------------------------------
    def _row(self, step, epoch, fid, kid_m, kid_s, n_gen, seconds, improved):
        self.total_seconds += seconds
        return {"step": step, "epoch": epoch, "fid": float(fid), "kid_mean": float(kid_m),
                "kid_std": float(kid_s), "n_generated": int(n_gen), "n_real": int(self.n_real),
                "seconds": round(seconds, 1), "is_best": int(improved)}

    def _append(self, row):
        self.history.append(row)
        self.out_csv.parent.mkdir(parents=True, exist_ok=True)
        new = not self.out_csv.exists()
        with open(self.out_csv, "a", newline="") as f:      # append: survives a Colab restart
            w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            if new:
                w.writeheader()
            w.writerow(row)

    def _resume_from_csv(self):
        """After a Colab restart, continue the same curve instead of overwriting it."""
        if not self.out_csv.exists():
            return
        with open(self.out_csv, newline="") as f:
            for r in csv.DictReader(f):
                row = {k: (float(r[k]) if r[k] not in ("", None) else float("nan"))
                       for k in ("fid", "kid_mean", "kid_std", "seconds")}
                row.update(step=_num(r["step"]), epoch=_num(r["epoch"]),
                           n_generated=int(float(r["n_generated"])), n_real=int(float(r["n_real"])),
                           is_best=int(float(r["is_best"])))
                self.history.append(row)
                self.total_seconds += row["seconds"]
                if np.isfinite(row["fid"]) and row["fid"] < self.best_fid:
                    self.best_fid, self.best_step = row["fid"], row["step"]


def _num(s):
    if s in ("", "None", None):
        return None
    v = float(s)
    return int(v) if v == int(v) else v


# ----------------------------------------------------------------------------- sample grids
def make_grid(images, nrow=8):
    """Tile (N, 64, 64, 3) images in [-1, 1] into one (H, W, 3) uint8 picture."""
    x = np.clip((np.asarray(images) + 1.0) * 127.5, 0, 255).astype(np.uint8)
    n = (len(x) // nrow) * nrow
    x = x[:n].reshape(n // nrow, nrow, 64, 64, 3)
    return x.transpose(0, 2, 1, 3, 4).reshape(n // nrow * 64, nrow * 64, 3)


class SampleGridLogger(_Callback):
    """Saves a grid of generated images from FIXED noise every N epochs.

    generator_fn: callable () -> images in [-1, 1] (use make_prior_generator with n=64).
    Files: out_dir/grid_epoch_0001.png ... ; the same noise each time, so rows are comparable.
    """

    def __init__(self, generator_fn, out_dir="results/figures/sample_grids", every_n_epochs=5,
                 n_images=64, nrow=8, total_epochs=None):
        super().__init__()
        self.generator_fn, self.out_dir = generator_fn, Path(out_dir)
        self.every, self.n_images, self.nrow = max(1, int(every_n_epochs)), n_images, nrow
        self.total_epochs = total_epochs

    def save(self, epoch):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        imgs = np.asarray(self.generator_fn())[:self.n_images]
        self.out_dir.mkdir(parents=True, exist_ok=True)
        path = self.out_dir / f"grid_epoch_{int(epoch):04d}.png"
        plt.imsave(path, make_grid(imgs, self.nrow))
        return path

    def on_epoch_end(self, epoch, logs=None):
        e = epoch + 1
        last = self.total_epochs is not None and e == self.total_epochs
        if (e - 1) % self.every == 0 or last:
            self.save(e)
