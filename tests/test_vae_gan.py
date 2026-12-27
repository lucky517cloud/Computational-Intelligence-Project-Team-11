"""Tests for the VAE-GAN (discriminator, Hinge loss, VAEGAN model, run_vae_gan).

Run from the repository root (e.g. on Google Colab with TensorFlow installed):
    python -m pytest tests/test_vae_gan.py -v
"""
import json
import sys

import numpy as np
import pytest
import tensorflow as tf
import yaml

from src.experiments import run_vae_gan
from src.models.vae.vae import VAE
from src.models.vae_gan.discriminator import (
    build_discriminator,
    feature_matching_loss,
    hinge_discriminator_loss,
    hinge_generator_loss,
)
from src.models.vae_gan.vae_gan import VAEGAN

LATENT = 16
BATCH = 4


@pytest.fixture
def x():
    return tf.random.uniform((BATCH, 64, 64, 3), -1.0, 1.0)


@pytest.fixture
def model(x):
    m = VAEGAN(latent_dim=LATENT, disc_filters=(16, 32, 64, 128), adv_weight=20.0)
    m._build_all_submodels()
    return m


def test_discriminator_output_shapes(x):
    disc = build_discriminator(filters=(16, 32, 64, 128), use_spectral_norm=True)
    logit, feat = disc(x, training=False)
    assert logit.shape == (BATCH, 1)
    assert feat.shape == (BATCH, 8, 8, 64)


def test_hinge_loss_margins():
    # Confident real (>= +1) and confident fake (<= -1) give zero discriminator loss
    d_real = tf.constant([[2.0], [1.5]])
    d_fake = tf.constant([[-2.0], [-1.5]])
    assert float(hinge_discriminator_loss(d_real, d_fake)) == pytest.approx(0.0)

    # Zero logits give loss = 1.0 + 1.0 = 2.0
    zeros = tf.zeros((BATCH, 1))
    assert float(hinge_discriminator_loss(zeros, zeros, zeros)) == pytest.approx(2.0)

    # Generator loss pushes D(fake) upward -> negative mean
    assert float(hinge_generator_loss(tf.constant([[1.5], [0.5]]))) == pytest.approx(-1.0)


def test_feature_matching_loss_zero_for_identical():
    f = tf.random.normal((BATCH, 8, 8, 16))
    assert float(feature_matching_loss(f, f)) == pytest.approx(0.0)


def test_vaegan_forward_and_sample_shapes(model, x):
    x_hat, mean, log_var = model(x, training=False)
    assert x_hat.shape == x.shape
    assert mean.shape == (BATCH, LATENT)
    assert log_var.shape == (BATCH, LATENT)
    assert model.sample(5).shape == (5, 64, 64, 3)


def test_load_m1_vae_weights_and_save_compat_roundtrip(tmp_path, x):
    # Save a plain M1 VAE checkpoint
    m1_vae = VAE(latent_dim=LATENT, beta=1.0)
    m1_vae(x, training=False)
    m1_path = str(tmp_path / "m1_vae.weights.h5")
    m1_vae.save_weights(m1_path)

    # Warm-start a VAEGAN from the M1 checkpoint
    vaegan = VAEGAN(latent_dim=LATENT, disc_filters=(16, 32, 64, 128))
    vaegan.load_m1_vae_weights(m1_path)

    m1_mean, _ = m1_vae.encode(x)
    vg_mean, _ = vaegan.encode(x)
    assert np.allclose(m1_mean.numpy(), vg_mean.numpy(), atol=1e-5)

    # Export VAEGAN weights back in M1-compatible VAE format and reload into VAE
    compat_path = str(tmp_path / "vaegan_compat.weights.h5")
    vaegan.save_vae_weights(compat_path)
    reloaded = VAE(latent_dim=LATENT, beta=1.0)
    reloaded(x, training=False)
    reloaded.load_weights(compat_path)
    rel_mean, _ = reloaded.encode(x)
    assert np.allclose(vg_mean.numpy(), rel_mean.numpy(), atol=1e-5)


def test_vaegan_train_step_updates_both_vae_and_disc(model, x):
    model.compile(
        vae_optimizer=tf.keras.optimizers.Adam(2e-4, beta_1=0.5),
        disc_optimizer=tf.keras.optimizers.Adam(2e-4, beta_1=0.5),
    )
    h = model.fit(x, batch_size=2, epochs=1, verbose=0)
    for key in [
        "loss", "recon", "kl", "neg_elbo", "mse_01",
        "d_loss", "g_adv", "feat_loss", "d_real_score", "d_fake_score",
    ]:
        assert key in h.history and np.isfinite(h.history[key][0])


def test_adv_warmup_schedule():
    assert run_vae_gan.warmup_adv_weight(0, 20.0, disc_warmup_epochs=1, adv_warmup_epochs=4) == pytest.approx(0.0)
    assert run_vae_gan.warmup_adv_weight(1, 20.0, disc_warmup_epochs=1, adv_warmup_epochs=4) == pytest.approx(5.0)
    assert run_vae_gan.warmup_adv_weight(4, 20.0, disc_warmup_epochs=1, adv_warmup_epochs=4) == pytest.approx(20.0)
    assert run_vae_gan.warmup_adv_weight(10, 20.0, disc_warmup_epochs=1, adv_warmup_epochs=4) == pytest.approx(20.0)


def test_end_to_end_run_vae_gan(tmp_path, monkeypatch):
    n = 32
    images = np.random.uniform(-1, 1, (n, 64, 64, 3)).astype("float32")
    np.savez(tmp_path / "subset_64.npz", x=images, y=np.zeros(n, dtype=int))
    (tmp_path / "train.csv").write_text("\n".join(str(i) for i in range(24)))
    (tmp_path / "val.csv").write_text("\n".join(str(i) for i in range(24, 32)))

    # Create a tiny M1 VAE checkpoint to warm-start from
    m1 = VAE(latent_dim=8, beta=1.0)
    m1(images[:1])
    m1_path = tmp_path / "m1.weights.h5"
    m1.save_weights(str(m1_path))

    cfg = {
        "run_name": "vaegan_tiny",
        "member": "tester",
        "seed": 1,
        "data": {
            "dataset_path": str(tmp_path / "subset_64.npz"),
            "images_key": None,
            "splits_dir": str(tmp_path),
            "train_indices": "train.csv",
            "val_indices": "val.csv",
        },
        "model": {
            "latent_dim": 8,
            "beta": 1.0,
            "init_vae_weights": str(m1_path),
            "init_vae_sha256": None,
            "disc_filters": [16, 32, 64, 128],
            "use_spectral_norm": True,
            "disc_dropout": 0.0,
        },
        "loss": {
            "gan_loss_type": "hinge",
            "recon_weight": 1.0,
            "adv_weight": 10.0,
            "feat_weight": 0.0,
            "use_prior_samples": True,
            "disc_warmup_epochs": 1,
            "adv_warmup_epochs": 1,
            "kl_warmup": False,
            "kl_warmup_epochs": 0,
        },
        "training": {
            "epochs": 2,
            "batch_size": 8,
            "optimizer": "adam",
            "vae_learning_rate": 2e-4,
            "disc_learning_rate": 2e-4,
            "adam_beta_1": 0.5,
            "adam_beta_2": 0.999,
            "disc_steps_per_vae_step": 1,
            "grad_clip_norm": 5.0,
            "active_unit_threshold": 0.01,
            "sample_grid_every": 1,
            "fid_monitor_enabled": False,
            "fid_every_epochs": 1,
            "fid_num_samples": 16,
        },
        "output": {
            "runs_dir": str(tmp_path / "runs"),
            "drive_runs_dir": None,
            "checkpoint_dir": str(tmp_path / "ckpt"),
            "figures_dir": str(tmp_path / "figs"),
        },
    }
    cfg_path = tmp_path / "vae_gan.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))

    monkeypatch.setattr(sys, "argv", ["run_vae_gan", "--config", str(cfg_path)])
    run_vae_gan.main()

    rec = json.loads((tmp_path / "runs" / "vaegan_tiny.json").read_text())
    assert rec["status"] == "completed"
    assert rec["init_vae_weights_used"] == str(m1_path)
    for key in ["recon", "kl", "neg_elbo", "mse_01", "active_units", "d_loss", "g_adv"]:
        assert key in rec["metrics_val"]
    assert len(rec["checkpoint_sha256"]) == 64
    assert (tmp_path / "figs" / "vaegan_tiny_losses.png").exists()
