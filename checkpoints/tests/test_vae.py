"""Tests for the VAE (encoder, decoder, loss) and the helpers in run_vae.py.

Run from the repository root:  python -m pytest tests/test_vae.py -v
"""
import json  # reads the run record in the end-to-end test
import sys  # lets the end-to-end test fake command-line arguments

import numpy as np  # random data and array checks
import pytest  # test framework
import tensorflow as tf  # deep-learning framework
import yaml  # writes a temporary config

from src.models.vae.encoder import build_encoder  # encoder under test
from src.models.vae.decoder import build_decoder  # decoder under test
from src.models.vae.vae import VAE, reparameterize, vae_loss_terms  # full model and loss pieces
from src.experiments import run_vae  # helpers and main() under test

LATENT = 16  # small latent size keeps the tests fast
BATCH = 4  # small batch keeps the tests fast


@pytest.fixture  # creates fresh inputs for each test
def x():  # random images in [-1, 1], shaped like the real data
    return tf.random.uniform((BATCH, 64, 64, 3), -1.0, 1.0)  # (N, 64, 64, 3)


@pytest.fixture  # creates a fresh model for each test
def model(x):  # small VAE, already built
    vae = VAE(latent_dim=LATENT)  # builds the model
    vae(x)  # one forward pass so all variables exist
    return vae  # hands it to the test


def test_encoder_output_shapes(x):  # encoder must return mean and log_var of shape (N, latent)
    mean, log_var = build_encoder(LATENT)(x)  # runs the encoder
    assert mean.shape == (BATCH, LATENT)  # mean shape
    assert log_var.shape == (BATCH, LATENT)  # log-variance shape


def test_decoder_output_shape_and_range():  # decoder must return (N, 64, 64, 3) inside [-1, 1]
    z = tf.random.normal((BATCH, LATENT))  # random latent vectors
    out = build_decoder(LATENT)(z)  # runs the decoder
    assert out.shape == (BATCH, 64, 64, 3)  # image shape
    assert float(tf.reduce_max(tf.abs(out))) <= 1.0  # tanh keeps values inside [-1, 1]


def test_vae_forward_shapes(model, x):  # full forward pass returns reconstruction, mean, log_var
    x_hat, mean, log_var = model(x)  # runs encoder, sampling and decoder
    assert x_hat.shape == x.shape  # reconstruction has the input shape
    assert mean.shape == (BATCH, LATENT) and log_var.shape == (BATCH, LATENT)  # latent statistics shape


def test_sample_shape(model):  # prior samples have the image shape
    assert model.sample(5).shape == (5, 64, 64, 3)  # 5 generated images


def test_reparameterize_shape_and_collapse():  # z has the right shape and equals the mean when variance is tiny
    mean = tf.zeros((BATCH, LATENT))  # zero means
    z = reparameterize(mean, tf.zeros_like(mean))  # unit variance
    assert z.shape == mean.shape  # shape is preserved
    z_tiny = reparameterize(mean + 1.0, tf.fill(mean.shape, -40.0))  # almost no noise
    assert np.allclose(z_tiny.numpy(), 1.0, atol=1e-3)  # z is almost exactly the mean


def test_kl_is_zero_for_standard_normal():  # q = N(0, I) means KL = 0
    mean = tf.zeros((BATCH, LATENT))  # zero means
    log_var = tf.zeros((BATCH, LATENT))  # unit variance
    _, kl = vae_loss_terms(tf.zeros((BATCH, 64, 64, 3)), tf.zeros((BATCH, 64, 64, 3)), mean, log_var)  # computes the terms
    assert abs(float(kl)) < 1e-6  # KL is zero


def test_recon_is_zero_for_identical_images(x):  # perfect reconstruction means zero error
    recon, _ = vae_loss_terms(x, x, tf.zeros((BATCH, LATENT)), tf.zeros((BATCH, LATENT)))  # computes the terms
    assert float(recon) == 0.0  # no reconstruction error


def test_loss_is_finite(model, x):  # no NaN or infinity in the loss
    x_hat, mean, log_var = model(x)  # forward pass
    recon, kl = vae_loss_terms(x, x_hat, mean, log_var)  # loss terms
    assert np.isfinite(float(recon)) and np.isfinite(float(kl))  # both finite
    assert float(kl) >= 0.0  # KL can never be negative


def test_gradients_flow_to_encoder_and_decoder(model, x):  # training signal reaches every part of the model
    with tf.GradientTape() as tape:  # records operations for differentiation
        x_hat, mean, log_var = model(x, training=True)  # forward pass
        recon, kl = vae_loss_terms(x, x_hat, mean, log_var)  # loss terms
        loss = recon + model.beta * kl  # total loss
    grads = tape.gradient(loss, model.trainable_variables)  # gradients for all weights
    assert all(g is not None for g in grads)  # no weight is disconnected from the loss
    enc_ids = {id(v) for v in model.encoder.trainable_variables}  # identifies the encoder's weights
    dec_ids = {id(v) for v in model.decoder.trainable_variables}  # identifies the decoder's weights
    enc_norm = sum(float(tf.reduce_sum(tf.abs(g))) for g, v in zip(grads, model.trainable_variables) if id(v) in enc_ids)  # encoder gradient size
    dec_norm = sum(float(tf.reduce_sum(tf.abs(g))) for g, v in zip(grads, model.trainable_variables) if id(v) in dec_ids)  # decoder gradient size
    assert enc_norm > 0 and dec_norm > 0  # both parts receive non-zero gradients


def test_metrics_follow_the_loss_definition(model, x):  # loss = recon + beta*KL and neg_elbo = recon + KL
    model.beta.assign(4.0)  # uses a beta different from 1
    model.reset_metrics()  # clears running averages
    r = model.test_step(x)  # one validation step
    assert np.isclose(float(r["loss"]), float(r["recon"]) + 4.0 * float(r["kl"]), rtol=1e-4)  # loss uses beta
    assert np.isclose(float(r["neg_elbo"]), float(r["recon"]) + float(r["kl"]), rtol=1e-4)  # neg_elbo always uses beta = 1


def test_training_step_runs_and_reports_metrics(model, x):  # one epoch of fit works and returns all metrics
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3))  # prepares for training
    h = model.fit(x, batch_size=2, epochs=1, verbose=0)  # trains for one epoch
    for key in ["loss", "recon", "kl", "neg_elbo", "mse_01"]:  # required metrics
        assert key in h.history and np.isfinite(h.history[key][0])  # present and finite


def test_read_index_file_with_and_without_header(tmp_path):  # CSV parsing handles both layouts
    with_header = tmp_path / "a.csv"  # file with a header row
    with_header.write_text("index\n3\n5\n9\n")  # header then indices
    without_header = tmp_path / "b.csv"  # file with extra columns and no header
    without_header.write_text("3,x\n5,y\n9,z\n")  # index in the first column
    assert run_vae.read_index_file(str(with_header)).tolist() == [3, 5, 9]  # header skipped
    assert run_vae.read_index_file(str(without_header)).tolist() == [3, 5, 9]  # extra columns ignored


def test_count_active_units():  # dimension with variance above 0.01 counts as active
    means = np.zeros((100, 3))  # three latent dimensions, all constant
    means[:, 0] = np.linspace(-1, 1, 100)  # dimension 0 varies a lot
    means[:, 1] = np.linspace(-0.01, 0.01, 100)  # dimension 1 varies very little
    assert run_vae.count_active_units(means, 0.01) == 1  # only dimension 0 is active


def test_warmup_schedule():  # beta ramps linearly and then stays at the target
    assert run_vae.warmup_beta(0, 4.0, 4, True) == pytest.approx(1.0)  # epoch 0: a quarter of beta
    assert run_vae.warmup_beta(3, 4.0, 4, True) == pytest.approx(4.0)  # reaches the target
    assert run_vae.warmup_beta(10, 4.0, 4, True) == pytest.approx(4.0)  # stays at the target
    assert run_vae.warmup_beta(0, 4.0, 4, False) == pytest.approx(4.0)  # warm-up off: full beta from the start


def test_end_to_end_run_writes_record(tmp_path, monkeypatch):  # a tiny real run creates a complete record
    n = 40  # tiny fake dataset
    images = np.random.uniform(-1, 1, (n, 64, 64, 3)).astype("float32")  # fake images in [-1, 1]
    np.savez(tmp_path / "dataset.npz", images=images, labels=np.zeros(n, dtype=int))  # same keys as the real file
    (tmp_path / "train.csv").write_text("\n".join(str(i) for i in range(30)))  # first 30 are TRAIN
    (tmp_path / "val.csv").write_text("\n".join(str(i) for i in range(30, 40)))  # last 10 are VAL
    cfg = {  # config pointing at the temporary files
        "run_name": "tiny", "member": "tester", "seed": 1,  # identity
        "data": {"dataset_path": str(tmp_path / "dataset.npz"), "splits_dir": str(tmp_path),
                 "train_indices": "train.csv", "val_indices": "val.csv"},  # data locations
        "model": {"latent_dim": 8, "beta": 1.0, "kl_warmup": True, "kl_warmup_epochs": 2},  # model settings
        "training": {"epochs": 2, "batch_size": 10, "learning_rate": 0.001, "active_unit_threshold": 0.01},  # training settings
        "output": {"runs_dir": str(tmp_path / "runs"), "checkpoint_dir": str(tmp_path / "ckpt")},  # output locations
    }
    cfg_path = tmp_path / "vae.yaml"  # where the config is written
    cfg_path.write_text(yaml.safe_dump(cfg))  # saves the config
    monkeypatch.setattr(sys, "argv", ["run_vae", "--config", str(cfg_path)])  # fakes the command line
    run_vae.main()  # runs the whole pipeline
    rec = json.loads((tmp_path / "runs" / "tiny.json").read_text())  # reads the run record
    assert rec["status"] == "completed"  # run finished
    for key in ["recon", "kl", "neg_elbo", "mse_01", "active_units"]:  # metrics needed for Table 1.2
        assert key in rec["metrics_val"]  # present in the record
    assert len(rec["history"]["loss"]) == 2  # one curve point per epoch
    assert len(rec["checkpoint_sha256"]) == 64  # SHA-256 hash recorded
