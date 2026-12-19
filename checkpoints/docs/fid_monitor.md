# FID monitor and sample-grid logger (Member 1)

Files: `src/evaluation/fid_monitor.py`, `tests/test_fid_monitor.py`,
`src/experiments/run_fid_monitor_check.py`. Built on the project's own `src/evaluation/fid_kid.py`
(Keras InceptionV3 features, same implementation for every FID/KID number in the report).

## What it does
Every N epochs it decodes the SAME fixed noise (2,048 images, brief minimum), extracts Inception
features, and computes FID (and KID) against the TRAIN images. One row per point is appended to
`results/fid_during_training.csv`; `results/figures/fid_during_training.png` is the required figure.

* Real statistics: TRAIN only, computed once, cached in an `.npz` on Drive.
* Fixed noise: the curve shows the model changing, not sampling noise.
* Restart-safe: after a Colab disconnect a new monitor continues the same CSV.
* A diverged generator (NaN) is logged as NaN instead of crashing training.
* FID of 2,048 images is biased upwards vs. 10,000 (see `fid_kid.py`). Monitor values are for
  watching training. Table 2.3 uses 10,000 images.

## Hook-up in Keras `model.fit` (Member 2)
```python
import sys; sys.path.insert(0, "src/evaluation")
from fid_monitor import FIDMonitor, SampleGridLogger, make_prior_generator

gen_fid  = make_prior_generator(vae_gan.decoder, latent_dim=256, n=2048, seed=0)
gen_grid = make_prior_generator(vae_gan.decoder, latent_dim=256, n=64,   seed=1)

fid_mon = FIDMonitor(gen_fid, train_uint8, cache_path=DRIVE + "/fid_real_stats_train.npz",
                     every_n_epochs=2, total_epochs=EPOCHS)
grid    = SampleGridLogger(gen_grid, every_n_epochs=5, total_epochs=EPOCHS)
vae_gan.fit(train_ds, epochs=EPOCHS, callbacks=[fid_mon, grid])   # logs["fid"] is added each point
```
Custom training loop (no `fit`): call `fid_mon.evaluate(step=global_step, epoch=epoch)` and
`grid.save(epoch)` yourself; call `fid_mon.plot()` and `fid_mon.save_summary()` at the end.

`decoder` must map `(B, latent_dim) -> (B, 64, 64, 3)` in [-1, 1] (tanh), as in `src/models/vae/decoder.py`.
Until a VAE-GAN checkpoint exists, test the plumbing with `make_placeholder_generator()`.
Colab tip: keep `batch_size=32` (default) while the GAN trains on the same GPU.
