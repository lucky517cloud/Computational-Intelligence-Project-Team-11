"""Evaluate a registered VAE checkpoint on VAL (or, once, on TEST).

    python scripts/eval_checkpoint.py --run vae_z256                      # VAL (default)
    python scripts/eval_checkpoint.py --run vae_z256 --weights "<local path>"   # same checkpoint, copied somewhere else
    python scripts/eval_checkpoint.py --run vae_z256 --split test --confirm_final_test   # TEST, final evaluation only

Steps: look the run up in results/checkpoints.csv, check the file's SHA-256 against the registered hash,
load the weights, evaluate on the split, and (for VAL) compare with the numbers stored in the run record.
"""
import argparse  # reads command-line options
import csv  # reads results/checkpoints.csv
import json  # reads run records and writes the result
import os  # file paths
import sys  # lets the script import the repo's src package

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root (this file lives in scripts/)
sys.path.insert(0, ROOT)  # makes "import src..." work when started as a script

import numpy as np  # arrays
import tensorflow as tf  # deep-learning framework
import yaml  # reads the config
from tensorflow import keras  # Keras API

from src.experiments.run_vae import (count_active_units, find_images_key, read_index_file,
                                     sha256_of_file, to_minus1_1)  # same loading code as training
from src.models.vae.vae import VAE  # the model class


def read_registry(path):  # reads the checkpoint list
    with open(path, newline="") as f:  # opens the CSV
        return list(csv.DictReader(f))  # one dict per row


def find_row(rows, run, kind="full_vae"):  # finds the registered checkpoint of a run
    for r in rows:  # goes through the list
        if r["run_name"] == run and r["kind"] == kind:  # matches the run and the kind of file
            return r  # found it
    names = sorted({r["run_name"] for r in rows})  # all registered runs
    raise SystemExit(f"run '{run}' ({kind}) is not in the registry. Registered runs: {names}")  # clear error


def load_split(cfg, split):  # loads the images of VAL or TEST
    d = cfg["data"]  # data section of the config
    name = d["val_indices"] if split == "val" else d.get("test_indices", "test_indices.csv")  # which index file
    idx_path = os.path.join(d["splits_dir"], name)  # full path of the index file
    if not os.path.exists(idx_path):  # the index file must exist
        raise SystemExit(f"index file not found: {idx_path}")  # clear error
    idx = read_index_file(idx_path)  # indices of this split
    with np.load(d["dataset_path"]) as npz:  # opens the dataset
        images = npz[find_images_key(npz, d.get("images_key"))]  # image array
    if len(idx) == 0 or idx.max() >= len(images):  # indices must point inside the array
        raise SystemExit(f"{split.upper()} indices do not fit this dataset file ({len(images)} images). "
                         f"For TEST, the images may not be inside this file.")  # clear error
    return to_minus1_1(images[idx]).astype("float32")  # images of the split in [-1, 1]


def evaluate(model, x, batch_size, threshold):  # reconstruction error, KL, negative ELBO, active units
    model.compile(optimizer="adam")  # Keras needs a compiled model to evaluate (the optimizer is not used)
    ds = tf.data.Dataset.from_tensor_slices(x).batch(batch_size)  # batches of images
    metrics = model.evaluate(ds, return_dict=True, verbose=0)  # recon, kl, neg_elbo, loss, mse_01
    means, _ = model.encoder.predict(x, batch_size=batch_size, verbose=0)  # posterior means
    metrics["active_units"] = count_active_units(means, threshold)  # active latent units
    return {k: float(v) for k, v in metrics.items()}  # plain numbers


def main():  # command-line entry point
    p = argparse.ArgumentParser(description="Evaluate a registered VAE checkpoint")  # parser
    p.add_argument("--run", required=True, help="run name, e.g. vae_z256")  # which run
    p.add_argument("--split", choices=["val", "test"], default="val")  # which split
    p.add_argument("--registry", default=os.path.join(ROOT, "results", "checkpoints.csv"))  # checkpoint list
    p.add_argument("--config", default=os.path.join(ROOT, "configs", "vae.yaml"))  # data locations
    p.add_argument("--runs_dir", default=os.path.join(ROOT, "results", "runs"))  # run records
    p.add_argument("--weights", default=None, help="local copy of the registered weights file")  # location override
    p.add_argument("--batch_size", type=int, default=128)  # evaluation batch size
    p.add_argument("--seed", type=int, default=0)  # seed for the sampling noise in the VAE
    p.add_argument("--skip_hash_check", action="store_true")  # only for debugging
    p.add_argument("--confirm_final_test", action="store_true")  # required for TEST
    p.add_argument("--out", default=None)  # where to save the result JSON
    a = p.parse_args()  # reads the options

    out = a.out  # output path
    if a.split == "test":  # TEST rules: final evaluation, once
        if not a.confirm_final_test:  # must be requested explicitly
            raise SystemExit("TEST is for the final evaluation only, once, and never for a decision. "
                             "Add --confirm_final_test if this is the final evaluation.")  # refuse
        out = out or os.path.join(a.runs_dir, f"eval_{a.run}_test.json")  # default output file
        if os.path.exists(out):  # a second TEST evaluation is not allowed
            raise SystemExit(f"{out} already exists: this model was already evaluated once on TEST.")  # refuse

    row = find_row(read_registry(a.registry), a.run)  # registered checkpoint
    path = a.weights or row["location"]  # where the weights file is
    if not os.path.exists(path):  # the file must be reachable
        raise SystemExit(f"weights file not found: {path}\nMount Drive, or pass --weights with a local copy.")  # clear error
    digest = sha256_of_file(path)  # hash of the file we are about to load
    if not a.skip_hash_check and digest != row["sha256"]:  # must match the registered hash
        raise SystemExit(f"SHA-256 mismatch for {path}\n  registered: {row['sha256']}\n  found:      {digest}")  # refuse
    print(f"checkpoint OK: {a.run}  sha256 {digest[:16]}...")  # confirms the file is the registered one

    cfg = yaml.safe_load(open(a.config))  # config
    x = load_split(cfg, a.split)  # images of the split
    print(f"{a.split.upper()}: {len(x)} images")  # how many images
    keras.utils.set_random_seed(a.seed)  # repeatable sampling noise
    model = VAE(latent_dim=int(row["latent_dim"]))  # builds the model with the registered latent size
    model(x[:1])  # builds the weights before loading
    model.load_weights(path)  # loads the checkpoint
    model.beta.assign(1.0)  # negative ELBO always uses beta = 1
    threshold = 0.01  # active-unit threshold from the project description
    metrics = evaluate(model, x, a.batch_size, threshold)  # evaluates

    print(f"\n{a.run} on {a.split.upper()}")  # header
    rec_path = os.path.join(a.runs_dir, f"{a.run}.json")  # the run record
    recorded = json.load(open(rec_path))["metrics_val"] if (a.split == "val" and os.path.exists(rec_path)) else None  # stored VAL numbers
    for k in ["recon", "kl", "neg_elbo", "mse_01", "active_units"]:  # the numbers that matter
        line = f"  {k:13s} {metrics[k]:12.5f}"  # this evaluation
        if recorded and k in recorded:  # compare with the run record
            rel = abs(metrics[k] - recorded[k]) / max(abs(recorded[k]), 1e-12) * 100  # relative difference in percent
            line += f"   run record {recorded[k]:12.5f}   diff {rel:5.2f}%"  # shows the comparison
        print(line)  # prints the row
    if recorded:  # explains small differences
        print("  (small differences are expected: the VAE samples a random z, so reconstruction error varies slightly)")  # note

    if out:  # saves the result
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)  # makes sure the folder exists
        with open(out, "w") as f:  # writes the JSON
            json.dump({"run_name": a.run, "split": a.split, "checkpoint": path, "sha256": digest,
                       "seed": a.seed, "metrics": metrics}, f, indent=2)  # result record
        print("saved", out)  # confirms


if __name__ == "__main__":  # runs only when started from the command line
    main()  # starts
