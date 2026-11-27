"""Train ONE VAE run from configs/vae.yaml and write its JSON run record.

Usage (from the repository root):
    python -m src.experiments.run_vae                                  # default run
    python -m src.experiments.run_vae --run_name vae_z64 --latent_dim 64
    python -m src.experiments.run_vae --run_name vae_beta4 --beta 4
    python -m src.experiments.run_vae --run_name vae_nowarm --no-kl_warmup

Standalone Keras loop for now; it can be moved onto the shared framework (src/training/trainer.py) later.
Only TRAIN and VAL are loaded. The TEST indices are never read here.
"""
import argparse  # reads command-line options such as --latent_dim
import hashlib  # computes the SHA-256 hash of the saved checkpoint
import json  # writes and reads the run record
import os  # file and folder handling
import subprocess  # asks git for the current commit hash
import time  # measures training time

import numpy as np  # array handling for data and statistics
import tensorflow as tf  # deep-learning framework chosen in the ICD
import yaml  # reads configs/vae.yaml
from tensorflow import keras  # Keras API (callbacks, optimizers, seeding)

from src.models.vae.vae import VAE  # the model written in src/models/vae/vae.py


def parse_args():  # defines the command-line options
    parser = argparse.ArgumentParser(description="Train one VAE run.")  # creates the parser
    parser.add_argument("--config", default="configs/vae.yaml", help="path to the YAML config")  # which config file to read
    parser.add_argument("--run_name", default=None, help="override run_name")  # name of this run
    parser.add_argument("--member", default=None, help="override member")  # who runs it
    parser.add_argument("--seed", type=int, default=None, help="override seed")  # random seed
    parser.add_argument("--latent_dim", type=int, default=None, help="override latent size")  # run 2 and 3
    parser.add_argument("--beta", type=float, default=None, help="override beta")  # run 4 and 5
    parser.add_argument("--kl_warmup", action=argparse.BooleanOptionalAction, default=None,
                        help="--kl_warmup or --no-kl_warmup")  # run 6 flips warm-up on or off
    parser.add_argument("--epochs", type=int, default=None, help="override number of epochs")  # epoch budget
    return parser.parse_args()  # returns the parsed options


def load_config(args):  # reads the YAML file and applies command-line overrides
    with open(args.config) as f:  # opens the config file
        cfg = yaml.safe_load(f)  # parses YAML into a dictionary
    if args.run_name is not None:  # only override when the option was given
        cfg["run_name"] = args.run_name  # replaces the run name
    if args.member is not None:  # same pattern for each option below
        cfg["member"] = args.member  # replaces the member name
    if args.seed is not None:  # seed override
        cfg["seed"] = args.seed  # replaces the seed
    if args.latent_dim is not None:  # latent size override
        cfg["model"]["latent_dim"] = args.latent_dim  # replaces the latent size
    if args.beta is not None:  # beta override
        cfg["model"]["beta"] = args.beta  # replaces beta
    if args.kl_warmup is not None:  # warm-up override
        cfg["model"]["kl_warmup"] = args.kl_warmup  # turns warm-up on or off
    if args.epochs is not None:  # epoch override
        cfg["training"]["epochs"] = args.epochs  # replaces the epoch budget
    return cfg  # returns the final configuration


def read_index_file(path):  # reads a CSV of image indices (one per row, optional header)
    indices = []  # collects the indices
    with open(path) as f:  # opens the CSV file
        for line in f:  # goes through the file row by row
            first = line.strip().split(",")[0].strip()  # takes the first column of the row
            if first.isdigit():  # skips headers and blank lines
                indices.append(int(first))  # stores the index as an integer
    return np.array(indices, dtype=np.int64)  # returns the indices as an array


def find_images_key(npz, key=None):  # finds which array in the NPZ holds the images
    if key:  # a key was set explicitly in the config
        if key not in npz.files:  # the key does not exist in the file
            raise KeyError(f"images_key '{key}' not in file; available: {npz.files}")  # shows what is there
        return key  # uses the configured key
    candidates = [k for k in npz.files if npz[k].ndim == 4 and tuple(npz[k].shape[1:]) == (64, 64, 3)]  # arrays shaped (N, 64, 64, 3)
    if len(candidates) != 1:  # none or several: refuse to guess
        shapes = {k: (npz[k].shape, str(npz[k].dtype)) for k in npz.files}  # lists every array for the error message
        raise KeyError(f"cannot pick the image array automatically; set data.images_key in the config. Arrays: {shapes}")  # asks for an explicit key
    return candidates[0]  # the single array with image shape


def to_minus1_1(images):  # converts uint8 pixels (0..255) to float32 in [-1, 1]
    if images.dtype == np.uint8:  # the team dataset stores standard uint8 pixels
        return images.astype("float32") / 127.5 - 1.0  # 0 -> -1, 127.5 -> 0, 255 -> 1
    return images  # any other dtype is left alone and checked by load_data


def load_data(cfg):  # loads TRAIN and VAL images only
    d = cfg["data"]  # shortcut to the data section
    train_idx = read_index_file(os.path.join(d["splits_dir"], d["train_indices"]))  # TRAIN indices
    val_idx = read_index_file(os.path.join(d["splits_dir"], d["val_indices"]))  # VAL indices
    if len(set(train_idx) & set(val_idx)) > 0:  # TRAIN and VAL must never overlap
        raise ValueError("TRAIN and VAL indices overlap")  # stop immediately if they do
    with np.load(d["dataset_path"]) as npz:  # opens dataset.npz
        key = find_images_key(npz, d.get("images_key"))  # which array holds the images (auto-detected if not set)
        print(f"using image array '{key}' from {d['dataset_path']}")  # tells you which key was used
        images = npz[key]  # loads the image array
    images = to_minus1_1(images)  # uint8 0..255 becomes float32 -1..1 (ICD range)
    if images.ndim != 4 or tuple(images.shape[1:]) != (64, 64, 3):  # checks the NHWC 64x64x3 contract
        raise ValueError(f"expected (N, 64, 64, 3), got {images.shape}")  # stop on a wrong shape
    if images.min() < -1.001 or images.max() > 1.001:  # checks the [-1, 1] pixel range contract
        raise ValueError("images must be scaled to [-1, 1]")  # stop on a wrong range
    x_train = images[train_idx].astype("float32")  # selects TRAIN images
    x_val = images[val_idx].astype("float32")  # selects VAL images
    del images  # frees memory (the array also holds TEST images, which are never used)
    return x_train, x_val  # returns the two image arrays


def count_active_units(means, threshold=0.01):  # counts active latent dimensions
    return int(np.sum(np.var(means, axis=0) > threshold))  # variance of the posterior mean across images, per dimension


def warmup_beta(epoch, beta, warmup_epochs, enabled):  # beta value to use at a given epoch
    if (not enabled) or warmup_epochs <= 0:  # no warm-up requested
        return float(beta)  # use the full beta from the start
    return float(beta * min(1.0, (epoch + 1) / warmup_epochs))  # linear ramp that reaches beta after warmup_epochs


class BetaWarmup(keras.callbacks.Callback):  # sets beta at the start of every epoch
    def __init__(self, beta, warmup_epochs, enabled):  # stores the warm-up settings
        super().__init__()  # initialises the Keras callback
        self.beta = beta  # target beta
        self.warmup_epochs = warmup_epochs  # length of the ramp
        self.enabled = enabled  # warm-up on or off

    def on_epoch_begin(self, epoch, logs=None):  # Keras calls this before each epoch
        self.model.beta.assign(warmup_beta(epoch, self.beta, self.warmup_epochs, self.enabled))  # updates beta

    def on_train_end(self, logs=None):  # Keras calls this when training finishes
        self.model.beta.assign(self.beta)  # makes sure final evaluation uses the target beta


def git_commit_hash():  # returns the current commit hash for the run record
    try:  # git may be missing or the folder may not be a repository
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()  # asks git
    except Exception:  # any failure
        return "unknown"  # still writes a record


def gpu_name():  # returns the hardware name for the run record
    gpus = tf.config.list_physical_devices("GPU")  # lists visible GPUs
    if not gpus:  # no GPU found
        return "CPU"  # records that the run used the CPU
    try:  # device details are not always available
        return tf.config.experimental.get_device_details(gpus[0]).get("device_name", "GPU")  # e.g. Tesla T4
    except Exception:  # fall back to a generic name
        return "GPU"  # still records that a GPU was used


def peak_gpu_memory_mb():  # peak GPU memory used since the last reset, in MB
    try:  # only works when a GPU is present
        return tf.config.experimental.get_memory_info("GPU:0")["peak"] / 1024 ** 2  # bytes to MB
    except Exception:  # CPU run or unsupported device
        return None  # stored as null in the record


def reset_gpu_memory_stats():  # starts peak-memory tracking from zero
    try:  # only works when a GPU is present
        tf.config.experimental.reset_memory_stats("GPU:0")  # resets the peak counter
    except Exception:  # CPU run or unsupported device
        pass  # nothing to reset


def sha256_of_file(path):  # SHA-256 hash of a file (for results/checkpoints.csv)
    h = hashlib.sha256()  # creates the hash object
    with open(path, "rb") as f:  # opens the file in binary mode
        for chunk in iter(lambda: f.read(1 << 20), b""):  # reads 1 MB at a time
            h.update(chunk)  # feeds the chunk into the hash
    return h.hexdigest()  # returns the hash as text


def write_record(path, record):  # writes the run record as JSON
    tmp = path + ".tmp"  # writes to a temporary file first
    with open(tmp, "w") as f:  # opens the temporary file
        json.dump(record, f, indent=2)  # writes readable JSON
    os.replace(tmp, path)  # swaps it in so a crash never leaves a half-written record


def main():  # runs one complete VAE training run
    args = parse_args()  # reads command-line options
    cfg = load_config(args)  # loads YAML and applies overrides
    run_name = cfg["run_name"]  # name of this run
    m, t, o = cfg["model"], cfg["training"], cfg["output"]  # shortcuts to config sections
    keras.utils.set_random_seed(cfg["seed"])  # seeds Python, NumPy and TensorFlow
    os.makedirs(o["runs_dir"], exist_ok=True)  # makes sure the run-record folder exists
    os.makedirs(o["checkpoint_dir"], exist_ok=True)  # makes sure the checkpoint folder exists
    record_path = os.path.join(o["runs_dir"], f"{run_name}.json")  # where the run record goes
    backup_dir = os.path.join(o["checkpoint_dir"], "backup", run_name)  # where resume state is kept
    resumed = os.path.isdir(backup_dir) and len(os.listdir(backup_dir)) > 0  # True when a previous session was interrupted
    previous_time, previous_history = 0.0, {}  # training time and curves from earlier sessions
    if resumed and os.path.exists(record_path):  # a resumed run updates the same record
        with open(record_path) as f:  # opens the old record
            old = json.load(f)  # reads it
        previous_time = old.get("training_time_sec", 0.0)  # keeps the time already spent
        previous_history = old.get("history", {})  # keeps the curves already recorded
    record = {  # the run record (written now so failed runs are also documented)
        "run_name": run_name,  # which run
        "study": "vae_settings",  # which study it belongs to
        "model": "conv_vae",  # which model
        "member": cfg["member"],  # who ran it
        "git_commit": git_commit_hash(),  # code version
        "status": "running",  # updated to completed or failed below
        "config": cfg,  # full configuration, including the seed
        "seed": cfg["seed"],  # seed repeated for easy reading
        "hardware": gpu_name(),  # GPU or CPU
        "resumed": resumed,  # whether this session continued an earlier one
        "training_time_sec": previous_time,  # cumulative training time
        "peak_gpu_memory_mb": None,  # filled in after training
        "metrics_val": None,  # filled in after training
        "history": previous_history,  # per-epoch curves
    }
    write_record(record_path, record)  # saves the record before training starts
    session_start = time.time()  # start of this session
    try:  # any error is recorded before it is re-raised
        x_train, x_val = load_data(cfg)  # loads TRAIN and VAL only
        train_ds = (tf.data.Dataset.from_tensor_slices(x_train)  # builds the TRAIN pipeline
                    .shuffle(len(x_train), seed=cfg["seed"])  # reshuffles every epoch
                    .batch(t["batch_size"])  # groups images into batches
                    .prefetch(tf.data.AUTOTUNE))  # prepares the next batch while training
        val_ds = tf.data.Dataset.from_tensor_slices(x_val).batch(t["batch_size"])  # VAL pipeline, no shuffling
        model = VAE(latent_dim=m["latent_dim"], beta=m["beta"])  # builds the VAE
        model(x_train[:1])  # builds the model (the resume callback needs a built model)
        model.compile(optimizer=keras.optimizers.Adam(t["learning_rate"]))  # the VAE defines its own loss
        callbacks = [  # callbacks used during training
            BetaWarmup(m["beta"], m["kl_warmup_epochs"], m["kl_warmup"]),  # KL warm-up schedule
            keras.callbacks.BackupAndRestore(backup_dir),  # saves state every epoch so the run can resume
        ]
        reset_gpu_memory_stats()  # starts peak-memory tracking
        history = model.fit(train_ds, validation_data=val_ds, epochs=t["epochs"],
                            callbacks=callbacks, verbose=2)  # trains the VAE
        model.beta.assign(m["beta"])  # evaluates at the target beta
        val_metrics = model.evaluate(val_ds, return_dict=True, verbose=0)  # recon, kl, neg_elbo, loss, mse_01 on VAL
        means, _ = model.encoder.predict(x_val, batch_size=t["batch_size"], verbose=0)  # posterior means of VAL images
        val_metrics["active_units"] = count_active_units(means, t["active_unit_threshold"])  # active latent units
        val_metrics["latent_dim"] = m["latent_dim"]  # for easy comparison in Table 1.2
        weights_path = os.path.join(o["checkpoint_dir"], f"{run_name}.weights.h5")  # full VAE weights file
        encoder_path = os.path.join(o["checkpoint_dir"], f"{run_name}_encoder.weights.h5")  # encoder-only weights file
        model.save_weights(weights_path)  # saves the full VAE
        model.encoder.save_weights(encoder_path)  # saves the encoder for Members 3 and 4
        merged = dict(previous_history)  # starts from the curves of earlier sessions
        for key, values in history.history.items():  # adds this session's curves
            merged.setdefault(key, []).extend(float(v) for v in values)  # appends epoch by epoch
        record.update({  # fills in the final record
            "status": "completed",  # run finished
            "training_time_sec": previous_time + (time.time() - session_start),  # cumulative time
            "peak_gpu_memory_mb": peak_gpu_memory_mb(),  # peak GPU memory
            "metrics_val": {k: float(v) for k, v in val_metrics.items()},  # final VAL metrics
            "history": merged,  # per-epoch curves
            "checkpoint": weights_path,  # where the weights are
            "encoder_checkpoint": encoder_path,  # where the encoder weights are
            "checkpoint_sha256": sha256_of_file(weights_path),  # hash for results/checkpoints.csv
        })
        write_record(record_path, record)  # saves the final record
    except Exception as e:  # something went wrong
        record["status"] = "failed"  # marks the run as failed
        record["error"] = repr(e)  # keeps the error message
        record["training_time_sec"] = previous_time + (time.time() - session_start)  # time spent so far
        write_record(record_path, record)  # failed runs must still have a record
        raise  # shows the error to the user


if __name__ == "__main__":  # runs only when started from the command line
    main()  # starts the run
