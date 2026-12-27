r"""Table 2.6: cost of every model of both milestones (Member 3, Milestone 2).

Columns (brief, Table 2.6): parameters, training time, peak GPU memory, generation or inference
time per image, hardware. One row per MODEL (the selected run of each model, chosen on VAL by the
owner of that model), built from the run records in results/runs/ - never typed by hand.

Run from the repository root:

    python -m src.evaluation.cost table            # anywhere, pure Python
    python -m src.evaluation.cost measure \         # Colab T4, once: numbers the records lack
        --vae_weights "<drive>/vae_z256.weights.h5" \
        --vaegan_weights "<drive>/vaegan_adv10_dlr1e4.weights.h5"

`measure` writes results/cost_measurements.json with what the VAE / VAE-GAN run records do not
contain: the parameter counts (encoder, decoder, discriminator) and the GENERATION time per
image (decoding prior samples, the same protocol for both generators). `table` merges that file.

How the per-image time is defined (stated in the `time_note` column):
  * classifiers: inference time of a full forward pass over VAL divided by the number of VAL
    images (inference_time_sec_val / N_VAL), or the per-image number the record stores;
  * probes: the probe only - the frozen encoder pass is not included (stated in the notes);
  * generators: decoder time per generated image, prior z -> 64x64 image, batch 256, median of
    3 passes over 10,000 samples after a warm-up pass.
Training time is the total over all sessions as recorded (cumulative for resumed runs).
A number that no record contains stays EMPTY and is listed as a warning.
"""
import argparse
import csv
import glob
import json
import os
import re
import statistics
import time

N_VAL_DEFAULT = 1225
COLUMNS = ["model", "milestone", "role", "selected_run", "parameters", "training_time_sec",
           "training_time_min", "peak_gpu_memory_mb", "time_per_image_ms", "time_kind",
           "hardware", "notes"]


# ---------------------------------------------------------------------------
# record helpers (handle the three record layouts used in the team)
# ---------------------------------------------------------------------------
def load_records(runs_dir):
    out = {}
    for path in sorted(glob.glob(os.path.join(runs_dir, "*.json"))):
        try:
            with open(path, encoding="utf-8") as f:
                r = json.load(f)
        except (OSError, ValueError):
            continue
        if not isinstance(r, dict):
            continue
        name = r.get("run_id") or r.get("run_name") or r.get("run") \
            or os.path.splitext(os.path.basename(path))[0]
        out[name] = r
    return out


def read_json(path):
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return None


def val_f1(r):
    d = (r.get("metrics") or {}).get("best_val_detailed") or r.get("metrics_val") or {}
    return d.get("macro_f1", r.get("val_macro_f1"))


def is_reduced(name, r):
    frac = (r.get("experiment_metadata") or {}).get("label_fraction", 1.0)
    return "10pct" in name or (frac is not None and frac < 1.0)


def parameters(r):
    tr = r.get("training") or {}
    em = r.get("experiment_metadata") or {}
    # total parameters (trainable + non-trainable, e.g. BatchNorm statistics): the same number
    # Table 2.1 reports, so the two tables agree
    return r.get("parameters") or tr.get("parameter_count") or em.get("total_params") \
        or em.get("trainable_params")


def training_seconds(r):
    tr = r.get("training") or {}
    for v in (r.get("cumulative_training_seconds"), tr.get("run_duration_seconds"),
              r.get("training_time_sec"), r.get("train_time_s")):
        if v is not None:
            return float(v)
    return None


def peak_mb(r):
    tr = r.get("training") or {}
    for v in (r.get("peak_gpu_memory_mb"), tr.get("peak_gpu_memory_mb"), r.get("peak_gpu_mb")):
        if v is not None:
            return float(v)
    return None


def per_image_ms(r, n_val=N_VAL_DEFAULT):
    if r.get("inference_time_per_image_ms") is not None:
        return float(r["inference_time_per_image_ms"])
    if r.get("inference_s_per_image") is not None:
        return 1000.0 * float(r["inference_s_per_image"])
    if r.get("inference_time_sec_val") is not None:
        n = (r.get("inference_measure") or {}).get("num_images") or n_val
        return 1000.0 * float(r["inference_time_sec_val"]) / n
    return None


def hardware(r):
    hw = r.get("hardware")
    if isinstance(hw, str) and hw and not hw.startswith("/physical_device"):
        return hw
    for v in ((r.get("inference_measure") or {}).get("device"), r.get("gpu"),
              (r.get("training") or {}).get("gpu_name")):
        if v:
            return str(v)
    if isinstance(hw, dict):
        gpus = hw.get("gpu_devices") or hw.get("gpu") or []
        if isinstance(gpus, list) and gpus and isinstance(gpus[0], dict):
            return gpus[0].get("device_name") or gpus[0].get("name") or "GPU (name not recorded)"
        if not gpus:
            return "CPU"
    # framework records only store "/physical_device:GPU:0"; the GPU model is filled in once the
    # inference time is measured (inference_measure.device)
    return "GPU (name not recorded)" if hw else ""


def best_of(records, pattern):
    """Selected run of a model family: highest VAL macro-F1 among its 100 %-label runs."""
    rx = re.compile(pattern)
    cands = [(n, r) for n, r in records.items()
             if rx.match(n) and not is_reduced(n, r) and val_f1(r) is not None]
    if not cands:
        return None
    return max(sorted(cands), key=lambda nr: val_f1(nr[1]))[0]


def selected_from(path, key="selected_run"):
    d = read_json(path) or {}
    v = d.get(key)
    if v and key == "best_trial" and not str(v).startswith("ref_"):
        v = f"ref_{v}"
    return v


def vae_param_count(csv_path):
    """Encoder + decoder parameters from the table Member 2 generated (results/tables)."""
    if not os.path.exists(csv_path):
        return None
    with open(csv_path, newline="", encoding="utf-8") as f:
        return sum(int(row["params"]) for row in csv.DictReader(f)) or None


# ---------------------------------------------------------------------------
# Model list (one row each)
# ---------------------------------------------------------------------------
def model_specs(records, results_dir="results"):
    """(title, milestone, role, run name or None, notes)."""
    j = lambda name: os.path.join(results_dir, name)  # noqa: E731
    return [
        ("Convolutional VAE (chosen)", "M1", "generator / encoder",
         selected_from(j("vae_selected.json")) or "vae_z256", ""),
        ("Linear probe (frozen VAE encoder)", "M1", "classifier",
         selected_from(j("probe_linear_selected.json")),
         "probe only: training time excludes the one-off encoding; per-image time excludes the encoder"),
        ("MLP probe (frozen VAE encoder)", "M1", "classifier",
         selected_from(j("probe_mlp_selected.json")),
         "probe only: training time excludes the one-off encoding; per-image time excludes the encoder"),
        ("Fine-tuned VAE encoder", "M1", "classifier", best_of(records, r"finetune_t\d+"), ""),
        ("Supervised baseline", "M1", "classifier", best_of(records, r"supervised_t\d+"), ""),
        ("Pretrained reference (ResNet, ImageNet weights)", "M1", "classifier (upper reference)",
         selected_from(j("runs/ref_selection.json"), "best_trial") or best_of(records, r"ref_t\d+"),
         "pretrained on all ILSVRC-2012 TRAIN images; fine-tuned only"),
        ("Residual CNN (ResNet-type, from scratch)", "M2", "classifier",
         best_of(records, r"resnet_t\d+"), ""),
        ("Efficient CNN (from scratch)", "M2", "classifier",
         best_of(records, r"(eff|efficient|mobile)\w*_t\d+"), ""),
        ("Vision Transformer (ViT, from scratch)", "M2", "classifier",
         best_of(records, r"vit_t\d+"), ""),
        ("Best classifier of the optimiser study", "M2", "classifier",
         best_of(records, r"opt_"), "highest VAL macro-F1 single run of the study"),
        ("VAE-GAN (generator + discriminator)", "M2", "generator / encoder",
         selected_from(j("vaegan_selected.json")), ""),
        ("Linear probe (frozen VAE-GAN encoder)", "M2", "classifier",
         "probe_linear_vaegan" if "probe_linear_vaegan" in records else None,
         "probe only: per-image time excludes the encoder"),
    ]


def build_rows(runs_dir="results/runs", results_dir="results", measurements=None,
               param_csv="results/tables/vae_param_counts.csv", n_val=N_VAL_DEFAULT):
    records = load_records(runs_dir)
    meas = measurements if measurements is not None else \
        (read_json(os.path.join(results_dir, "cost_measurements.json")) or {})
    rows, warnings = [], []
    for title, milestone, role, run, note in model_specs(records, results_dir):
        notes = [note] if note else []
        row = {"model": title, "milestone": milestone, "role": role, "selected_run": run or "",
               "parameters": "", "training_time_sec": "", "training_time_min": "",
               "peak_gpu_memory_mb": "", "time_per_image_ms": "", "time_kind": "", "hardware": ""}
        r = records.get(run) if run else None
        if r is None:
            warnings.append(f"{title}: no run record yet" + (f" ({run})" if run else ""))
            row["notes"] = "; ".join(notes + ["not run yet"])
            rows.append(row)
            continue
        params, secs, peak, ms = parameters(r), training_seconds(r), peak_mb(r), per_image_ms(r, n_val)
        kind = "inference" if ms is not None else ""
        hw = hardware(r)

        if title.startswith("Convolutional VAE"):
            m = meas.get("vae") or {}
            params = params or m.get("parameters") or vae_param_count(param_csv)
            ms, kind = m.get("generation_ms_per_image"), "generation" if m.get("generation_ms_per_image") else ""
            hw = hw or m.get("hardware", "")
        elif title.startswith("VAE-GAN"):
            m = meas.get("vaegan") or {}
            if m.get("generator_parameters") is not None:
                params = m["generator_parameters"] + (m.get("discriminator_parameters") or 0)
                notes.append(f"generator {m['generator_parameters']:,} + discriminator "
                             f"{m.get('discriminator_parameters') or 0:,} (only the generator is "
                             f"used at sampling time)")
            ms, kind = m.get("generation_ms_per_image"), "generation" if m.get("generation_ms_per_image") else ""
            if r.get("pure_training_time_sec") is not None:
                notes.append(f"includes FID-monitor time; pure training "
                             f"{float(r['pure_training_time_sec']):.0f} s")
            hw = hw or m.get("hardware", "")
            if r.get("warm_start_from") or "warm" in json.dumps(r.get("config", {})).lower():
                notes.append("warm-started from the chosen VAE (its training time is not included)")

        if run and run.startswith("ref_"):
            test_rec = records.get("ref_test") or {}
            if test_rec.get("inference_s_per_image") is not None:
                notes.append(f"TEST timing in ref_test.json: {1000 * test_rec['inference_s_per_image']:.2f} ms/image")

        for key, val, nd in (("parameters", params, None), ("training_time_sec", secs, 1),
                             ("peak_gpu_memory_mb", peak, 1), ("time_per_image_ms", ms, 4)):
            if val is None:
                warnings.append(f"{title} ({run}): {key} not recorded")
                row[key] = ""
            else:
                row[key] = str(int(val)) if nd is None else f"{float(val):.{nd}f}"
        row["training_time_min"] = f"{secs / 60:.1f}" if secs is not None else ""
        row["time_kind"] = kind
        row["hardware"] = hw
        row["notes"] = "; ".join(notes)
        rows.append(row)
    return rows, warnings


def write_outputs(rows, csv_path, md_path):
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    heads = ["Model", "From", "Run", "Params", "Train min", "Peak GPU MB", "ms / image", "Kind",
             "Hardware"]
    keys = ["model", "milestone", "selected_run", "parameters", "training_time_min",
            "peak_gpu_memory_mb", "time_per_image_ms", "time_kind", "hardware"]
    lines = ["| " + " | ".join(heads) + " |", "|" + "---|" * len(heads)]
    lines += ["| " + " | ".join(str(r[k]) for k in keys) + " |" for r in rows]
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# measure (Colab, TensorFlow)
# ---------------------------------------------------------------------------
def time_generation(decoder, latent_dim, n=10000, batch=256, repeats=3, seed=0):
    import numpy as np
    z = np.random.default_rng(seed).standard_normal((n, latent_dim)).astype("float32")

    def one_pass():
        t0 = time.perf_counter()
        for i in range(0, n, batch):
            out = decoder(z[i:i + batch], training=False)
        _ = out.numpy()                                # wait for the GPU to finish
        return time.perf_counter() - t0

    one_pass()                                         # warm-up (graph tracing, cuDNN autotune)
    times = [one_pass() for _ in range(repeats)]
    return 1000.0 * statistics.median(times) / n


def run_measure(args):
    import tensorflow as tf
    from src.analysis.compare_vae_vaegan import load_vae
    from src.models.vae_gan.discriminator import build_discriminator
    gpus = tf.config.list_physical_devices("GPU")
    hw = tf.config.experimental.get_device_details(gpus[0]).get("device_name", "GPU") if gpus else "CPU"
    out = read_json(args.out) or {}
    count = lambda m: int(sum(int(tf.size(w)) for w in m.trainable_weights))  # noqa: E731

    vae = load_vae(args.vae_weights, args.latent_dim)
    out["vae"] = {"weights": os.path.basename(args.vae_weights),
                  "encoder_parameters": count(vae.encoder), "decoder_parameters": count(vae.decoder),
                  "parameters": count(vae.encoder) + count(vae.decoder),
                  "generation_ms_per_image": time_generation(vae.decoder, args.latent_dim, args.n),
                  "hardware": hw}
    if args.vaegan_weights:
        sel = read_json(os.path.join(args.results_dir, "vaegan_selected.json")) or {}
        ms = sel.get("model_settings") or {}
        gen = load_vae(args.vaegan_weights, args.latent_dim)
        disc = build_discriminator(filters=tuple(ms.get("disc_filters", (64, 128, 256, 512))),
                                   use_spectral_norm=bool(ms.get("use_spectral_norm", True)),
                                   return_features=True)
        disc(tf.zeros((1, 64, 64, 3)))
        out["vaegan"] = {"weights": os.path.basename(args.vaegan_weights),
                         "generator_parameters": count(gen.encoder) + count(gen.decoder),
                         "discriminator_parameters": count(disc),
                         "generation_ms_per_image": time_generation(gen.decoder, args.latent_dim, args.n),
                         "hardware": hw}
    out["protocol"] = (f"decoder only, prior z ~ N(0, I), {args.n} samples, batch 256, eager Keras, "
                       f"median of 3 passes after one warm-up pass")
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    return out


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")
    t = sub.add_parser("table")
    t.add_argument("--runs_dir", default="results/runs")
    t.add_argument("--results_dir", default="results")
    t.add_argument("--csv", default="results/tables/table_2_6_cost.csv")
    t.add_argument("--md", default="results/tables/table_2_6_cost.md")
    m = sub.add_parser("measure")
    m.add_argument("--vae_weights", required=True)
    m.add_argument("--vaegan_weights", default=None)
    m.add_argument("--latent_dim", type=int, default=256)
    m.add_argument("--n", type=int, default=10000)
    m.add_argument("--results_dir", default="results")
    m.add_argument("--out", default="results/cost_measurements.json")
    args = ap.parse_args(argv)
    if args.cmd is None:                               # `python -m src.evaluation.cost` = table
        args = ap.parse_args(["table"] + list(argv or []))
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.cmd == "measure":
        return run_measure(args)
    rows, warnings = build_rows(args.runs_dir, args.results_dir)
    write_outputs(rows, args.csv, args.md)
    print(open(args.md, encoding="utf-8").read())
    for w in warnings:
        print("WARNING:", w)
    print(f"saved {args.csv} and {args.md}")
    return rows


if __name__ == "__main__":
    main()
