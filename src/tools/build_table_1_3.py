"""Table 1.3 (classifiers), one row per model, built from the run records.

Run from the repository root:

    python -m src.tools.build_table_1_3

For every model type (linear probe, MLP probe, fine-tuned encoder, supervised baseline,
and a pretrained reference if there are records for it) the BEST trial is chosen by
VAL macro-F1 (ties go to the earlier trial name). The row shows

    VAL accuracy and macro-F1, TEST accuracy and macro-F1 (empty until TEST was run),
    trainable parameters, training time, inference time, peak GPU memory, hardware.

10 %-label runs (label_fraction < 1 or "10pct" in the name) are left out: they belong to Table 1.4.

Both record layouts are read: Member 3 (run_name / metrics_val) and the shared
training framework (run_id / metrics.best_val_detailed / training.*). A number a record
does not contain stays EMPTY; nothing is estimated.

TEST numbers come from results/test/<run>_test.json (src.analysis.evaluate_test). Until
that file exists the TEST columns are empty.

Outputs: results/tables/table_1_3_classifiers.csv and .md
(src.tools.make_tables writes its own table_1_3.csv with every run, trials included).
"""
import argparse
import csv
import glob
import json
import os
import re

MAX_TRIALS = 8
GROUP_TITLES = {
    "probe_linear": "Linear probe (frozen VAE encoder)",
    "probe_mlp": "MLP probe (frozen VAE encoder)",
    "finetune": "Fine-tuned encoder",
    "supervised": "Supervised baseline",
    "pretrained": "Pretrained reference (upper reference)",
}
ORDER = ["probe_linear", "probe_mlp", "finetune", "supervised", "pretrained"]
COLUMNS = ["model", "selected_run", "trials", "val_accuracy", "val_macro_f1", "test_accuracy",
           "test_macro_f1", "trainable_parameters", "training_time_sec", "inference_time_sec_val",
           "peak_gpu_memory_mb", "hardware", "notes"]
SKIP_STUDIES = {"vae_settings"}


def run_name(record):
    return record.get("run_id") or record.get("run_name")


def group_of(name):
    return re.sub(r"_t\d+.*$", "", name)


def val_metrics(record):
    d = (record.get("metrics") or {}).get("best_val_detailed") or record.get("metrics_val") or {}
    if "macro_f1" in d and "accuracy" in d:
        return d["accuracy"], d["macro_f1"]
    return None


def hardware_name(record):
    hw = record.get("hardware")
    if isinstance(hw, str):
        return hw
    if isinstance(hw, dict):
        gpus = hw.get("gpu_devices") or []
        if gpus:
            g = gpus[0]
            if isinstance(g, dict):
                return g.get("device_name") or g.get("name") or "GPU"
            return str(g)
        return "CPU"
    return ""


def cost_fields(record):
    """(parameters, training seconds, inference seconds on VAL, peak GPU MB); None when missing."""
    tr = record.get("training") or {}
    params = record.get("parameters") or tr.get("parameter_count") \
        or (record.get("experiment_metadata") or {}).get("trainable_params")
    seconds = record.get("training_time_sec") or tr.get("run_duration_seconds") \
        or record.get("cumulative_training_seconds")
    infer = record.get("inference_time_sec_val")
    peak = record.get("peak_gpu_memory_mb") or tr.get("peak_gpu_memory_mb")
    return params, seconds, infer, peak


def is_reduced_label_run(name, record):
    """10 %-label runs belong to Table 1.4, not to Table 1.3."""
    fraction = (record.get("experiment_metadata") or {}).get("label_fraction", 1.0)
    return "10pct" in name or (fraction is not None and fraction < 1.0)


def load_records(runs_dir):
    out = []
    for path in sorted(glob.glob(os.path.join(runs_dir, "*.json"))):
        r = json.load(open(path))
        if r.get("study") in SKIP_STUDIES:
            continue
        m, name = val_metrics(r), run_name(r)
        if m is None or not name or is_reduced_label_run(name, r):
            continue
        out.append({"name": name, "group": group_of(name), "acc": m[0], "f1": m[1], "record": r})
    return out


def best_per_group(entries):
    best, counts = {}, {}
    for e in sorted(entries, key=lambda e: e["name"]):
        counts[e["group"]] = counts.get(e["group"], 0) + 1
        if e["group"] not in best or e["f1"] > best[e["group"]]["f1"]:
            best[e["group"]] = e
    return best, counts


def read_test(test_dir, name):
    path = os.path.join(test_dir, f"{name}_test.json")
    if not os.path.exists(path):
        return None
    return json.load(open(path))["metrics_test"]


def fmt(x, nd):
    return "" if x is None else f"{x:.{nd}f}"


def build_rows(runs_dir="results/runs", test_dir="results/test"):
    best, counts = best_per_group(load_records(runs_dir))
    groups = [g for g in ORDER if g in best] + sorted(g for g in best if g not in ORDER)
    rows, warnings = [], []
    for g in groups:
        e = best[g]
        params, seconds, infer, peak = cost_fields(e["record"])
        test = read_test(test_dir, e["name"])
        notes = []
        if g.startswith("probe"):
            notes.append("time excludes the one-off encoding of the images with the frozen encoder; "
                         "parameters are the probe's only")
        if infer is None:
            notes.append("inference time not recorded")
            warnings.append(f"{e['name']}: no inference time in the record")
        if test is None:
            warnings.append(f"{e['name']}: no TEST result yet (results/test/{e['name']}_test.json)")
        if counts[g] > MAX_TRIALS:
            warnings.append(f"{g}: {counts[g]} trials exceed the limit of {MAX_TRIALS}")
        rows.append({
            "model": GROUP_TITLES.get(g, g), "selected_run": e["name"], "trials": counts[g],
            "val_accuracy": fmt(e["acc"], 4), "val_macro_f1": fmt(e["f1"], 4),
            "test_accuracy": fmt(test["accuracy"], 4) if test else "",
            "test_macro_f1": fmt(test["macro_f1"], 4) if test else "",
            "trainable_parameters": "" if params is None else int(params),
            "training_time_sec": fmt(seconds, 1), "inference_time_sec_val": fmt(infer, 3),
            "peak_gpu_memory_mb": fmt(peak, 1), "hardware": hardware_name(e["record"]),
            "notes": "; ".join(notes)})
    return rows, warnings


def write_outputs(rows, csv_path, md_path):
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    heads = ["Model", "Selected run", "VAL acc", "VAL F1", "TEST acc", "TEST F1", "Params",
             "Train s", "Infer s", "Peak GPU MB"]
    lines = ["| " + " | ".join(heads) + " |", "|" + "---|" * len(heads)]
    for r in rows:
        lines.append("| " + " | ".join(str(r[k]) for k in [
            "model", "selected_run", "val_accuracy", "val_macro_f1", "test_accuracy", "test_macro_f1",
            "trainable_parameters", "training_time_sec", "inference_time_sec_val",
            "peak_gpu_memory_mb"]) + " |")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs_dir", default="results/runs")
    ap.add_argument("--test_dir", default="results/test")
    ap.add_argument("--csv", default="results/tables/table_1_3_classifiers.csv")
    ap.add_argument("--md", default="results/tables/table_1_3_classifiers.md")
    args = ap.parse_args(argv)
    rows, warnings = build_rows(args.runs_dir, args.test_dir)
    write_outputs(rows, args.csv, args.md)
    print(open(args.md, encoding="utf-8").read())
    for w in warnings:
        print("WARNING:", w)
    print(f"saved {args.csv} and {args.md}")
    return rows


if __name__ == "__main__":
    main()
