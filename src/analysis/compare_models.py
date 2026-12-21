"""Table 2.1 (advanced classifiers) and their training/validation curves (Member 3, Milestone 2).

Run from the repository root:

    python -m src.analysis.compare_models

One row per model, built from the JSON run records (never by hand):
    the four Milestone 1 classifiers (linear probe, MLP probe, fine-tuned encoder, supervised
    baseline), the pretrained reference, and the three advanced classifiers trained from
    scratch (ResNet-type, efficient CNN, ViT).

Rules followed (brief, Milestone 2 section 1):
  * For every model the BEST trial is chosen by VAL macro-F1 (ties -> earlier trial name).
  * A model re-run in Milestone 2 (records with table_id "2.1") replaces its Milestone 1 version;
    an unchanged Milestone 1 model is reused. The `milestone` column says which.
  * The best of the three from-scratch classifiers by VAL macro-F1 is marked in `best_of_three`
    (it becomes the classifier of the optimiser study).
  * TEST numbers come from results/test/<run>_test.json; empty until TEST was run once.
    Nothing is estimated: a number that a record does not contain stays EMPTY.

Outputs: results/tables/table_2_1_classifiers.csv and .md, results/figures/classifier_curves.png
(src.tools.make_tables writes its own raw table_2_1.csv with every run, trials included).
"""
import argparse
import csv
import json
import os

from src.tools import build_table_1_3 as T

M1_GROUPS = ("probe_linear", "probe_mlp", "finetune", "supervised")
REFERENCE_GROUPS = ("pretrained", "ref", "reference")
TITLES = dict(T.GROUP_TITLES)
TITLES.update({
    "ref": T.GROUP_TITLES["pretrained"],
    "reference": T.GROUP_TITLES["pretrained"],
    "resnet": "Residual CNN (ResNet-type, from scratch)",
    "vit": "Vision Transformer (ViT, from scratch)",
})
COLUMNS = ["model", "milestone", "selected_run", "trials", "val_accuracy", "val_macro_f1",
           "test_accuracy", "test_macro_f1", "trainable_parameters", "training_time_sec",
           "inference_time_sec_val", "peak_gpu_memory_mb", "hardware", "best_of_three", "notes"]
CURVE_COLORS = {"resnet": "#2A6FBB", "efficient": "#2E9D6A", "vit": "#D9822B"}


def title_of(group):
    if group in TITLES:
        return TITLES[group]
    if group.startswith(("eff", "mobile")):
        return "Efficient CNN (from scratch)"
    return group


def family(group):
    return "efficient" if group.startswith(("eff", "mobile")) else group


def table_id(record):
    value = record.get("table_id") or (record.get("config") or {}).get("table_id") or ""
    return str(value).strip().lower().replace("table", "").replace("_", ".").strip()


def is_m2(entry):
    return table_id(entry["record"]) == "2.1"


def pick_entries(entries):
    """Per group: the Milestone 2 (table 2.1) records if there are any, else the Milestone 1 ones."""
    by_group = {}
    for e in entries:
        by_group.setdefault(e["group"], []).append(e)
    chosen = []
    for group, items in by_group.items():
        m2 = [e for e in items if is_m2(e)]
        if m2:
            chosen.extend(m2)
        elif group in M1_GROUPS or group in REFERENCE_GROUPS:
            chosen.extend(items)
    return chosen


def ordered_groups(best):
    scratch = sorted((g for g in best if g not in M1_GROUPS + REFERENCE_GROUPS),
                     key=lambda g: ({"resnet": 0, "efficient": 1, "vit": 2}.get(family(g), 3), g))
    return ([g for g in M1_GROUPS if g in best]
            + [g for g in REFERENCE_GROUPS if g in best] + scratch)


def build_rows(runs_dir="results/runs", test_dir="results/test"):
    entries = T.load_records(runs_dir)
    best, counts = T.best_per_group(pick_entries(entries))
    groups = ordered_groups(best)
    scratch = [g for g in groups if g not in M1_GROUPS + REFERENCE_GROUPS]
    winner = max(scratch, key=lambda g: best[g]["f1"]) if scratch else None
    rows, warnings = [], []
    for g in groups:
        e = best[g]
        params, seconds, infer, peak = T.cost_fields(e["record"])
        test = T.read_test(test_dir, e["name"])
        notes = []
        if g.startswith("probe"):
            notes.append("time excludes the one-off encoding of the images with the frozen encoder; "
                         "parameters are the probe's only")
        if infer is None:
            notes.append("inference time not recorded")
            warnings.append(f"{e['name']}: no inference time in the record")
        if test is None:
            warnings.append(f"{e['name']}: no TEST result yet (results/test/{e['name']}_test.json)")
        if counts[g] > T.MAX_TRIALS and is_m2(e):
            warnings.append(f"{g}: {counts[g]} trials exceed the limit of {T.MAX_TRIALS}")
        rows.append({
            "model": title_of(g), "milestone": "M2" if is_m2(e) else "M1 (reused)",
            "selected_run": e["name"], "trials": counts[g],
            "val_accuracy": T.fmt(e["acc"], 4), "val_macro_f1": T.fmt(e["f1"], 4),
            "test_accuracy": T.fmt(test["accuracy"], 4) if test else "",
            "test_macro_f1": T.fmt(test["macro_f1"], 4) if test else "",
            "trainable_parameters": "" if params is None else int(params),
            "training_time_sec": T.fmt(seconds, 1), "inference_time_sec_val": T.fmt(infer, 3),
            "peak_gpu_memory_mb": T.fmt(peak, 1), "hardware": T.hardware_name(e["record"]),
            "best_of_three": "yes" if g == winner else ("" if g in scratch else "n/a"),
            "notes": "; ".join(notes), "_group": g})
    return rows, warnings


def write_outputs(rows, csv_path, md_path):
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    heads = ["Model", "From", "Selected run", "VAL acc", "VAL F1", "TEST acc", "TEST F1", "Params",
             "Train s", "Infer s", "Peak GPU MB", "Best of 3"]
    keys = ["model", "milestone", "selected_run", "val_accuracy", "val_macro_f1", "test_accuracy",
            "test_macro_f1", "trainable_parameters", "training_time_sec", "inference_time_sec_val",
            "peak_gpu_memory_mb", "best_of_three"]
    lines = ["| " + " | ".join(heads) + " |", "|" + "---|" * len(heads)]
    lines += ["| " + " | ".join(str(r[k]) for k in keys) + " |" for r in rows]
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def read_history(runs_dir, name):
    path = os.path.join(runs_dir, f"{name}.jsonl")
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def plot_curves(rows, runs_dir, out_png):
    """Training (dashed) and validation (solid) loss and accuracy of the three scratch classifiers."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    chosen = [r for r in rows if r["best_of_three"] in ("yes", "")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    drawn, missing = 0, []
    for r in chosen:
        hist = read_history(runs_dir, r["selected_run"])
        if not hist:
            missing.append(r["selected_run"])
            continue
        color = CURVE_COLORS.get(family(r["_group"]), "#555555")
        label = r["model"].split(" (")[0]
        steps = [h["step"] for h in hist]
        for ax, key in zip(axes, ("loss", "accuracy")):
            ax.plot(steps, [h.get(f"train_{key}") for h in hist], "--", color=color, alpha=0.6, lw=1.4)
            ax.plot(steps, [h.get(f"val_{key}") for h in hist], "-", color=color, lw=2.0,
                    label=f"{label} ({r['selected_run']})")
        drawn += 1
    for ax, key in zip(axes, ("Loss", "Accuracy")):
        ax.set_xlabel("training step")
        ax.set_ylabel(key)
        ax.set_title(f"{key}: validation (solid) and training (dashed)")
        ax.grid(alpha=0.25)
        if drawn:
            ax.legend(fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
    fig.savefig(out_png, dpi=200, facecolor="white")
    plt.close(fig)
    return drawn, missing


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs_dir", default="results/runs")
    ap.add_argument("--test_dir", default="results/test")
    ap.add_argument("--csv", default="results/tables/table_2_1_classifiers.csv")
    ap.add_argument("--md", default="results/tables/table_2_1_classifiers.md")
    ap.add_argument("--curves", default="results/figures/classifier_curves.png")
    args = ap.parse_args(argv)
    rows, warnings = build_rows(args.runs_dir, args.test_dir)
    write_outputs(rows, args.csv, args.md)
    print(open(args.md, encoding="utf-8").read())
    drawn, missing = plot_curves(rows, args.runs_dir, args.curves)
    for w in warnings:
        print("WARNING:", w)
    for m in missing:
        print(f"WARNING: no history file for {m} (results/runs/{m}.jsonl), curve not drawn")
    print(f"saved {args.csv}, {args.md} and {args.curves} ({drawn} model(s) drawn)")
    return rows


if __name__ == "__main__":
    main()
