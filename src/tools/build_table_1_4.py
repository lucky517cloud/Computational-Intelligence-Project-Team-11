"""Table 1.4: label efficiency, 10 % versus 100 % of the labels (Member 4).

Run from the repository root:

    python -m src.tools.build_table_1_4

One row per model type. 100 % columns: the best trial by VAL macro-F1 (same rule as Table 1.3).
10 % columns: mean and standard deviation (n - 1) over the seeds of the runs named
<model>_10pct_s<seed>. TEST numbers come from results/final_eval/<run>_final_eval.json
(Member 4's classifiers) or results/test/<run>_test.json (evaluate_test.py). A number that
does not exist stays EMPTY. A gap to the supervised baseline counts only if it is larger than
the larger of the two standard deviations.

Outputs: results/tables/table_1_4_label_efficiency.csv and .md
"""
import argparse
import csv
import glob
import json
import os
import re
import statistics

from src.tools.build_table_1_3 import (GROUP_TITLES, ORDER, best_per_group, load_records,
                                       read_test, run_name, val_metrics)

PATTERN = re.compile(r"^(?P<group>.+?)_10pct_s(?P<seed>\d+)$")
COLUMNS = ["model", "run_100pct", "val_acc_100", "val_f1_100", "test_acc_100", "test_f1_100",
           "seeds_10pct", "val_f1_10_mean", "val_f1_10_sd", "test_acc_10_mean", "test_acc_10_sd",
           "test_f1_10_mean", "test_f1_10_sd", "test_f1_drop_100_to_10"]


def test_numbers(name, final_dir, test_dir):
    path = os.path.join(final_dir, f"{name}_final_eval.json")
    if os.path.exists(path):
        t = json.load(open(path, encoding="utf-8"))["test"]
        return t["accuracy"], t["macro_f1"]
    t = read_test(test_dir, name)
    return (t["accuracy"], t["macro_f1"]) if t else None


def mean_sd(values):
    if not values:
        return None, None
    return statistics.mean(values), (statistics.stdev(values) if len(values) > 1 else None)


def fmt(x, nd=4):
    return "" if x is None else f"{x:.{nd}f}"


def pm(mean, sd):
    return "" if mean is None else f"{mean:.4f} ± {sd:.4f}" if sd is not None else f"{mean:.4f}"


def load_reduced(runs_dir):
    groups = {}
    for path in sorted(glob.glob(os.path.join(runs_dir, "*.json"))):
        r = json.load(open(path, encoding="utf-8"))
        name = run_name(r)
        m = PATTERN.match(name or "")
        v = val_metrics(r)
        if m and v is not None:
            groups.setdefault(m["group"], {})[int(m["seed"])] = (name, v)
    return groups


def build_rows(runs_dir="results/runs", final_dir="results/final_eval", test_dir="results/test"):
    full, _ = best_per_group(load_records(runs_dir))
    reduced = load_reduced(runs_dir)
    groups = [g for g in ORDER if g in full or g in reduced]
    rows, stats, warnings = [], {}, []
    for g in groups:
        e = full.get(g)
        seeds = [reduced.get(g, {})[s] for s in sorted(reduced.get(g, {}))]
        val_f1 = [v[1] for _, v in seeds]
        tests = [test_numbers(n, final_dir, test_dir) for n, _ in seeds]
        complete = bool(seeds) and all(t is not None for t in tests)
        test_acc = [t[0] for t in tests] if complete else []
        test_f1 = [t[1] for t in tests] if complete else []
        vm, vs = mean_sd(val_f1)
        am, as_ = mean_sd(test_acc)
        fm, fs = mean_sd(test_f1)
        t100 = test_numbers(e["name"], final_dir, test_dir) if e else None
        stats[g] = {"VAL": (vm, vs), "TEST": (fm, fs)}
        if seeds and len(seeds) != 3:
            warnings.append(f"{g}: {len(seeds)} seeds at 10 % labels (expected 3)")
        if seeds and not complete:
            warnings.append(f"{g}: TEST missing for at least one 10 % run")
        if not seeds:
            warnings.append(f"{g}: no 10 % runs yet")
        rows.append({
            "model": GROUP_TITLES.get(g, g), "run_100pct": e["name"] if e else "",
            "val_acc_100": fmt(e["acc"]) if e else "", "val_f1_100": fmt(e["f1"]) if e else "",
            "test_acc_100": fmt(t100[0]) if t100 else "", "test_f1_100": fmt(t100[1]) if t100 else "",
            "seeds_10pct": len(seeds), "val_f1_10_mean": fmt(vm), "val_f1_10_sd": fmt(vs),
            "test_acc_10_mean": fmt(am), "test_acc_10_sd": fmt(as_),
            "test_f1_10_mean": fmt(fm), "test_f1_10_sd": fmt(fs),
            "test_f1_drop_100_to_10": fmt(t100[1] - fm) if (t100 and fm is not None) else ""})
    notes = []
    if "supervised" in stats:
        sm = stats["supervised"]
        for g in groups:
            if g == "supervised":
                continue
            for split in ("VAL", "TEST"):
                (m1, s1), (m0, s0) = stats[g][split], sm[split]
                if m1 is None or m0 is None:
                    continue
                spread = max(s1 or 0.0, s0 or 0.0)
                verdict = "larger than" if abs(m1 - m0) > spread else "within"
                notes.append(f"{GROUP_TITLES.get(g, g)} vs supervised, {split} macro-F1 at 10 %: "
                             f"gap {m1 - m0:+.4f}, {verdict} the larger SD ({spread:.4f})")
    return rows, notes, warnings


def write_outputs(rows, csv_path, md_path):
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    heads = ["Model", "100 % run", "100 % VAL F1", "100 % TEST F1", "Seeds", "10 % VAL F1", "10 % TEST acc",
             "10 % TEST F1"]
    lines = ["| " + " | ".join(heads) + " |", "|" + "---|" * len(heads)]
    for r in rows:
        lines.append("| " + " | ".join([
            r["model"], r["run_100pct"], r["val_f1_100"], r["test_f1_100"], str(r["seeds_10pct"]),
            pm(float(r["val_f1_10_mean"]) if r["val_f1_10_mean"] else None,
               float(r["val_f1_10_sd"]) if r["val_f1_10_sd"] else None),
            pm(float(r["test_acc_10_mean"]) if r["test_acc_10_mean"] else None,
               float(r["test_acc_10_sd"]) if r["test_acc_10_sd"] else None),
            pm(float(r["test_f1_10_mean"]) if r["test_f1_10_mean"] else None,
               float(r["test_f1_10_sd"]) if r["test_f1_10_sd"] else None)]) + " |")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs_dir", default="results/runs")
    ap.add_argument("--final_dir", default="results/final_eval")
    ap.add_argument("--test_dir", default="results/test")
    ap.add_argument("--csv", default="results/tables/table_1_4_label_efficiency.csv")
    ap.add_argument("--md", default="results/tables/table_1_4_label_efficiency.md")
    args = ap.parse_args(argv)
    rows, notes, warnings = build_rows(args.runs_dir, args.final_dir, args.test_dir)
    write_outputs(rows, args.csv, args.md)
    print(open(args.md, encoding="utf-8").read())
    for n in notes:
        print("NOTE:", n)
    for w in warnings:
        print("WARNING:", w)
    print(f"saved {args.csv} and {args.md}")
    return rows


if __name__ == "__main__":
    main()
