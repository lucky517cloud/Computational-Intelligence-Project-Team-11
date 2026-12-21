"""One-off fix for the pretrained-reference records (Member 1).

Problem: make_tables (src/tools/make_tables.py) loads EVERY *.json in results/runs/ and needs
each one to have run_id (or run_name), study and status. Your reference files were written by the
old standalone run_reference.py, which used the key "run" and had no study/status:
  * ref_selection.json is not a run record at all (it is a pointer to the chosen trial);
  * ref_t1..ref_t8.json and ref_test.json are run records but in the old format.

What this script does (from the repo root):
    python scripts/fix_ref_records.py            # dry run: shows what would change
    python scripts/fix_ref_records.py --apply    # does it
1. MOVES results/runs/ref_selection.json -> results/ref_selection.json
2. ADDS run_id, study, status, model, task, git_commit, seed, table_id to each ref_*.json.
   Nothing is removed or changed: every old key and every metric stays exactly as it was
   (ref_test.json is NOT re-evaluated, TEST is still used once).
"""
import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"


def migrate(rec):
    rec = dict(rec)
    name = rec.get("run")
    if not name:
        raise ValueError("record has no 'run' key")
    is_test = name == "ref_test"
    cfg = rec.get("config") or {}
    backbone = (cfg.get("reference") or {}).get("backbone", "ResNet50")
    rec.setdefault("run_id", name)
    rec.setdefault("study", "m1_classifiers")          # same study name as Member 4's records
    rec.setdefault("task", "pretrained_reference_test" if is_test else "pretrained_reference_trial")
    rec.setdefault("model", f"pretrained_{backbone.lower()}_reference")
    rec.setdefault("status", "completed")
    rec.setdefault("git_commit", rec.get("commit"))
    if "seed" not in rec:
        rec["seed"] = (cfg.get("training") or {}).get("seed", 0)
    rec.setdefault("table_id", None)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    sel = RUNS / "ref_selection.json"
    if sel.exists():
        print(f"move  {sel.relative_to(ROOT)} -> results/ref_selection.json")
        if a.apply:
            shutil.move(str(sel), str(ROOT / "results" / "ref_selection.json"))
    for p in sorted(RUNS.glob("ref_*.json")):
        if p.name == "ref_selection.json":
            continue
        rec = json.loads(p.read_text())
        if "run_id" in rec:
            print(f"ok    {p.name} (already has run_id)")
            continue
        new = migrate(rec)
        print(f"fix   {p.name}: + run_id={new['run_id']}, study={new['study']}, status={new['status']}")
        if a.apply:
            p.write_text(json.dumps(new, indent=2))
    if not a.apply:
        print("\n(dry run - nothing changed; add --apply)")


if __name__ == "__main__":
    main()
