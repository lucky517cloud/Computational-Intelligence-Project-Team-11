"""Build Table 1.2 (VAE settings study) from the JSON run records. Never edit the table by hand.

    python scripts/make_table_1_2.py
    python scripts/make_table_1_2.py --runs_dir results/runs --out results/tables/table_1_2_vae_settings.csv
"""
import argparse  # reads command-line options
import csv  # writes the CSV table
import json  # reads run records
import os  # file paths

RUN_ORDER = ["vae_default", "vae_z64", "vae_z256", "vae_beta0.5", "vae_beta4", "vae_nowarm"]  # row order of the table
COLUMNS = ["run", "latent_dim", "beta", "kl_warmup", "recon", "mse_01", "kl", "neg_elbo",
           "active_units", "training_time_sec", "peak_gpu_memory_mb", "hardware", "seed", "member", "selected"]  # table columns


def main():  # builds the table
    p = argparse.ArgumentParser(description="Build Table 1.2 from run records")  # parser
    p.add_argument("--runs_dir", default="results/runs")  # folder with the run records
    p.add_argument("--selected", default="results/vae_selected.json")  # file naming the chosen VAE
    p.add_argument("--out", default="results/tables/table_1_2_vae_settings.csv")  # output CSV
    a = p.parse_args()  # reads the options
    selected = json.load(open(a.selected))["selected_run"] if os.path.exists(a.selected) else None  # chosen run, if known
    records = {}  # run name -> record
    for name in os.listdir(a.runs_dir):  # looks at every file in the folder
        if name.startswith("vae_") and name.endswith(".json") and name != "vae_selected.json":  # VAE run records only
            rec = json.load(open(os.path.join(a.runs_dir, name)))  # reads the record
            if rec.get("study") == "vae_settings" and rec.get("status") == "completed":  # completed settings-study runs only
                records[rec["run_name"]] = rec  # keeps it
    order = [n for n in RUN_ORDER if n in records] + sorted(n for n in records if n not in RUN_ORDER)  # fixed order, extras last
    rows = []  # table rows
    for n in order:  # one row per run
        r, m, cfg = records[n], records[n]["metrics_val"], records[n]["config"]["model"]  # record, VAL metrics, model settings
        rows.append({"run": n, "latent_dim": cfg["latent_dim"], "beta": cfg["beta"], "kl_warmup": cfg["kl_warmup"],  # settings
                     "recon": round(m["recon"], 2), "mse_01": round(m["mse_01"], 5), "kl": round(m["kl"], 2),  # reconstruction error and KL on VAL
                     "neg_elbo": round(m["neg_elbo"], 2), "active_units": int(m["active_units"]),  # negative ELBO (beta = 1) and active units
                     "training_time_sec": round(r["training_time_sec"], 1),  # training time
                     "peak_gpu_memory_mb": None if r["peak_gpu_memory_mb"] is None else round(r["peak_gpu_memory_mb"], 1),  # peak GPU memory
                     "hardware": r["hardware"], "seed": r["seed"], "member": r["member"], "selected": n == selected})  # who and where
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)  # makes sure the folder exists
    with open(a.out, "w", newline="") as f:  # writes the CSV
        w = csv.DictWriter(f, fieldnames=COLUMNS)  # CSV writer
        w.writeheader()  # header row
        w.writerows(rows)  # data rows
    print(f"wrote {a.out} ({len(rows)} runs)")  # confirms


if __name__ == "__main__":  # runs only when started from the command line
    main()  # starts
