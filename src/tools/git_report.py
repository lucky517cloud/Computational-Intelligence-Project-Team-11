"""Contribution table and weekly commit chart, generated from the git history.

Run from the repository root:

    python -m src.tools.git_report

Outputs
    results/tables/contribution_table.csv   one row per member
    results/tables/contribution_table.md    the same table for the report
    results/tables/weekly_commits.csv       commits per member per week
    results/figures/weekly_commits.png      the weekly chart

The table has, for every member: commits, active days, lines added and removed
in code files (.py .sh .yaml .yml .toml .cfg .ini), lines added and removed in
notebooks, lines added and removed in other files (JSON, split indexes, CSV
results, documents), and the main code files (most lines changed).

People who commit with several names or e-mails are merged with an identities
file (JSON), e.g.
    {"Hassan Ahmed": ["h01009306482@gmail.com", "hassan", "h01009306482-boop"]}
Each list item is matched, case-insensitively, against the commit e-mail and the
commit name. Without a file, authors are grouped by e-mail.

Merge commits are skipped (they carry no changes of their own) unless
--include_merges is given. All branches are read unless --branch is given.
Weeks start on Monday (ISO weeks). Dates are the author dates as git records them.
"""
import argparse
import csv
import json
import os
import subprocess
from collections import defaultdict
from datetime import date, timedelta

CODE_EXTENSIONS = {".py", ".sh", ".yaml", ".yml", ".toml", ".cfg", ".ini"}
NOTEBOOK_EXTENSIONS = {".ipynb"}
HEADER = "@@"


def file_category(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in CODE_EXTENSIONS:
        return "code"
    if ext in NOTEBOOK_EXTENSIONS:
        return "notebook"
    return "other"


def parse_log(text):
    """Parse `git log --numstat` text produced with the format used in read_log().

    Returns a list of commits:
    {hash, email, name, date (datetime.date), is_merge, files: [(added, deleted, path)]}.
    Binary files (numstat prints '-') count as 0 lines.
    """
    commits = []
    current = None
    for line in text.splitlines():
        if line.startswith(HEADER):
            h, email, name, day, parents = line[len(HEADER):].split("|", 4)
            current = {"hash": h, "email": email.strip(), "name": name.strip(),
                       "date": date.fromisoformat(day), "is_merge": len(parents.split()) > 1,
                       "files": []}
            commits.append(current)
        elif line.strip() and current is not None:
            parts = line.split("\t", 2)
            if len(parts) == 3:
                a, d, path = parts
                current["files"].append((int(a) if a.isdigit() else 0,
                                         int(d) if d.isdigit() else 0, path))
    return commits


def read_log(repo=".", branch=None):
    cmd = ["git", "-C", repo, "log", "--no-renames", "--numstat", "--date=short",
           f"--format={HEADER}%H|%ae|%an|%ad|%P"]
    cmd.append(branch if branch else "--all")
    return subprocess.check_output(cmd, text=True)


def load_identities(path):
    """Map every alias (lower case) to the member's display name."""
    if not path:
        return {}
    mapping = {}
    for member, aliases in json.load(open(path)).items():
        for alias in aliases + [member]:
            mapping[alias.lower()] = member
    return mapping


def member_of(commit, identities):
    for key in (commit["email"].lower(), commit["name"].lower()):
        if key in identities:
            return identities[key]
    return commit["email"].lower() if not identities else commit["name"]


def summarise(commits, identities=None, include_merges=False, top_files=3):
    identities = identities or {}
    rows = {}
    for c in commits:
        if c["is_merge"] and not include_merges:
            continue
        m = member_of(c, identities)
        r = rows.setdefault(m, {"member": m, "commits": 0, "days": set(),
                                "code_added": 0, "code_deleted": 0,
                                "notebook_added": 0, "notebook_deleted": 0,
                                "other_added": 0, "other_deleted": 0,
                                "_files": defaultdict(int)})
        r["commits"] += 1
        r["days"].add(c["date"])
        for added, deleted, path in c["files"]:
            cat = file_category(path)
            r[f"{cat}_added"] += added
            r[f"{cat}_deleted"] += deleted
            if cat == "code":
                r["_files"][path] += added + deleted
    out = []
    for r in rows.values():
        main = sorted(r["_files"].items(), key=lambda kv: (-kv[1], kv[0]))[:top_files]
        out.append({"member": r["member"], "commits": r["commits"],
                    "active_days": len(r["days"]),
                    "code_added": r["code_added"], "code_deleted": r["code_deleted"],
                    "notebook_added": r["notebook_added"], "notebook_deleted": r["notebook_deleted"],
                    "other_added": r["other_added"], "other_deleted": r["other_deleted"],
                    "main_files": "; ".join(p for p, _ in main)})
    return sorted(out, key=lambda r: (-r["commits"], r["member"]))


def week_start(d):
    return d - timedelta(days=d.weekday())


def weekly_counts(commits, identities=None, include_merges=False):
    """({member: {week_start: commits}}, [every week from the first to the last commit])."""
    identities = identities or {}
    counts = defaultdict(lambda: defaultdict(int))
    days = []
    for c in commits:
        if c["is_merge"] and not include_merges:
            continue
        counts[member_of(c, identities)][week_start(c["date"])] += 1
        days.append(c["date"])
    if not days:
        return {}, []
    weeks, w = [], week_start(min(days))
    while w <= week_start(max(days)):
        weeks.append(w)
        w += timedelta(days=7)
    return {m: dict(v) for m, v in counts.items()}, weeks


TABLE_COLUMNS = ["member", "commits", "active_days", "code_added", "code_deleted",
                 "notebook_added", "notebook_deleted", "other_added", "other_deleted", "main_files"]


def write_table(rows, csv_path, md_path):
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=TABLE_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    heads = ["Member", "Commits", "Active days", "Code +", "Code -", "Notebooks +/-",
             "Other files +/-", "Main files"]
    lines = ["| " + " | ".join(heads) + " |", "|" + "---|" * len(heads)]
    for r in rows:
        lines.append(f"| {r['member']} | {r['commits']} | {r['active_days']} | {r['code_added']} | "
                     f"{r['code_deleted']} | {r['notebook_added']}/{r['notebook_deleted']} | "
                     f"{r['other_added']}/{r['other_deleted']} | {r['main_files']} |")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def write_weekly_csv(counts, weeks, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    members = sorted(counts)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["week_start"] + members)
        for wk in weeks:
            w.writerow([wk.isoformat()] + [counts[m].get(wk, 0) for m in members])


def plot_weekly(counts, weeks, out_path, title="Commits per week"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    members = sorted(counts)
    fig, ax = plt.subplots(figsize=(max(7, 0.7 * len(weeks) + 3), 4.5))
    width = 0.8 / max(len(members), 1)
    for i, m in enumerate(members):
        xs = [k + (i - (len(members) - 1) / 2) * width for k in range(len(weeks))]
        ax.bar(xs, [counts[m].get(wk, 0) for wk in weeks], width=width, label=m)
    ax.set_xticks(range(len(weeks)))
    ax.set_xticklabels([wk.strftime("%d %b") for wk in weeks], rotation=45, ha="right")
    ax.set_xlabel("week starting (Monday)")
    ax.set_ylabel("commits")
    ax.set_title(title)
    ax.legend(fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=".")
    ap.add_argument("--branch", default=None, help="one branch or ref (default: all branches)")
    ap.add_argument("--identities", default=None, help="JSON file merging several names / e-mails")
    ap.add_argument("--include_merges", action="store_true")
    ap.add_argument("--table_csv", default="results/tables/contribution_table.csv")
    ap.add_argument("--table_md", default="results/tables/contribution_table.md")
    ap.add_argument("--weekly_csv", default="results/tables/weekly_commits.csv")
    ap.add_argument("--chart", default="results/figures/weekly_commits.png")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    commits = parse_log(read_log(args.repo, args.branch))
    identities = load_identities(args.identities)
    rows = summarise(commits, identities, args.include_merges)
    counts, weeks = weekly_counts(commits, identities, args.include_merges)
    write_table(rows, args.table_csv, args.table_md)
    write_weekly_csv(counts, weeks, args.weekly_csv)
    if weeks:
        plot_weekly(counts, weeks, args.chart)
    print(open(args.table_md, encoding="utf-8").read())
    print(f"saved {args.table_csv}, {args.table_md}, {args.weekly_csv} and {args.chart}")
    return rows


if __name__ == "__main__":
    main()
