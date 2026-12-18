import os
import subprocess
from datetime import date

from src.tools import git_report as G


def _git(repo, *args, env=None):
    e = dict(os.environ)
    e.update(env or {})
    subprocess.check_call(["git", "-C", str(repo), *args], env=e,
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _commit(repo, name, email, day, files, msg):
    for rel, content in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
    _git(repo, "add", "-A")
    stamp = f"{day}T12:00:00"
    _git(repo, "-c", f"user.name={name}", "-c", f"user.email={email}", "commit", "-m", msg,
         env={"GIT_AUTHOR_DATE": stamp, "GIT_COMMITTER_DATE": stamp})


def test_file_category():
    assert G.file_category("src/a.py") == "code"
    assert G.file_category("configs/x.YAML") == "code"
    assert G.file_category("n.ipynb") == "notebook"
    assert G.file_category("results/runs/x.json") == "other"
    assert G.file_category("data/splits/train.csv") == "other"


def test_parse_log_text():
    text = ("@@aaa|a@x.com|Ann|2026-12-01|\n"
            "3\t1\tsrc/a.py\n-\t-\timg.png\n\n"
            "@@bbb|b@x.com|Bob|2026-12-02|aaa ccc\n")
    commits = G.parse_log(text)
    assert [c["is_merge"] for c in commits] == [False, True]
    assert commits[0]["files"] == [(3, 1, "src/a.py"), (0, 0, "img.png")]
    assert commits[0]["date"] == date(2026, 12, 1)


def test_report_on_a_temporary_repository(tmp_path):
    repo = tmp_path / "r"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _commit(repo, "Ann", "ann@x.com", "2026-11-30", {"src/a.py": "1\n2\n3\n"}, "a")          # Monday
    _commit(repo, "Ann", "ann@x.com", "2026-11-30", {"src/b.py": "1\n"}, "b")                 # same day
    _commit(repo, "Bob", "bob@y.com", "2026-12-14", {"results/r.json": "{}\n", "n.ipynb": "x\n"}, "c")
    _commit(repo, "Bobby", "bobby@z.com", "2026-12-15", {"src/c.py": "1\n2\n"}, "d")

    ids = tmp_path / "ids.json"
    ids.write_text('{"Bob": ["bob@y.com", "bobby@z.com"]}')
    commits = G.parse_log(G.read_log(str(repo)))
    rows = {r["member"]: r for r in G.summarise(commits, G.load_identities(str(ids)))}

    assert rows["Ann"]["commits"] == 2 and rows["Ann"]["active_days"] == 1
    assert rows["Ann"]["code_added"] == 4 and rows["Ann"]["main_files"].startswith("src/a.py")
    assert rows["Bob"]["commits"] == 2 and rows["Bob"]["active_days"] == 2
    assert rows["Bob"]["code_added"] == 2
    assert rows["Bob"]["notebook_added"] == 1 and rows["Bob"]["other_added"] == 1

    counts, weeks = G.weekly_counts(commits, G.load_identities(str(ids)))
    assert weeks[0] == date(2026, 11, 30) and weeks[-1] == date(2026, 12, 14)
    assert len(weeks) == 3                                   # the silent week in between is kept
    assert counts["Ann"][date(2026, 11, 30)] == 2
    assert counts["Bob"][date(2026, 12, 14)] == 2

    out = G.main(["--repo", str(repo), "--identities", str(ids),
                  "--table_csv", str(tmp_path / "t.csv"), "--table_md", str(tmp_path / "t.md"),
                  "--weekly_csv", str(tmp_path / "w.csv"), "--chart", str(tmp_path / "c.png")])
    assert len(out) == 2
    assert (tmp_path / "c.png").exists() and (tmp_path / "w.csv").exists()
