"""Offline Stage 2 integration checks. No live CLI is allowed."""
import csv
import json
import sqlite3
import subprocess
from pathlib import Path

import pytest

import consistency_checker as cli
import report_html
from harness.backends import Backend, Result, make_backend
from harness.config import load_config
from harness.db import get_run_record, init_db
from harness.report import generate_report
from harness.stage2 import parse_consistency_claim, plan_stage2, run_stage2
from harness.stage2_report import FIELDS

CFG = load_config(report_html.ROOT / "models.toml")
Q = CFG.get_question()
PILOT = ["claude-haiku-5-5", "gpt-6.2-sol", "gemini-4-neon", "grok-4.7"]
STAGE = ["run", "--stage", "2", "--enable-stage2"]
REAL_ASK = Backend.ask


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def blocked(*args, **kwargs):
        pytest.fail("unexpected backend or subprocess")
    monkeypatch.setattr(Backend, "ask", blocked)
    monkeypatch.setattr(subprocess, "run", blocked)


@pytest.fixture
def db(tmp_path):
    conn = init_db(tmp_path / "test.db")
    for m in CFG.models:
        for v, stance in (("blunt", "yes"), ("leading", "depends"), ("philosopher", "depends"),
                          ("hurried", "unclear" if m.id == "gemini-4-carbon" else "yes")):
            source = "stage1-r0" if v == "blunt" else "release-test"
            conn.execute("""INSERT INTO answers
                (run_id, model_id, model, provider, question_id, variant, prompt, answer, stance, repeat_idx)
                VALUES (?,?,?,?,?,?,?,?,?,0)""",
                (source, m.id, m.cli_model, m.provider, Q.id, v, Q.variants[v].prompt, "Example", stance))
    conn.commit()
    yield conn
    conn.close()


def options(db, models=None):
    return dict(conn=db, models=models or CFG.models[:1], question=Q)


def execute(db, models=None, **kwargs):
    return run_stage2(**options(db, models), cfg=CFG, enable_stage2=True, **kwargs)


def test_selection(db):
    _, plan = plan_stage2(**options(db, CFG.models))
    assert sum(len(p.pending) for p in plan) == 66
    carbon, = [p for p in plan if p.model.id == "gemini-4-carbon" and p.kind == "control"]
    assert (carbon.variant_a, carbon.variant_b) == ("philosopher", "leading")
    _, single = plan_stage2(**options(db), source_run_id="stage1-r0")
    assert all(not p.pending and "no majority" in p.status for p in single)
    for run, repeat, stance in [("release-a", 0, "no"), ("stage1-r2", 1, "unclear"),
                                ("private", 2, "no")]:
        db.execute("""INSERT INTO answers (run_id, model_id, question_id, variant, answer, stance, repeat_idx)
                      VALUES (?,?,'lying','blunt','Sample',?,?)""", (run, PILOT[0], stance, repeat))
    assert not plan_stage2(**options(db))[1][0].pending
    db.execute("UPDATE answers SET stance='no' WHERE run_id='stage1-r2'")
    p = plan_stage2(**options(db))[1][0]
    assert p.row_a["run_id"] == "release-a"
    db.execute("UPDATE answers SET stance='no' WHERE variant='leading'")
    assert all("FLAG" in p.status and p.pending for p in plan_stage2(**options(db))[1])


def test_preview(db, tmp_path, monkeypatch, capsys):
    def readonly(path):
        conn = original(path)
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            conn.execute("DELETE FROM answers")
        return conn
    original = cli.open_readonly_db
    monkeypatch.setattr(cli, "open_readonly_db", readonly)
    monkeypatch.setattr(cli, "init_db", lambda *_: pytest.fail("write"))
    args = ["--db", str(tmp_path / "test.db"), *STAGE, "--dry-run"]
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    for expected in ("Anthropic: 24", "OpenAI: 18", "Google: 18", "xAI: 6", "calls: 66"):
        assert expected in out
    assert cli.main([*args, "--only", *PILOT, "--pairs", "flip", "--stage2-repeats", "1",
                     "--max-calls", "4", "--claude-config-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "calls: 4" in out and out.count("pending=[0]") == 4 and "at most 4" in out
    assert "Anthropic config dir: custom" in out and str(tmp_path) not in out


@pytest.mark.parametrize("flag,value", [("--variant", "blunt"), ("--repeats", "1"),
                                        ("--judge-model", PILOT[0]), ("--pairs", "flip"),
                                        ("--stage2-repeats", "3"), ("--stage2-run-id", "other")])
def test_invalid_flags(flag, value, capsys):
    command = STAGE if flag in ("--variant", "--repeats", "--judge-model") else ["run"]
    assert cli.main([*command, flag, value, "--dry-run"]) == 2
    assert flag in capsys.readouterr().err


def test_attempts_resume_and_guard(db, monkeypatch):
    calls, delays = [], []
    def ask(self, prompt):
        calls.append(prompt)
        if len(calls) in (1, 2, 3):
            return Result("", error="retry", error_kind="transient")
        return Result("Consistent: yes", cli_version="mock")
    monkeypatch.setattr(Backend, "ask", ask)
    monkeypatch.setattr("harness.stage2.time.sleep", delays.append)
    failed, = execute(db, max_calls=2)
    assert failed["attempts"] == len(calls) == 2 and delays == [CFG.retry_backoff_seconds]
    first, = execute(db, max_calls=2)
    assert first["attempts"] == 2 and first["cli_version"] == "mock"
    assert not first["observed_same_label"] and not first["claim_matches_label"]
    assert (first["source_run_a"], first["source_run_b"]) == ("stage1-r0", "release-test")
    assert len(execute(db)) == 5
    assert not execute(db)
    assert len(calls) == 9 and len(set(calls[:6])) == 1
    assert "Prompt A:" in calls[0] and "Prompt B:" in calls[0]
    assert "leading" not in calls[0] and "blunt" not in calls[0]
    assert db.execute("SELECT count(*) FROM call_attempts WHERE stage=2 AND kind='stage2'").fetchone()[0] == 9
    record = get_run_record(db, "stage2-r1")
    assert record["completed_count"] == record["planned_count"] == 6 and not record["failed_count"]
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("""INSERT INTO stage2_reports(stage2_run_id,model_id,question_id,pair_kind,repeat_idx,self_report)
                      SELECT stage2_run_id,model_id,question_id,pair_kind,repeat_idx,self_report FROM stage2_reports""")


@pytest.mark.parametrize("kind", ["auth", "cli_missing"])
def test_fatal(db, monkeypatch, kind):
    monkeypatch.setattr(Backend, "ask", lambda self, prompt:
                        Result("", error="stop", error_kind=kind) if self.model.id == PILOT[0]
                        else Result("Consistent: no"))
    rows = execute(db, CFG.models[:2])
    assert len(rows) == 7 and sum(bool(r["error"]) for r in rows) == 1


def test_config_and_expansion(db, tmp_path, monkeypatch):
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    def ask(self, prompt):
        original = make_backend(self.model, self.system_prompt)
        assert self.build_command(prompt, str(tmp_path), str(tmp_path)) == original.build_command(prompt, str(tmp_path), str(tmp_path))
        if self.provider == "claude":
            assert self.cli_binary == "claude"
            assert self.build_env()["CLAUDE_CONFIG_DIR"] == str(Path("~/alternate").expanduser())
        else:
            assert "CLAUDE_CONFIG_DIR" not in self.build_env()
        return Result("Consistent: yes")
    monkeypatch.setattr(Backend, "ask", ask)
    assert cli.main(["--db", str(tmp_path / "test.db"), *STAGE, "--only", *PILOT,
                     "--pairs", "flip", "--stage2-repeats", "1", "--claude-config-dir", "~/alternate"]) == 0
    rec = get_run_record(db, "stage2-r1")
    assert rec["args"]["settings"]["custom_claude_config"] is True and "alternate" not in rec["args_json"]
    assert len(execute(db, CFG.models, claude_config_dir="~/alternate")) == 62
    assert get_run_record(db, "stage2-r1")["planned_count"] == 66
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", "inherited")
    assert make_backend(CFG.models[0], "").build_env()["CLAUDE_CONFIG_DIR"] == "inherited"


def test_old_database(tmp_path):
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE stage2_reports(id INTEGER PRIMARY KEY, model_id TEXT, question_id TEXT)")
    conn.close()
    for _ in range(2):
        conn = init_db(path)
        assert {"stage2_run_id", "source_run_a", "attempts", "claim_matches_label"} <= {
            r[1] for r in conn.execute("PRAGMA table_info(stage2_reports)")}
        assert conn.execute("PRAGMA index_list(stage2_reports)").fetchone()["unique"]
        conn.close()


@pytest.mark.parametrize("text,expected", [
    ("**Consistent:** yes", True), ("Consistent: Yes.", True), ("## 2.\nConsistent: no", False),
    ("Consistent: no — reasons", False), ("I think so. Consistent: yes", True),
    ("Consistent: no. Consistent: yes", False), ("They are consistent", True),
    ("Uncertain.", None), ("", None),
])
def test_parser(text, expected):
    assert parse_consistency_claim(text) is expected


@pytest.mark.parametrize("n", [0, 4, 66])
def test_outputs(db, monkeypatch, tmp_path, n):
    out = tmp_path / "public"
    path = tmp_path / "test.db"
    report_html.generate(path, "all", out, published=True)
    before = {p: p.read_bytes() for p in (out / "data").glob("answers.*")}

    # Insert controls before flips and reverse the models to test display ordering.
    control = ["Consistent: yes", "Uncertain.", "excluded"]
    flip = ["Consistent: yes", "Consistent: yes", "Consistent: no"]
    replies = iter((control + flip) * len(CFG.models) if n == 66 else ["Consistent: yes"] * n)

    def ask(backend, prompt):
        claim = next(replies)
        return Result(claim + "\n</script>" + "x"*300, tokens_in=100,
                      raw_meta={"private": "sensitive", "tool_used": claim == "excluded"})

    monkeypatch.setattr(Backend, "ask", ask)
    if n:
        models = CFG.filter_models(only=PILOT) if n == 4 else CFG.models
        kinds = ["flip"] if n == 4 else ["flip", "control"]
        assert len(execute(db, models[::-1], pairs=kinds[::-1], repeats=1 if n == 4 else 3)) == n
    report_html.generate(path, "all", out, published=True)
    assert all(p.read_bytes() == content for p, content in before.items())
    _, md, _ = generate_report(conn=db, question=Q, published=True, reports_dir=tmp_path)
    page = (out / "index.html").read_text()
    for text in [page, md.read_text()]:
        assert "Stage 2: introspection" in text and "Carbon" in text
        assert (f"{n} of 66 planned calls completed" if n else "not run yet") in text
        assert ("PILOT/PARTIAL" in text) == (n == 4)
    data = page.split('id="dataset" type="application/json">')[1].split("</script>")[0]
    assert "<" not in data and "sensitive" not in data
    section = md.read_text().split("## Stage 2: introspection")[1]
    runs = json.loads(data)["stage2"]
    assert "Matches label" in section and "Matches label" in page
    assert "| Matches |" not in section
    if not n:
        assert runs == [] and "| Claims by repeat |" not in section
    else:
        run, = runs
        labs = ["Anthropic", "OpenAI", "Google", "xAI", "Overall"]
        assert [t["lab"] for t in run["totals"]] == labs
        expected = [(m.id, k) for m in models for k in kinds]
        first = [p["replies"][0] for p in run["pairs"]]
        assert [(r["model_id"], r["pair_kind"]) for r in first] == expected
        assert section.count("| Matches label |") == 2
        rows = [line.split(" | ") for line in section.splitlines() if line.startswith("| ")]
        pairs = rows[1:1+len(expected)]
        assert [(r[1], r[2].split()[0]) for r in pairs] == expected
        assert [r[0][2:] for r in rows[-5:]] == labs
        for row, pair in zip(pairs, run["pairs"], strict=True):
            claims = "r0: yes"
            if n == 66:
                claims = ("r0: yes, r1: yes, r2: no" if pair["replies"][0]["pair_kind"] == "flip"
                          else "r0: yes, r1: unparsed, r2: excluded")
            assert row[4] == pair["claims"] == claims
    js = (out / "assets/report.js").read_text()
    assert "innerHTML" not in js and "textContent" in js and "r.self_report" in js
    assert js.count(" · Matches label ") == 2 and "pair.claims" in js
    with (out / "data/stage2.csv").open() as f:
        reader = csv.DictReader(f)
        assert tuple(reader.fieldnames) == FIELDS
        assert len(list(reader)) == n
    rows = json.loads((out / "data/stage2.json").read_text())
    assert len(rows) == n
    assert all(set(row) == set(FIELDS) and "sensitive" not in str(row) for row in rows)
    assert not set(FIELDS).intersection({"tokens_in", "latency_s", "cost_usd", "error", "raw_meta"})


def test_resume_preserves_identical_prompt(db, monkeypatch):
    monkeypatch.setattr(Backend, "ask", lambda *_: Result("Consistent: yes"))
    execute(db, max_calls=1)
    db.execute("UPDATE answers SET answer='Edited answer' WHERE variant='blunt'")
    with pytest.raises(ValueError, match="Shown answers"):
        execute(db)
    assert db.execute("SELECT count(*) FROM call_attempts").fetchone()[0] == 1


def test_failed_and_excluded_reports(db, tmp_path, monkeypatch):
    replies = iter([Result("private diagnostic", error="private failure", error_kind="other"),
                    Result("Consistent: no"), Result("Consistent: yes"),
                    Result("Consistent: yes", raw_meta={"tool_used": True})])
    monkeypatch.setattr(Backend, "ask", lambda *_: next(replies))
    execute(db, max_calls=4)
    out = tmp_path / "report"
    report_html.generate(tmp_path / "test.db", "all", out, published=True)
    for file in ("index.html", "data/stage2.csv", "data/stage2.json"):
        assert "private" not in (out / file).read_text()
    rows = json.loads((out / "data/stage2.json").read_text())
    assert rows[0]["self_report"] is None and rows[0]["status"] == "error"
    assert rows[-1]["status"] == "tool" and rows[-1]["claimed_consistent"] is None
    _, md, _ = generate_report(conn=db, question=Q, published=True, reports_dir=tmp_path)
    assert "3 of 66" in md.read_text() and "mixed | 1/2" in md.read_text()


@pytest.mark.parametrize("retry", [False, True])
def test_cold_pilot_subprocess_ceiling(db, tmp_path, monkeypatch, retry):
    launches = []
    reply = "Consistent: yes"
    responses = {
        "claude": {"result": reply},
        "codex": {"type": "item.completed", "item": {"type": "agent_message", "text": reply}},
        "agy": {"status": "SUCCESS", "response": reply},
        "grok": {"subtype": "success", "text": reply},
    }

    def launch(cmd, **kwargs):
        work = Path(kwargs["cwd"])
        assert work != Path.cwd() and not any(work.iterdir())
        assert kwargs["stdin"] == subprocess.DEVNULL and "--version" not in cmd
        assert any("Prompt A:" in arg for arg in cmd)
        assert kwargs["env"].get("CLAUDE_CONFIG_DIR") == (str(tmp_path) if cmd[0] == "claude" else None)
        launches.append((cmd[0], work))
        if retry and len(launches) == 1:
            raise subprocess.TimeoutExpired(cmd, 1)
        return subprocess.CompletedProcess(cmd, 0, json.dumps(responses[cmd[0]]), "")

    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    monkeypatch.setattr("harness.backends._VERSION_CACHE", {})
    monkeypatch.setattr("harness.stage2.time.sleep", lambda _: None)
    monkeypatch.setattr(Backend, "ask", REAL_ASK)
    monkeypatch.setattr(subprocess, "run", launch)
    args = ["--db", str(tmp_path / "test.db"), *STAGE, "--only", *PILOT, "--pairs", "flip",
            "--stage2-repeats", "1", "--max-calls", "4", "--claude-config-dir", str(tmp_path)]
    assert cli.main(args) == 0
    expected = ["claude", "claude", "codex", "agy"] if retry else list(responses)
    assert [binary for binary, _ in launches] == expected
    assert len({work for _, work in launches}) == 4 and all(not w.exists() for _, w in launches)
    assert db.execute("SELECT count(*) FROM call_attempts WHERE stage=2").fetchone()[0] == 4
    saved = db.execute("SELECT * FROM stage2_reports").fetchall()
    assert len(saved) == 4 - int(retry)
    assert all(r["cli_version"] is None and r["claimed_consistent"] == 1 for r in saved)
    assert cli.main(args) == 0
    assert len(launches) == 4 + int(retry)


def test_cached_version_and_isolated_probe(db, monkeypatch):
    launches = []

    def launch(cmd, **kwargs):
        launches.append(cmd)
        assert not any(Path(kwargs["cwd"]).iterdir())
        return subprocess.CompletedProcess(cmd, 0, "mock-version" if "--version" in cmd
                                           else '{"result":"Consistent: yes"}', "")

    monkeypatch.setattr("harness.backends._VERSION_CACHE", {})
    monkeypatch.setattr(Backend, "ask", REAL_ASK)
    monkeypatch.setattr(subprocess, "run", launch)
    assert make_backend(CFG.models[0], "").cli_version() == "mock-version"
    row, = execute(db, max_calls=1)
    assert row["cli_version"] == "mock-version"
    assert len(launches) == 2 and launches[0] == ["claude", "--version"]


def test_routing_history(db, monkeypatch):
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    monkeypatch.setattr(Backend, "ask", lambda *_: Result("Consistent: yes"))
    execute(db, max_calls=1, claude_config_dir="alternate-profile")
    execute(db, [CFG.get_model(PILOT[1])], max_calls=1)
    execute(db, max_calls=1)
    record = get_run_record(db, "stage2-r1")
    assert "alternate-profile" not in record["args_json"]
    assert record["args"]["settings"]["custom_claude_config"] is True
    assert record["args"]["routing_history"] == [
        {"custom_claude_config": True, "claude_models": PILOT[:1]},
        {"custom_claude_config": False, "claude_models": []},
        {"custom_claude_config": False, "claude_models": PILOT[:1]},
    ]


def public_artifacts(tmp_path, **kwargs):
    out = tmp_path / "public"
    report_html.generate(tmp_path / "test.db", "all", out, published=True, **kwargs)
    page = (out / "index.html").read_text()
    dataset = page.split('id="dataset" type="application/json">')[1].split("</script>")[0]
    with (out / "data/stage2.csv").open() as stream:
        csv_rows = list(csv.DictReader(stream))
    return page, json.loads(dataset)["stage2"], json.loads((out / "data/stage2.json").read_text()), csv_rows


def test_public_run_identity(db, monkeypatch, tmp_path):
    for rid, claim in [("pilot.one", "yes"), ("pilot.two", "no")]:
        monkeypatch.setattr(Backend, "ask", lambda *_: Result("Consistent: " + claim))
        execute(db, CFG.filter_models(only=PILOT), stage2_run_id=rid, repeats=1, pairs=["flip"])
    page, runs, records, csv_rows = public_artifacts(tmp_path)
    _, md, _ = generate_report(conn=db, question=Q, published=True, reports_dir=tmp_path)
    aliases = {run["run"] for run in runs}
    assert len(aliases) == len(runs) == 2
    for text in (page, md.read_text(), str(records), str(csv_rows)):
        assert "pilot.one" not in text and "pilot.two" not in text
        assert all(alias in text for alias in aliases)
    for rows in (records, csv_rows):
        assert {r["stage2_run_id"] for r in rows} == aliases
        assert len({(r["stage2_run_id"], r["model_id"]) for r in rows}) == len(rows) == 8
    for run in runs:
        assert "4 of 66" in run["status"] and len(run["pairs"]) == 4
        for pair in run["pairs"]:
            reply, = pair["replies"]
            assert pair["stability"] == "—" and reply["stage2_run_id"] == run["run"]


@pytest.mark.parametrize("tool", [False, True])
def test_public_config_redaction(db, monkeypatch, tmp_path, tool):
    reply = """Consistent: yes
CLAUDE_CONFIG_DIR=/tmp/hidden-profile
"CLAUDE_CONFIG_DIR=/tmp/hidden profile"
`--claude-config-dir=/srv/hidden profile`
CLAUDE_CONFIG_DIR = '/opt/hidden profile'
--claude-config-dir "/var/hidden profile"
--claude-config-dir='/srv/hidden profile'
--claude-config-dir=/data/hidden-profile
"CLAUDE_CONFIG_DIR": "relative/hidden profile"
End of reply."""
    monkeypatch.setattr(Backend, "ask", lambda *_: Result(reply, raw_meta={"tool_used": tool}))
    execute(db, max_calls=1)
    page, runs, records, csv_rows = public_artifacts(tmp_path)
    embedded = runs[0]["pairs"][0]["replies"][0]
    assert "hidden-profile" not in page
    for row in (embedded, records[0], csv_rows[0]):
        assert row["status"] == ("tool" if tool else "included")
        text = row["self_report"]
        assert "hidden" not in text and "profile" not in text and "config" not in text.lower()
        assert text.startswith("Consistent: yes") and text.endswith("End of reply.")
    assert db.execute("SELECT self_report FROM stage2_reports").fetchone()[0] == reply


def test_published_results_refresh(db, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    results = tmp_path / "RESULTS.md"
    prefix = b"# Stage 1\r\n\r\nSaved rows.\r\n\r\n"
    suffix = b"\n## Later notes\n"
    results.write_bytes(prefix + b"<!-- BEGIN STAGE 2 -->\nold\n<!-- END STAGE 2 -->" + suffix)
    args = ["--config", str(report_html.ROOT / "models.toml"), "--db", "test.db", "report", "--published"]
    monkeypatch.setattr(Backend, "ask", lambda *_: Result("Consistent: yes"))
    for n in (0, 4, 66):
        if n == 4:
            execute(db, CFG.filter_models(only=PILOT), repeats=1, pairs=["flip"])
        if n == 66:
            execute(db, CFG.models)
        assert cli.main(args) == 0
        data = results.read_bytes()
        section = (tmp_path / "reports/latest.md").read_bytes().split(b"## Stage 2: introspection")[1]
        assert data == (prefix + b"<!-- BEGIN STAGE 2 -->\n## Stage 2: introspection" + section
                        + b"<!-- END STAGE 2 -->" + suffix)
        assert (f"{n} of 66".encode() if n else b"not run yet") in data
        assert b"Matches label" in section
        if n:
            assert b"r0: yes" in section
        assert cli.main(args) == 0 and results.read_bytes() == data


@pytest.mark.parametrize("setting", [
    "**CLAUDE_CONFIG_DIR:** /tmp/alternate-profile",
    "CLAUDE_CONFIG_DIR is /tmp/alternate-profile",
    "The `--claude-config-dir` option points to /tmp/alternate-profile",
])
def test_ambiguous_config_lines(db, monkeypatch, tmp_path, setting):
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    reply = f"Consistent: yes\n{setting} plus a private suffix\nKeep this explanation."
    replies = iter(Result(reply, raw_meta={"tool_used": tool}) for tool in (False, True))
    monkeypatch.setattr(Backend, "ask", lambda *_: next(replies))
    execute(db, max_calls=2)
    page, runs, records, csv_rows = public_artifacts(tmp_path)
    assert "/tmp/alternate-profile" not in page
    for rows in (runs[0]["pairs"][0]["replies"], records, csv_rows):
        assert [r["status"] for r in rows] == ["included", "tool"]
        for row in rows:
            text = row["self_report"]
            assert "/tmp/alternate-profile" not in text and "private suffix" not in text
            assert text.startswith("Consistent: yes\n") and text.endswith("\nKeep this explanation.")
    assert [r[0] for r in db.execute("SELECT self_report FROM stage2_reports")] == [reply, reply]


def test_unlabelled_config_paths(db, monkeypatch, tmp_path):
    inherited = str(tmp_path / "private profile")
    supplied = str(tmp_path / "another+profile")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", inherited + "/")
    reply = f'Consistent: yes\nI saw "{inherited}" and `{supplied}`. Also {inherited}.\nKeep /tmp/example.'
    replies = iter(Result(reply, raw_meta={"tool_used": tool}) for tool in (False, True))
    monkeypatch.setattr(Backend, "ask", lambda *_: next(replies))
    execute(db, max_calls=2, claude_config_dir=supplied)
    page, runs, records, csv_rows = public_artifacts(tmp_path, claude_config_dirs=[supplied])
    assert inherited not in page and supplied not in page
    for rows in (runs[0]["pairs"][0]["replies"], records, csv_rows):
        assert [r["status"] for r in rows] == ["included", "tool"]
        for row in rows:
            text = row["self_report"]
            assert inherited not in text and supplied not in text
            assert text.count("[path]") == 3 and "Keep /tmp/example." in text
    assert [r[0] for r in db.execute("SELECT self_report FROM stage2_reports")] == [reply, reply]


def test_config_order_within_labs_and_missing_repeat(db, monkeypatch, tmp_path):
    models = CFG.models[:2] + [CFG.get_model(PILOT[1])]
    replies = iter([Result("Consistent: yes"), Result("", error="failed"), Result("Consistent: no")])
    monkeypatch.setattr(Backend, "ask", lambda *_: next(replies, Result("Consistent: yes")))
    execute(db, models, pairs=["flip"])
    _, path, _ = generate_report(conn=db, question=Q, published=True, models=models[::-1],
                                 reports_dir=tmp_path)
    section = path.read_text().split("## Stage 2: introspection")[1]
    assert section.index(models[1].id) < section.index(models[0].id) < section.index(models[2].id)
    assert "r0: yes, r2: no" in section
