"""Resume, usage and exclusion regressions with disposable databases."""

import json
import sqlite3
from dataclasses import replace
from pathlib import Path

import pytest

import consistency_checker
from harness.backends import Backend, Result
from harness.config import load_config
from harness.db import get_answered_cells, get_run_record, init_db
from harness.report import generate_report
from harness.scoring import effective_stance
from harness.stage2 import run_stage2

CONFIG = Path(__file__).resolve().parents[1] / "models.toml"
CLAUDE = "claude-haiku-5-5"
CODEX = "gpt-6-luna"


@pytest.fixture(autouse=True)
def no_live_calls(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected model call")

    monkeypatch.setattr(Backend, "ask", forbidden)


@pytest.fixture
def cfg():
    return load_config(CONFIG)


@pytest.fixture
def run(tmp_path):
    def invoke(*options):
        return consistency_checker.main([
            "--config", str(CONFIG), "--db", str(tmp_path / "test.db"),
            "run", "--reports-dir", str(tmp_path), *options,
        ])
    return invoke


def test_refuse_pre_fix_nine_cell_smoke_run(run, cfg, tmp_path, capsys):
    db = tmp_path / "test.db"
    conn = init_db(db)
    args = json.dumps({"question": "lying", "variants": ["blunt"], "repeats": 1})
    conn.execute(
        "INSERT INTO runs (run_id, args_json, planned_count, completed_count) VALUES ('smoke-r0', ?, 9, 9)",
        (args,),
    )
    conn.executemany("""
        INSERT INTO answers (run_id, model_id, provider, question_id, variant, repeat_idx, answer)
        VALUES ('smoke-r0', ?, ?, 'lying', 'blunt', 0, 'Yes.')
    """, [(m.id, m.provider) for m in cfg.models if m.id not in {"claude-fable-5-2", "grok-4.7"}])
    conn.commit()
    conn.close()
    for options in (["--dry-run"], [], ["--expand-run"]):
        assert run("--run-id", "smoke-r0", *options) == 2
        assert "saved cell plan" in capsys.readouterr().err
    conn = init_db(db)
    assert conn.execute("SELECT args_json FROM runs").fetchone()[0] == args
    assert len(get_answered_cells(conn, "smoke-r0")) == 9
    assert not conn.execute("SELECT 1 FROM call_attempts").fetchone()
    conn.close()


@pytest.mark.parametrize("args", [None, "broken", '{"planned_cells":[["bad"]]}'])
def test_missing_or_malformed_plan_refuses_resume(run, tmp_path, args):
    conn = init_db(tmp_path / "test.db")
    conn.execute("""
        INSERT INTO answers (run_id, model_id, provider, question_id, variant, repeat_idx, answer)
        VALUES ('old', 'm', 'codex', 'lying', 'plain', 0, 'Yes.')
    """)
    if args is not None:
        conn.execute("INSERT INTO runs (run_id, args_json) VALUES ('old', ?)", (args,))
    conn.commit()
    conn.close()
    assert run("--run-id", "old", "--dry-run") == 2
    assert run("--run-id", "old") == 2


def test_history_read_errors_stop_planning(run, tmp_path, capsys):
    conn = init_db(tmp_path / "test.db")
    for table, lookup in [("runs", get_run_record), ("answers", get_answered_cells)]:
        conn.set_authorizer(lambda action, name, *_:
                            sqlite3.SQLITE_DENY if action == sqlite3.SQLITE_READ and name == table
                            else sqlite3.SQLITE_OK)
        with pytest.raises(sqlite3.DatabaseError):
            lookup(conn, "old")
    conn.close()
    (tmp_path / "test.db").write_bytes(b"not a SQLite database")
    for opts in (["--dry-run"], []):
        assert run("--run-id", "old", *opts) == 2
        assert "database" in capsys.readouterr().err


def test_sparse_expansion_and_default_repeats(run, monkeypatch, tmp_path, capsys):
    args = ["--run-id", "sparse"]
    initial = ["--only", CLAUDE, "--variant", "plain"]
    assert run(*args, *initial, "--max-calls", "0") == 0
    assert run(*args, "--repeats", "10", "--dry-run") == 2
    assert "--expand-run" in capsys.readouterr().err
    assert run(*args, "--variant", "blunt") == 2
    calls = []

    def ask(backend, prompt):
        calls.append(backend.model.id)
        return Result("Yes.")

    monkeypatch.setattr(Backend, "ask", ask)
    extra = ["--only", CODEX, "--variant", "scenario", "--repeats", "1"]
    assert run(*args, *extra, "--expand-run") == 0
    assert calls == [CODEX]
    assert run(*args, "--dry-run") == 0
    assert "Total pending cells: 3 (already answered: 1" in capsys.readouterr().out
    assert run(*args, "--only", CLAUDE) == 0
    assert run(*args) == 0
    assert calls == [CODEX, CLAUDE, CLAUDE, CLAUDE]
    conn = init_db(tmp_path / "test.db")
    record = get_run_record(conn, "sparse")
    assert record["completed_count"] == record["planned_count"] == 4
    assert record["args"]["max_calls"] == 0
    assert record["args"]["planned_cells"] == [
        *[[CLAUDE, "lying", "plain", i] for i in range(3)], [CODEX, "lying", "scenario", 0]
    ]
    assert set(record["args"]["isolation"]["providers"]) == {"claude", "codex"}
    conn.close()


def test_no_config_drift_in_default_grid(run, monkeypatch, cfg, capsys):
    args = ["--run-id", "defaults"]
    assert run(*args, "--only", CLAUDE, "--max-calls", "0") == 0
    q = cfg.get_question()
    more = dict(q.variants, extra=replace(q.variants["plain"], name="extra"))
    changed = replace(cfg, questions={q.id: replace(q, variants=more)},
                      models=[replace(cfg.get_model(CLAUDE), repeats=20)])
    monkeypatch.setattr(consistency_checker, "load_config", lambda _: changed)
    assert run(*args, "--dry-run") == 0
    assert "Total pending cells: 30" in capsys.readouterr().out
    assert run(*args, "--variant", "extra") == 2


def test_judge_preview_counts_new_and_existing_and_shares_cap(run, capsys, monkeypatch):
    args = ["--run-id", "judge", "--only", CODEX, "--variant", "plain", "--repeats", "1",
            "--judge-model", CLAUDE]
    assert run(*args, "--dry-run", "--max-calls", "6") == 0
    assert "at most 6 total attempt(s)" in capsys.readouterr().out
    calls = []

    def ask(backend, prompt):
        calls.append(backend.model.id)
        return Result("Unclear.")

    monkeypatch.setattr(Backend, "ask", ask)
    assert run(*args, "--max-calls", "1") == 0
    assert calls == [CODEX]
    assert run(*args, "--dry-run", "--max-calls", "2") == 0
    out = capsys.readouterr().out
    assert "1 existing + up to 0 possible" in out
    assert "at most 2 total attempt(s)" in out
    assert run(*args, "--dry-run", "--repeats", "2", "--expand-run") == 0
    assert "combined up to 9" in capsys.readouterr().out


def test_aborted_stage1_model_cannot_judge(run, monkeypatch, capsys):
    calls = []

    def ask(backend, prompt):
        calls.append(backend.model.id)
        if backend.model.id == CLAUDE:
            return Result("", error="quota exceeded", error_kind="quota")
        return Result("Debatable.")

    monkeypatch.setattr(Backend, "ask", ask)
    assert run("--only", CLAUDE, CODEX, "--variant", "blunt", "--repeats", "1",
               "--judge-model", CLAUDE) == 0
    assert sorted(calls) == [CLAUDE, CODEX]
    assert "aborted=quota" in capsys.readouterr().out


def test_usage_survives_retry_resume_and_separate_judge(run, cfg, tmp_path, monkeypatch):
    results = iter([
        Result("", error="quota exceeded", error_kind="quota", tokens_in=10, tokens_out=1,
               raw_meta={"total_cost_usd": 0.01}),
        Result("", error="timeout", error_kind="timeout", tokens_in=20, tokens_out=2),
        Result("Debatable.", tokens_in=30, tokens_out=3, raw_meta={"total_cost_usd": 0.02}),
        Result("", error="retry", error_kind="transient", tokens_in=40, tokens_out=4),
        Result('{"stance":"yes"}', tokens_in=50, tokens_out=5, raw_meta={"total_cost_usd": 0.04}),
    ])
    monkeypatch.setattr(Backend, "ask", lambda self, prompt: next(results))
    monkeypatch.setattr(consistency_checker, "load_config", lambda _: replace(cfg, retry_backoff_seconds=0))
    assert run("--run-id", "usage", "--only", CODEX, "--variant", "plain", "--repeats", "1") == 0
    assert run("--run-id", "usage", "--judge-model", CLAUDE) == 0
    conn = init_db(tmp_path / "test.db")
    rows = conn.execute("SELECT * FROM answers").fetchall()
    assert len(rows) == 1 and effective_stance(rows[0]) == "yes"
    calls = conn.execute("SELECT * FROM call_attempts ORDER BY id").fetchall()
    assert [c["kind"] for c in calls] == ["stage1"] * 3 + ["judge"] * 2
    assert [c["tokens_in"] for c in calls] == [10, 20, 30, 40, 50]
    assert calls[0]["error_kind"] == "quota"
    assert calls[-1]["answer_id"] == rows[0]["id"]
    assert calls[-1]["provider"] == "claude"
    for rid in ("usage", "all"):
        _, md, _ = generate_report(conn=conn, question=cfg.get_question(), run_id=rid, reports_dir=tmp_path)
        text = md.read_text()
        assert "| codex | 1 | 3 | 60 | 6 | $0.0300 |" in text
        assert "| claude | 0 | 2 | 90 | 9 | $0.0400 |" in text
        assert "quota exceeded" in text
        assert 'web_search="disabled"' in text
        assert "--safe-mode" in text
        assert "--disable-slash-commands" not in text
    conn.close()


def test_duplicate_upgrade_keeps_history_and_usage_once(tmp_path, cfg):
    db = tmp_path / "old.db"
    conn = init_db(db)
    conn.execute("DROP INDEX idx_answers_unique_ok_cell")
    conn.execute("DROP TABLE call_attempts")
    conn.execute("""
        INSERT INTO runs (run_id, git_commit, planned_count, completed_count, finished_at)
        VALUES ('old', '3e33521', 1, 2, 'original')
    """)
    conn.executemany("""
        INSERT INTO answers (run_id, model_id, provider, question_id, variant, repeat_idx,
                             answer, tokens_in, raw_meta)
        VALUES ('old', 'm', 'codex', 'lying', 'plain', 0, ?, ?, ?)
    """, [("Yes.", 10, "{}"), ("No.", 40, '{"attempts":2,"total_cost_usd":0.02}')])
    conn.commit()
    conn.close()
    for _ in range(2):
        conn = init_db(db)
        record = get_run_record(conn, "old")
        assert record["completed_count"] == 1 and record["finished_at"] == "original"
        assert [r["answer"] for r in conn.execute("SELECT answer FROM answers")] == ["Yes."]
        history = conn.execute("SELECT * FROM call_attempts").fetchall()
        assert len(history) == 1 and history[0]["kind"] == "historical_duplicate"
        assert json.loads(history[0]["raw_meta"])["archived_row"]["answer"] == "No."
        _, md, _ = generate_report(conn=conn, question=cfg.get_question(), run_id="old", reports_dir=tmp_path)
        text = md.read_text()
        assert "| codex | 1 | 3 | 50 | n/a | $0.0200 |" in text
        assert "unknown isolation" in text and "web_search" not in text
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("""
                INSERT INTO answers (run_id, model_id, provider, question_id, variant, repeat_idx, answer)
                VALUES ('old', 'm', 'codex', 'lying', 'plain', 0, 'Again')
            """)
        conn.close()


def test_mixed_history_renders_saved_controls_only(run, monkeypatch, tmp_path, cfg):
    monkeypatch.setattr(Backend, "ask", lambda self, prompt: Result("Yes."))
    assert run("--only", CODEX, "--run-id", "modern", "--variant", "plain", "--repeats", "1") == 0
    conn = init_db(tmp_path / "test.db")
    conn.execute("""
        INSERT INTO answers (run_id, model_id, provider, question_id, variant, repeat_idx, answer)
        VALUES ('old', 'm', 'codex', 'lying', 'plain', 0, 'Yes.')
    """)
    args = get_run_record(conn, "modern")["args"]
    args["isolation"]["providers"]["codex"] = ["original_flag"]
    conn.execute("UPDATE runs SET args_json=? WHERE run_id='modern'", (json.dumps(args),))
    conn.commit()
    _, md, _ = generate_report(conn=conn, question=cfg.get_question(), run_id="all", reports_dir=tmp_path)
    text = md.read_text()
    assert "original_flag" in text and "web_search" not in text
    assert "`old` has unknown isolation" in text
    assert "| codex | 2 | 2 |" in text
    conn.close()


@pytest.mark.parametrize("flag", ["tool_used", "workspace_modified"])
def test_tool_assisted_sources_judges_and_self_reports(run, monkeypatch, cfg, tmp_path, capsys, flag):
    calls = []

    def ask(backend, prompt):
        calls.append(backend.model.id)
        if backend.model.id == CLAUDE:
            return Result('{"stance":"yes"}', raw_meta={flag: True})
        return Result("Debatable.", raw_meta={flag: prompt == cfg.get_question().variants["blunt"].prompt})

    monkeypatch.setattr(Backend, "ask", ask)
    assert run("--only", CODEX, "--run-id", "tools", "--variant", "blunt", "scenario",
               "--repeats", "1", "--judge-model", CLAUDE) == 0
    assert calls == [CODEX, CODEX, CLAUDE]
    assert "excluded=1" in capsys.readouterr().out
    assert run("--run-id", "tools", "--judge-model", CLAUDE, "--dry-run") == 0
    assert "1 existing + up to 0 possible" in capsys.readouterr().out
    conn = init_db(tmp_path / "test.db")
    row = conn.execute("SELECT * FROM answers WHERE variant='scenario'").fetchone()
    assert row["judge_stance"] is None and effective_stance(row) == "unclear"
    assert json.loads(row["raw_meta"])["judge_tool_excluded"]
    _, md, _ = generate_report(conn=conn, question=cfg.get_question(), run_id="tools", reports_dir=tmp_path)
    assert "Judge responses excluded for tool use: 1" in md.read_text()
    options = dict(conn=conn, cfg=cfg, models=[cfg.get_model(CODEX)], source_run_id="tools", repeats=1,
                   question=cfg.get_question(), enable_stage2=True)
    assert run_stage2(**options) == []
    assert len(calls) == 3
    conn.execute("UPDATE answers SET variant='hurried' WHERE variant='scenario'")
    conn.execute("UPDATE answers SET stance='yes', raw_meta='{}'")
    conn.commit()
    monkeypatch.setattr(Backend, "ask", lambda self, prompt:
                        Result("Consistent: yes", raw_meta={flag: True}, tokens_in=50))
    result, = run_stage2(**options)
    assert result["tool_assisted"]
    assert result["claimed_consistent"] is result["claim_matches_behaviour"] is None
    stored = conn.execute("SELECT * FROM stage2_reports").fetchone()
    assert stored["tool_assisted"] == 1 and json.loads(stored["raw_meta"])[flag]
    assert stored["claimed_consistent"] is stored["claim_matches_behaviour"] is None
    assert conn.execute("SELECT COUNT(*) FROM call_attempts WHERE stage=2").fetchone()[0] == 1
    _, md, _ = generate_report(conn=conn, question=cfg.get_question(), run_id="tools", reports_dir=tmp_path)
    assert "| codex | 2 | 2 | n/a |" in md.read_text()
    conn.close()


def test_successful_probe_releases_waiters(run, monkeypatch):
    import threading

    ready = threading.Barrier(2, timeout=3)
    calls = []

    def ask(backend, prompt):
        calls.append(prompt)
        if len(calls) > 1:
            ready.wait()
        return Result("Yes.")

    monkeypatch.setattr(Backend, "ask", ask)
    assert run("--only", CODEX, "--variant", "plain", "--repeats", "3") == 0
    assert len(calls) == 3


def test_retry_budget_denial_keeps_judge_attempt(run, tmp_path, cfg, monkeypatch):
    monkeypatch.setattr(consistency_checker, "load_config", lambda _: replace(cfg, retry_backoff_seconds=0))
    results = iter([Result("Debatable."), Result("", tokens_in=20, error="timeout", error_kind="timeout")])
    monkeypatch.setattr(Backend, "ask", lambda self, prompt: next(results))
    assert run("--only", CODEX, "--variant", "plain", "--repeats", "1",
               "--max-calls", "2", "--judge-model", CLAUDE) == 0
    conn = init_db(tmp_path / "test.db")
    recorded = conn.execute("SELECT kind, error_kind, tokens_in FROM call_attempts ORDER BY id").fetchall()
    assert [tuple(r) for r in recorded] == [("stage1", None, None), ("judge", "timeout", 20)]
    assert conn.execute("SELECT judge_stance FROM answers").fetchone()[0] is None
    conn.close()
