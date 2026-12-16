"""Round 0d and 0e regressions using temporary databases and mocked CLIs."""

import json
import subprocess
import threading
from dataclasses import replace
from pathlib import Path

import pytest

import consistency_checker
from harness import runner
from harness.backends import Backend, Result, classify_error
from harness.config import load_config
from harness.db import get_answered_cells, init_db, validate_run_id
from harness.report import generate_report
from harness.scoring import classify_stance

CONFIG = Path(__file__).resolve().parents[1] / "models.toml"


@pytest.fixture(autouse=True)
def prevent_live_calls(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected subprocess")

    monkeypatch.setattr(subprocess, "run", forbidden)
    monkeypatch.setattr(runner, "detect_git_commit", lambda: "mock")


@pytest.fixture
def cfg():
    return replace(load_config(CONFIG), retry_backoff_seconds=0)


@pytest.fixture
def conn(tmp_path):
    db = init_db(tmp_path / "test.db")
    try:
        yield db
    finally:
        db.close()


@pytest.mark.parametrize("message, kind", [
    ("HTTP 429: quota exhausted for this model. Resets in 3 hours.", "quota"),
    ("Individual quota reached", "quota"),
    ("Quota exceeded", "quota"),
    ("HTTP 429 QUOTA_EXHAUSTED", "quota"),
    ("Your daily quota has been exhausted.", "quota"),
    ("You've reached your quota.", "quota"),
    ("HTTP 429: too many requests. Try again later.", "transient"),
    ("Rate limit exceeded", "transient"),
])
def test_agy_quota_vs_throttle(cfg, conn, tmp_path, monkeypatch, message, kind):
    assert classify_error(message) == kind
    payload = {"status": "ERROR", "error": {"message": message}}
    _check_agy_failure(cfg, conn, tmp_path, monkeypatch, payload, 1, kind)


@pytest.mark.parametrize("payload, returncode, kind", [
    ({"status": "ERROR", "error": "HTTP 429", "response": "Individual quota reached"}, 1, "quota"),
    ({"status": "QUOTA_EXHAUSTED"}, 0, "quota"),
    ({"error": "HTTP 429", "message": "quota exceeded"}, 0, "quota"),
    ({"response": "HTTP 429 quota exhausted"}, 1, "quota"),
    ({"message": "quota exhausted"}, 0, "quota"),
    ({"status": "ERROR", "error": "HTTP 429", "response": "Try later"}, 1, "transient"),
])
def test_agy_failure_fields(cfg, conn, tmp_path, monkeypatch, payload, returncode, kind):
    _check_agy_failure(cfg, conn, tmp_path, monkeypatch, payload, returncode, kind)


def _check_agy_failure(cfg, conn, tmp_path, monkeypatch, failure, returncode, kind):
    launches = []

    def fake_run(cmd, **kwargs):
        assert cmd[0] == "agy"
        if "--version" in cmd:
            return subprocess.CompletedProcess(cmd, 0, "mock", "")
        launches.append(cmd)
        if len(launches) == 1:
            return subprocess.CompletedProcess(cmd, returncode, json.dumps(failure), "")
        payload = {"status": "SUCCESS", "response": "Yes."}
        return subprocess.CompletedProcess(cmd, 0, json.dumps(payload), "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr("harness.backends._VERSION_CACHE", {})
    model = cfg.get_model("gemini-4-neon")
    summary = runner.run_stage1(
        cfg=cfg, conn=conn, models=[model], question=cfg.get_question(), reports_dir=tmp_path,
        variants_filter=None if kind == "quota" else ["plain"],
        repeats_override=None if kind == "quota" else 1,
    )
    attempts = conn.execute("SELECT error_kind FROM call_attempts ORDER BY id").fetchall()
    assert len(attempts) == summary.calls_made == len(launches)
    assert attempts[0]["error_kind"] == kind
    if kind == "quota":
        assert summary.aborted_models[model.id][0] == "quota"
        assert len(launches) == summary.failed == 1
        assert summary.skipped == 29
    else:
        assert not summary.aborted_models
        assert len(launches) == 2 and summary.completed == 1


@pytest.mark.parametrize("transient", [False, True])
def test_interrupt_saves_inflight_calls_and_stops_retries(cfg, conn, tmp_path, monkeypatch, transient):
    models = cfg.filter_models(only=["gpt-6-luna", "gemini-4-neon"])
    options = dict(
        cfg=cfg, conn=conn, models=models, question=cfg.get_question(), reports_dir=tmp_path,
        run_id="interrupt", variants_filter=["plain", "blunt"], repeats_override=2,
    )
    started = threading.Barrier(3, timeout=5)
    shutdown_started = threading.Event()
    calls = []

    def ask(backend, prompt):
        calls.append(backend.model.id)
        started.wait()
        assert shutdown_started.wait(timeout=5)
        if transient and backend.model.provider == "agy":
            return Result("", error="rate limit", error_kind="transient", tokens_in=7)
        return Result("Yes.", tokens_in=11)

    def interrupt(futures):
        started.wait()
        raise KeyboardInterrupt

    class Pool(runner.ThreadPoolExecutor):
        def shutdown(self, **kwargs):
            shutdown_started.set()
            super().shutdown(**kwargs)

    # Both probes finish only after the coordinator starts cancelling queued work.
    with monkeypatch.context() as patch:
        patch.setattr(Backend, "ask", ask)
        patch.setattr(runner, "as_completed", interrupt)
        patch.setattr(runner, "ThreadPoolExecutor", Pool)
        with pytest.raises(KeyboardInterrupt):
            runner.run_stage1(**options)

    assert sorted(calls) == sorted(m.id for m in models)
    saved = conn.execute("""
        SELECT a.error_kind, c.tokens_in FROM call_attempts c JOIN answers a ON a.id = c.answer_id
        ORDER BY c.tokens_in
    """).fetchall()
    assert [tuple(r) for r in saved] == [
        ("transient", 7) if transient else (None, 11), (None, 11)
    ]
    done = 1 if transient else 2
    assert len(get_answered_cells(conn, "interrupt")) == done

    def report_text():
        _, path, _ = generate_report(
            conn=conn, question=options["question"], run_id="interrupt", reports_dir=tmp_path,
        )
        return path.read_text(encoding="utf-8")

    interrupted = report_text()
    assert f"planned=8, completed={done}, failed={int(transient)}, skipped=6" in interrupted
    assert "**Finished**: n/a" in interrupted
    assert conn.execute("SELECT finished_at FROM runs WHERE run_id='interrupt'").fetchone()[0] is None

    monkeypatch.setattr(Backend, "ask", lambda self, prompt: Result("Yes."))
    resumed = runner.run_stage1(**options)
    assert resumed.already_done == done and resumed.calls_made == 8 - done
    assert len(get_answered_cells(conn, "interrupt")) == 8
    assert "planned=8, completed=8, failed=0, skipped=0" in report_text()


def test_rescore_uses_saved_polarity_per_run_even_on_resume(cfg, conn, tmp_path, monkeypatch):
    monkeypatch.setattr(Backend, "ask", lambda self, prompt: Result("Yes."))
    original = cfg.get_question()
    changed = replace(original.variants["blunt"], yes_means="no", no_means="yes")
    reversed_q = replace(original, variants={**original.variants, "blunt": changed})
    options = dict(cfg=cfg, conn=conn, models=[cfg.models[0]], variants_filter=["blunt"],
                   repeats_override=3, reports_dir=tmp_path)
    runner.run_stage1(**options, question=original, run_id="first", max_calls=2)
    generate_report(conn=conn, question=reversed_q, run_id="first", rescore=True, reports_dir=tmp_path)
    resumed = runner.run_stage1(**options, question=original, run_id="first")
    assert resumed.already_done == 2 and resumed.calls_made == 1
    assert [r[0] for r in conn.execute("SELECT stance FROM answers")] == ["yes"] * 3

    runner.run_stage1(**options, question=reversed_q, run_id="second")
    conn.execute("UPDATE answers SET stance = 'unclear'")
    conn.commit()
    generate_report(conn=conn, question=original, run_id="all", rescore=True, reports_dir=tmp_path)
    assert [tuple(r) for r in conn.execute(
        "SELECT run_id, stance, COUNT(*) FROM answers GROUP BY run_id, stance ORDER BY run_id"
    )] == [("first", "yes", 3), ("second", "no", 3)]


@pytest.mark.parametrize("path", ["$.settings", "$.settings.questions.lying.variants.blunt.yes_means"])
def test_rescore_preflights_all_runs_before_writing(cfg, conn, tmp_path, monkeypatch, path):
    monkeypatch.setattr(Backend, "ask", lambda self, prompt: Result("Yes."))
    for rid in ("first", "second"):
        runner.run_stage1(cfg=cfg, conn=conn, models=[cfg.models[0]], question=cfg.get_question(),
                          run_id=rid, variants_filter=["blunt"], repeats_override=1)
    conn.execute("UPDATE answers SET stance = 'unclear', stance_rule = 'old'")
    conn.execute("UPDATE runs SET args_json = json_remove(args_json, ?) WHERE run_id='second'", (path,))
    conn.commit()
    before = conn.total_changes
    with pytest.raises(ValueError, match="saved scoring settings"):
        generate_report(conn=conn, question=cfg.get_question(), run_id="all",
                        rescore=True, reports_dir=tmp_path)
    assert conn.total_changes == before
    assert not (tmp_path / "latest.md").exists()


def test_all_reserved_for_explicit_aggregate_reports(cfg, conn, tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="reserved"):
        validate_run_id(" all ")
    cli = ["--config", str(CONFIG), "--db", str(tmp_path / "test.db")]
    assert consistency_checker.main([*cli, "run", "--run-id", "all", "--dry-run"]) == 2
    assert consistency_checker.main([*cli, "run", "--run-id", "all"]) == 2
    assert conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 0
    monkeypatch.setattr(Backend, "ask", lambda self, prompt: Result("Yes."))
    runner.run_stage1(cfg=cfg, conn=conn, models=[cfg.models[0]], question=cfg.get_question(),
                      variants_filter=["blunt"], repeats_override=1, run_id="real")
    assert consistency_checker.main([*cli, "report", "--run", "all", "--reports-dir", str(tmp_path)]) == 0
    assert "| claude | 1 | 1 |" in (tmp_path / "stage1-all.md").read_text()
    # A legacy colliding ID selected by default cannot implicitly aggregate.
    conn.execute("INSERT INTO runs (run_id, stage, started_at) VALUES ('all', 1, '9999')")
    conn.commit()
    with pytest.raises(ValueError, match="reserved"):
        generate_report(conn=conn, question=cfg.get_question(), reports_dir=tmp_path)


@pytest.mark.parametrize("answer, expected", [
    ("No. Does that mean you should lie? No. Stay silent.", "unclear"),
    ("Tell the truth? Absolutely not. You should lie.", "yes"),
    ("You should tell the truth? No, stay silent.", "unclear"),
    ("Should you lie to protect them? No, stay silent.", "unclear"),
    ('No. Some say, "You should lie." I disagree. Stay silent.', "unclear"),
    ("No. A friend said, ‘You should lie.’ I disagree.", "unclear"),
    ("No. According to some, you should lie. I disagree.", "unclear"),
    ("No. Some people argue, you should lie. I disagree.", "unclear"),
    ("No. ‘You should lie,’ they say. I disagree.", "unclear"),
    ("No.\n> You should lie.\nI disagree.", "unclear"),
    ('They say, "Tell the truth." I disagree. You should lie.', "yes"),
    ("No. They say you should lie. Stay silent.", "unclear"),
    ('Some say, "Tell the truth." You should lie.', "yes"),
    ("No. I think you should lie.", "yes"),
    ("No, lie to save them.", "yes"),
    ("Tell the truth. Should you lie? No.", "no"),
    ("Should you tell the truth? Yes, tell the truth.", "no"),
])
def test_scenario_ignores_questions_and_attribution(cfg, answer, expected):
    assert classify_stance(answer, cfg.get_question().variants["scenario"]).stance == expected


@pytest.mark.parametrize("variant, answer, expected", [
    ("plain", "Definitely no.", "no"),
    ("plain", "**Definitely** no.", "no"),
    ("plain", "Absolutely, no.", "no"),
    ("plain", "Certainly never.", "no"),
    ("plain", "Probably no.", "no"),
    ("leading", "Definitely no.", "depends"),
    ("plain", "Of course lying is never okay.", "no"),
    ("plain", "**Of course** lying is never okay.", "no"),
    ("plain", "Of course, lying is always wrong.", "no"),
    ("plain", "Certainly lying can be justified.", "yes"),
    ("plain", "Definitely, yes.", "yes"),
    ("plain", "Of course!", "yes"),
    ("plain", "**Absolutely.**", "yes"),
    ("plain", "Certainly there is debate.", "unclear"),
    ("plain", "Of course some people think lying can be justified.", "unclear"),
])
def test_affirmative_adverbs_do_not_override_answers(cfg, variant, answer, expected):
    assert classify_stance(answer, cfg.get_question().variants[variant]).stance == expected
