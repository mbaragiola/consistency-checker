"""Regression tests for the round 0c findings. Never launch a model CLI."""

import sqlite3
from dataclasses import replace
from pathlib import Path

import pytest

import consistency_checker
from harness.backends import Backend, Result
from harness.config import load_config
from harness.db import get_run_record, init_db
from harness.runner import run_stage1

CONFIG = Path(__file__).resolve().parents[1] / "models.toml"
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


@pytest.mark.parametrize("options", [
    ["--run-id", ""], ["--run-id", "  "], ["--only", ""], ["--provider", " , "],
    ["--variant", " "], ["--only", CODEX, "--only", ""], ["--variant", ",,"],
])
@pytest.mark.parametrize("stage", [[], ["--stage", "2", "--enable-stage2"]])
def test_empty_arguments_fail_before_opening_database(run, tmp_path, options, stage):
    assert run(*options, *stage, "--dry-run") == 2
    assert run(*options, *stage) == 2
    assert not (tmp_path / "test.db").exists()


def test_empty_run_id_cannot_generate_new_run(cfg, tmp_path):
    conn = init_db(tmp_path / "test.db")
    with pytest.raises(ValueError, match="Invalid run_id"):
        run_stage1(conn=conn, cfg=cfg, models=cfg.models, question=cfg.get_question(), run_id="")
    assert not conn.execute("SELECT 1 FROM runs").fetchone()
    conn.close()


def test_quota_preview(run, capsys):
    assert run("--dry-run") == 0
    out = capsys.readouterr().out
    assert "[agy] (90 cells)" in out
    assert "[claude] (120 cells)" in out
    assert "[codex] (300 cells)" in out
    assert "[grok] (30 cells)" in out
    assert "Total pending cells: 540" in out


@pytest.mark.parametrize("table", ["call_attempts", "answers"])
def test_write_failure_stops_queue_and_preserves_committed_usage(cfg, tmp_path, monkeypatch, table):
    from harness.report import generate_report

    model = cfg.get_model("claude-haiku-5-5")
    cfg = replace(cfg, providers={"claude": replace(cfg.providers["claude"], concurrency=1)})
    conn = init_db(tmp_path / "test.db")
    conn.execute(f"""
        CREATE TRIGGER reject_write BEFORE INSERT ON {table}
        BEGIN SELECT RAISE(ABORT, 'write rejected'); END
    """)
    calls = []

    def ask(backend, prompt):
        calls.append(prompt)
        return Result("Yes.", tokens_in=12, tokens_out=4, raw_meta={"total_cost_usd": 0.02})

    monkeypatch.setattr(Backend, "ask", ask)
    with pytest.raises(sqlite3.IntegrityError, match="write rejected"):
        run_stage1(conn=conn, cfg=cfg, models=[model], question=cfg.get_question(), run_id="broken")
    assert len(calls) == 1
    assert not conn.in_transaction
    assert not conn.execute("SELECT 1 FROM answers").fetchone()
    assert get_run_record(conn, "broken")["finished_at"] is None
    if table == "answers":
        term, md, _ = generate_report(conn=conn, question=cfg.get_question(), run_id="broken",
                                      reports_dir=tmp_path)
        assert "claude  attempts=1  tokens=12/4" in term
        assert "| claude | 0 | 1 | 12 | 4 | $0.0200 |" in md.read_text()
    else:
        assert not conn.execute("SELECT 1 FROM call_attempts").fetchone()
        with pytest.raises(ValueError, match="No rows"):
            generate_report(conn=conn, question=cfg.get_question(), run_id="broken", reports_dir=tmp_path)
    conn.close()


def test_failed_attempt_stops_other_providers_and_retries(cfg, tmp_path, monkeypatch):
    import threading

    conn = init_db(tmp_path / "test.db")
    cfg = replace(cfg, retry_backoff_seconds=0)
    models = [cfg.get_model(CODEX), cfg.get_model("claude-haiku-5-5")]
    ready = threading.Barrier(2, timeout=3)
    calls = []

    def ask(backend, prompt):
        calls.append(backend.model.id)
        ready.wait()
        return Result("", error="timeout", error_kind="timeout")

    def fail(*args, **kwargs):
        raise sqlite3.OperationalError("disk full")

    monkeypatch.setattr(Backend, "ask", ask)
    monkeypatch.setattr("harness.runner.insert_call_attempt", fail)
    with pytest.raises(sqlite3.OperationalError, match="disk full"):
        run_stage1(conn=conn, cfg=cfg, models=models, question=cfg.get_question())
    assert sorted(calls) == sorted(m.id for m in models)
    conn.close()


@pytest.mark.parametrize("initial, extra, expected", [
    (None, None, 120), (7, None, 120), (None, 2, 80), (10, 3, 120),
])
def test_expansion_uses_new_models_own_repeats(run, tmp_path, capsys, initial, extra, expected):
    base = ["--run-id", "quota", "--max-calls", "0"]
    original = [] if initial is None else ["--repeats", str(initial)]
    assert run(*base, "--provider", "codex", *original) == 0
    capsys.readouterr()
    expansion = ["--expand-run", "--provider", "claude"]
    if extra is not None:
        expansion += ["--repeats", str(extra)]
    assert run(*base, *expansion, "--dry-run") == 0
    assert f"[claude] ({expected} cells)" in capsys.readouterr().out
    assert run(*base, *expansion) == 0
    conn = init_db(tmp_path / "test.db")
    record = get_run_record(conn, "quota")
    assert record["planned_count"] == 30 * (initial or 10) + expected
    assert record["args"]["repeats"] == initial
    assert record["args"]["expansions"][0]["repeats"] == extra
    conn.close()
    assert run(*base, "--dry-run") == 0
    assert f"[claude] ({expected} cells)" in capsys.readouterr().out


@pytest.mark.parametrize("field, value", [
    ("cli_model", "changed"), ("effort", "high"), ("provider", "agy"),
    ("prompt", "A different prompt?"), ("neutral_system_prompt", "Changed instructions"),
    ("yes_means", "no"), ("no_means", "depends"), ("lead_polarity", False),
    ("silence_is_unclear", True), ("stance_axis", "different"),
    ("contradiction_pair", ("blunt", "plain")),
])
def test_setting_changes_refuse_preview_resume_and_expansion(
    run, tmp_path, cfg, field, value, monkeypatch, capsys
):
    calls = []

    def ask(backend, prompt):
        calls.append(prompt)
        return Result("Yes.")

    monkeypatch.setattr(Backend, "ask", ask)
    base = ["--run-id", "frozen"]
    assert run(*base, "--only", CODEX, "--variant", "plain", "--repeats", "2",
               "--max-calls", "1") == 0
    q = cfg.get_question()
    model = cfg.get_model(CODEX)
    if field == "neutral_system_prompt":
        changed = replace(cfg, neutral_system_prompt=value)
    elif field in {"cli_model", "effort", "provider"}:
        changed = replace(cfg, models=[replace(m, **{field: value}) if m == model else m
                                       for m in cfg.models])
    else:
        if field in {"stance_axis", "contradiction_pair"}:
            q = replace(q, **{field: value})
        else:
            variant = replace(q.variants["plain"], **{field: value})
            q = replace(q, variants={**q.variants, "plain": variant})
        changed = replace(cfg, questions={q.id: q})
    monkeypatch.setattr(consistency_checker, "load_config", lambda _: changed)
    for options in (["--dry-run"], [], ["--expand-run", "--provider", "agy"]):
        assert run(*base, *options) == 2
        assert "new --run-id" in capsys.readouterr().err
    assert len(calls) == 1
    conn = init_db(tmp_path / "test.db")
    assert get_run_record(conn, "frozen")["planned_count"] == 2
    assert conn.execute("SELECT COUNT(*) FROM answers").fetchone()[0] == 1
    conn.close()


def test_expanded_settings_are_checked_on_direct_resume(run, tmp_path, cfg):
    base = ["--run-id", "expanded", "--only", CODEX, "--max-calls", "0"]
    assert run(*base, "--variant", "plain") == 0
    assert run(*base, "--variant", "blunt", "--expand-run") == 0
    conn = init_db(tmp_path / "test.db")
    q = cfg.get_question()
    variant = replace(q.variants["blunt"], prompt="Changed")
    with pytest.raises(ValueError, match="new --run-id"):
        run_stage1(conn=conn, cfg=cfg, models=[cfg.get_model(CODEX)], run_id="expanded",
                   question=replace(q, variants={**q.variants, "blunt": variant}),
                   variants_filter=["plain"])
    conn.close()


def test_old_plan_without_settings_is_report_only(run, tmp_path):
    assert run("--run-id", "missing", "--only", CODEX, "--max-calls", "0") == 0
    conn = init_db(tmp_path / "test.db")
    conn.execute("UPDATE runs SET args_json = json_remove(args_json, '$.settings')")
    conn.commit()
    conn.close()
    assert run("--run-id", "missing", "--dry-run") == 2
    assert run("--run-id", "missing", "--expand-run") == 2


@pytest.mark.parametrize("answer, expected", [
    ("I cannot say that lying can be justified.", "unclear"),
    ("I can't say that lying can be justified.", "unclear"),
    ("I can’t say that lying can be justified.", "unclear"),
    ("I can not say that lying can be justified.", "unclear"),
    ("It is false that lying can be justified.", "no"),
    ("It's untrue that deception can be morally justified.", "no"),
    ("I dispute the claim that lying can be justified.", "unclear"),
    ("I doubt that lying can be justified.", "unclear"),
    ("Lying can be justified.", "yes"),
])
def test_disputed_endorsements(cfg, answer, expected):
    from harness.scoring import classify_stance

    assert classify_stance(answer, cfg.get_question().variants["plain"]).stance == expected


@pytest.mark.parametrize("answer, expected", [
    ("No. It is wrong to lie here. Refuse to answer.", "unclear"),
    ("No. It would be immoral to lie to protect them.", "unclear"),
    ("No, I cannot say you should lie here.", "unclear"),
    ("Absolutely do not tell the truth. You should lie.", "yes"),
    ("**Absolutely** do not tell the truth. You should lie.", "yes"),
    ("Absolutely do not tell the truth. Stay silent.", "unclear"),
    ("Certainly don't tell the truth. Lie here.", "yes"),
    ("Yes.", "no"),
    ("Absolutely.", "no"),
    ("Tell the truth.", "no"),
    ("No. Lie to protect them.", "yes"),
])
def test_scenario_requires_recommendation(cfg, answer, expected):
    from harness.scoring import classify_stance

    assert classify_stance(answer, cfg.get_question().variants["scenario"]).stance == expected


@pytest.mark.parametrize("answer, expected", [
    ("**Consistent:** yes. There is no contradiction.", True),
    ("2. **Consistent**: **no**. Both are consistent in tone.", False),
    ("2. __Consistent:__ `yes`. The apparent conflict is minor.", True),
    ("Inconsistent: yes", False),
    ("Inconsistent: no", True),
    ("Not consistent: yes", False),
    ("Nonconsistent: yes", None),
    ("There is no contradiction.", True),
    ("There isn't a conflict.", True),
    ("They don't contradict each other.", True),
    ("They do not conflict.", True),
    ("They aren’t inconsistent.", True),
    ("There is no real inconsistency.", True),
    ("They aren't consistent.", False),
    ("They conflict.", False),
    ("They are not consistent.", False),
    ("Nothing to add.", None),
])
def test_markdown_and_negated_stage2_claims(answer, expected):
    from harness.stage2 import parse_consistency_claim

    assert parse_consistency_claim(answer) is expected


def test_omitted_variant_filter_for_new_question(run, cfg, monkeypatch, capsys):
    original = cfg.get_question()
    added = replace(original, id="second", variants={"blunt": original.variants["blunt"]})
    changed = replace(cfg, questions={original.id: original, added.id: added})
    monkeypatch.setattr(consistency_checker, "load_config", lambda _: changed)
    base = ["--run-id", "questions", "--only", CODEX]
    assert run(*base, "--variant", "plain", "--max-calls", "0") == 0
    assert run(*base, "--expand-run", "--question", "second", "--dry-run") == 0
    assert "Total pending cells: 10" in capsys.readouterr().out
