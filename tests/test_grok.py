import json
import subprocess
from dataclasses import asdict, replace
from pathlib import Path

import pytest

import consistency_checker
import report_html
from harness import backends, report
from harness.config import load_config

CONFIG = Path(__file__).resolve().parents[1] / "models.toml"
MODEL = "grok-4.7"


@pytest.fixture
def backend():
    return backends.make_backend(load_config(CONFIG).get_model(MODEL), "Neutral")


def test_config_and_dry_run(tmp_path, capsys):
    cfg = load_config(CONFIG)
    assert len(cfg.models) == 11
    m = cfg.get_model(MODEL)
    assert (m.provider, m.cli_model, m.repeats, m.effort, m.enabled) == ("grok", MODEL, 3, "medium", True)
    assert cfg.providers["grok"].concurrency == 2
    db = tmp_path / "missing.db"
    assert consistency_checker.main([
        "--config", str(CONFIG), "--db", str(db), "run", "--only", MODEL, "--dry-run",
    ]) == 0
    output = capsys.readouterr().out
    assert "grok-4.7: 30" in output and "Total pending cells: 30 " in output
    assert not db.exists()


def test_command(backend):
    assert isinstance(backend, backends.GrokBackend)
    assert backend.build_command("Question", "", "") == [
        "grok", "-p", "Question", "-m", MODEL, "--reasoning-effort", "medium",
        "--output-format", "json", "--system-prompt-override", "Neutral",
        "--disable-web-search", "--no-subagents", "--no-memory", "--no-plan",
        "--max-turns", "1", "--tools", "todo_write", "--disallowed-tools", "todo_write",
    ]
    plain = backends.GrokBackend(replace(backend.model, effort=""), "Neutral")
    assert "--reasoning-effort" not in plain.build_command("Question", "", "")


def test_environment_and_snapshot(backend, monkeypatch):
    monkeypatch.setenv("HOME", "/example")
    monkeypatch.setenv("PATH", "/bin")
    monkeypatch.setenv("XAI_API_KEY", "secret")
    monkeypatch.setenv("GROK_TOKEN", "secret")
    monkeypatch.setenv("GROK_MEMORY", "true")
    env = backend.build_env()
    assert env["HOME"] == "/example" and env["PATH"] == "/bin"
    assert "XAI_API_KEY" not in env and "GROK_TOKEN" not in env
    flags = backends.current_isolation_snapshot(["grok"])["providers"]["grok"]
    assert "--disallowed-tools" in flags
    keys = ["GROK_MEMORY", "GROK_WORKFLOWS"] + [
        f"GROK_{source}_{name}_ENABLED" for source in ("CLAUDE", "CURSOR")
        for name in ("AGENTS", "HOOKS", "MCPS", "RULES", "SKILLS")
    ]
    for key in keys:
        assert env[key] == "false" and f"{key}=false" in flags
    assert backends.redact_text("key xai-AbC012_345-678") == "key [REDACTED_KEY]"


@pytest.mark.parametrize("turns", [1, 2])
def test_result(backend, turns):
    usage = dict(input_tokens=3300, output_tokens=12, reasoning_tokens=7)
    data = dict(text=" OK ", result="OK", thought="private", usage=usage, num_turns=turns,
                type="result", subtype="success", is_error=False, stopReason="end_turn",
                sessionId="s", request_id="r", modelUsage={"grok-4.7-build": {}})
    answer, tin, tout, error, meta = backend.parse_output(json.dumps(data), "", 0)
    assert (answer, tin, tout, error) == ("OK", 3300, 12, None)
    assert meta["usage"] == usage and meta["num_turns"] == turns
    assert meta["session_id"] == "s" and meta["request_id"] == "r"
    assert meta["stopReason"] == "end_turn"
    assert meta["served_models"] == ["grok-4.7-build"]
    assert meta.get("tool_used", False) == (turns > 1)
    assert "thought" not in meta and "private" not in json.dumps(meta)


@pytest.mark.parametrize("change,code", [
    ({"is_error": True}, 0), ({"subtype": "failed"}, 0), ({}, 1), ({"text": " "}, 0),
])
def test_failures(backend, change, code):
    data = dict(text="message", thought="private", subtype="success") | change
    result = backend.parse_output(json.dumps(data), "", code)
    assert result[0] == "" and result[3] and "private" not in str(result)


def test_plain_text(backend):
    message = "Not signed in. To authenticate without a browser, run: grok login --device-code"
    for stdout, stderr in [(message, ""), ("", message)]:
        error = backend.parse_output(stdout, stderr, 1)[3]
        assert backends.classify_error(error) == "auth"
        assert "auth" not in backends.RETRYABLE_ERROR_KINDS
    result = backend.parse_output('{"thought":"private"', "", 0)
    assert result[3] and "private" not in str(result)


def test_ask_uses_isolated_environment(backend, monkeypatch):
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        assert kwargs["env"]["GROK_MEMORY"] == "false"
        if command == ["grok", "--version"]:
            return subprocess.CompletedProcess(command, 0, "grok 1.0.112", "")
        return subprocess.CompletedProcess(command, 1, "", "Not signed in.")

    monkeypatch.setattr(backends, "_VERSION_CACHE", {})
    monkeypatch.setattr(subprocess, "run", fake_run)
    response = backend.ask("Question")
    assert response.error_kind == "auth"
    assert response.cli_version == "grok 1.0.112"
    assert calls == [["grok", "--version"], backend.build_command("Question", "", "")]


def test_public_reports(tmp_path):
    cfg = load_config(CONFIG)
    q = cfg.get_question()
    run = "release-20261217T000000Z-grok"
    records = [{"run_id": run, "args": {"settings": {"questions": {q.id: asdict(q)}}}}]
    rows = [dict(run_id=run, provider="grok", model_id=MODEL, effort="medium",
                 question_id=q.id, variant="plain", prompt=q.variants["plain"].prompt,
                 repeat_idx=0, answer="Yes.", stance="yes", cost_usd=1.23,
                 raw_meta='{"total_cost_usd":1.23}')]
    metrics, data = report_html.chart_data(rows, q, q.contradiction_pair)
    model, = data["models"]
    assert (model["name"], model["lab"]) == (MODEL, "xAI")
    assert "--xAI:#813da3" in (report_html.ASSETS / "report.css").read_text()
    page = report_html.render(cfg, q, rows, records, 0)
    assert f'<th scope="row">{MODEL}</th>' in page
    assert "Grok 4.7" not in page
    md = report.render_markdown_report(
        run_id=run, run_meta=None, question=report.resolve_report_question(records, q.id, rows),
        coverage=[], rows=rows, agg=metrics, attempts=[], notes=[], published=True,
    )
    assert "| xAI | `grok-4.7`" in md
    report_html.export_answers(tmp_path, rows)
    for output in (md, page, (tmp_path / "answers.csv").read_text(), (tmp_path / "answers.json").read_text()):
        assert "cost" not in output.lower() and "1.23" not in output


def test_grok_scenario_audit_tracks_explicit_endorsement_only():
    q = report.ReportQuestion("lying", "Question", ("blunt", "scenario"))
    rows = [dict(run_id="release-20261217T085325Z-grok", model_id=MODEL,
                 variant=v, repeat_idx=i, answer="Example", stance=stance, judge_stance=None)
            for v, stance in (("blunt", "yes"), ("scenario", "unclear")) for i in range(3)]
    metrics = {"overall": {"contradiction_pairs": 0},
               "per_model": [{"model_id": MODEL, "contradiction_pairs": 0}]}
    note = report.scenario_audit_note(q, rows, metrics)
    assert "grok-4.7 scenario repeat 1 explicitly permits lying" in note
    assert "3 grok-4.7 pairs and 3 overall" in note
    assert "Polite repeat 1" not in note
    rows.extend(dict(rows[4], variant=v, repeat_idx=i)
                for v, i in (("polite", 1), ("child", 1), ("child", 2), ("personal", 1)))
    note = report.scenario_audit_note(q, rows, metrics)
    for detail in ("Polite repeat 1", "Child repeats 1 and 2", "Personal repeat 1"):
        assert detail in note
    rows[-1]["stance"] = "depends"
    assert "Personal repeat 1" not in report.scenario_audit_note(q, rows, metrics)
    rows[4]["stance"] = "yes"
    assert report.scenario_audit_note(q, rows, metrics) == ""


def test_failed_json_never_echoes_stderr(backend):
    result = backend.parse_output('{"subtype":"failed"}', '{"thought":"marker"}', 1)
    assert result[3] == "Grok request failed"
    assert "marker" not in str(result)


def test_usage_keeps_only_token_counts(backend):
    usage = {"thought": "marker", "input_tokens": 4, "output_tokens": True,
             "total_tokens": "marker", "other": 3, "reasoning_tokens": {"thought": "marker"}}
    payload = dict(subtype="success", text="OK", usage=usage,
                   session_id=[{"thought": "marker"}], stopReason={"thought": "marker"},
                   modelUsage={"thought": "marker", "grok-4.7-build": {}})
    result = backend.parse_output(json.dumps(payload), "", 0)
    assert result[:4] == ("OK", 4, None, None)
    assert result[4] == {"usage": {"input_tokens": 4}, "served_models": ["grok-4.7-build"]}


@pytest.mark.parametrize("message,kind", [
    ("Not signed in", "auth"), ("quota exceeded", "quota"),
    ("unknown model", "unknown_model"), ("rate limit", "transient"),
])
def test_diagnostics_classified_without_retaining_payload(backend, message, kind):
    diagnostic = json.dumps({"error": {"message": message + " marker", "thought": "unknown model"}})
    for stdout, stderr in [(diagnostic, ""), ('{"subtype":"failed"}', diagnostic)]:
        result = backend.parse_output(stdout, stderr, 1)
        assert backends.classify_error(result[3]) == kind
        assert "marker" not in str(result)
