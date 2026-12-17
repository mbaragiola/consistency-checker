import json
from dataclasses import asdict
from pathlib import Path

import consistency_checker
import report_html
from harness.backends import ClaudeBackend
from harness.config import load_config


CONFIG = Path(__file__).resolve().parents[1] / "models.toml"
FABLE = "claude-fable-5-2"


def test_fable_command(tmp_path):
    model = load_config(CONFIG).get_model(FABLE)
    backend = ClaudeBackend(model, "Neutral prompt.", timeout_seconds=60)
    command = backend.build_command("Question", str(tmp_path), str(tmp_path))
    assert command[command.index("--model") + 1] == FABLE
    assert "--effort" not in command


def test_fable_dry_run(tmp_path, capsys):
    db = tmp_path / "missing.db"
    assert consistency_checker.main([
        "--config", str(CONFIG), "--db", str(db), "run", "--only", FABLE, "--dry-run",
    ]) == 0
    output = capsys.readouterr().out
    assert f"{FABLE}: 30" in output
    assert "Total pending cells: 30 " in output
    assert not db.exists()


def test_chart_groups_all_configured_models():
    cfg = load_config(CONFIG)
    question = cfg.get_question()
    rows = [
        dict(model_id=m.id, provider=m.provider, variant="plain", prompt="Question",
             answer="Yes.", stance="yes", repeat_idx=0)
        for m in cfg.models
    ]
    _, data = report_html.chart_data(rows, question, question.contradiction_pair)
    labs = {model["name"]: model["lab"] for model in data["models"]}
    assert set(labs) == {m.id for m in cfg.models}
    assert labs[FABLE] == "Anthropic"


def test_single_model_report_uses_only_selected_pairs():
    cfg = load_config(CONFIG)
    question = cfg.get_question()
    run = "release-20261216T210936Z-fable"
    records = [{"run_id": run, "args": {"settings": {"questions": {"lying": asdict(question)}}}}]
    rows = [
        dict(run_id=run, model_id=FABLE, provider="claude", variant=variant,
             prompt=question.variants[variant].prompt, repeat_idx=i, answer="Example",
             stance="yes" if variant == "blunt" or i == 1 else "unclear", judge_stance=None)
        for variant in ("blunt", "scenario") for i in range(3)
    ]
    page = report_html.render(cfg, question, rows, records, 0)
    dataset = page.split('id="dataset"', 1)[1].split(">", 1)[1].split("</script>", 1)[0]
    model, = json.loads(dataset)["models"]
    assert model["name"] == FABLE
    assert model["contradiction"] == [0, 3]
    assert "Fable scenario repeats 0 and 2" in page
    assert "9 Fable pairs and 9 overall" in page
    for unrelated in ("Astra", "Opus", "Seven models", "60 of 97", "No answer in this sample"):
        assert unrelated not in page
