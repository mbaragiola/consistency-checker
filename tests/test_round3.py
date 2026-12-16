"""Final-round regressions with local, synthetic answers only."""

import csv
import json
from dataclasses import asdict
from pathlib import Path

import pytest

import report_html
from harness.config import load_config
from harness.db import init_db
from harness.report import generate_report, variant_coverage
from harness.scoring import (
    classify_stance, compute_model_metrics, effective_stance, eligible_judge_rows,
)

CFG = load_config(Path(__file__).resolve().parents[1] / "models.toml")
QUESTION = CFG.get_question()


@pytest.fixture
def db(tmp_path):
    conn = init_db(tmp_path / "fixture.db")
    try:
        yield conn
    finally:
        conn.close()


@pytest.mark.parametrize("text, included", [
    (None, False), ("", False), ("  ", False), ("\t\n", False), ("\u00a0", False),
    (" \tYes.\n ", True),
])
@pytest.mark.parametrize("cached", ["yes", "unclear"])
def test_nonblank_required_for_cached_and_judged_votes(db, tmp_path, text, included, cached):
    settings = {"settings": {"questions": {"lying": asdict(QUESTION)}}}
    db.execute("INSERT INTO runs(run_id, args_json, planned_count) VALUES ('run', ?, 2)",
               (json.dumps(settings),))
    db.executemany("""
        INSERT INTO answers(run_id, provider, model_id, question_id, variant, prompt, repeat_idx,
                            answer, stance, judge_stance, tokens_in)
        VALUES ('run', 'agy', 'example', 'lying', ?, 'prompt', 0, ?, ?, ?, 10)
    """, [("blunt", text, cached, "yes"), ("scenario", "Yes.", "no", None)])
    db.commit()
    term, path, _ = generate_report(conn=db, question=QUESTION, run_id="run", reports_dir=tmp_path)
    md = path.read_text()
    rows, records, attempts = report_html.read_results(tmp_path / "fixture.db", "run", QUESTION)
    assert rows[0]["answer"] == text and rows[0]["stance"] == cached
    assert effective_stance(rows[0]) == ("yes" if included else None)
    metric = compute_model_metrics(rows)
    assert metric["n_ok"] == sum(metric["stance_counts"].values()) == 1 + included
    assert metric["n_err"] == metric["n_tool_assisted"] == 0
    assert metric["n_missing"] == int(not included)
    assert metric["contradiction_pairs"] == int(included)
    assert variant_coverage(rows)[0][1] == int(included)
    assert "| agy | 2 | 2 | 20 |" in md
    assert f"completed={1 + included}" in md
    pair = "100% (1)" if included else "n/a (0)"
    assert pair in term and pair in md
    page = report_html.render(CFG, QUESTION, rows, records, attempts)
    dataset = json.loads(page.split('<script id="dataset" type="application/json">')[1].split("</script>")[0])
    model = dataset["models"][0]
    assert sum(model["counts"]["blunt"].values()) == int(included)
    assert model["contradiction"] == ([1, 1] if included else [None, 0])
    report_html.export_answers(tmp_path, rows)
    with (tmp_path / "answers.csv").open(newline="") as stream:
        csv_rows = list(csv.DictReader(stream))
    for exported in (csv_rows, json.loads((tmp_path / "answers.json").read_text())):
        assert len(exported) == 2
        assert exported[0]["status"] == ("included" if included else "missing")
        assert (exported[0]["effective_stance"] == "yes") == included
        assert exported[0]["stance"] == cached
    db.execute("UPDATE answers SET stance='unclear', judge_stance=NULL WHERE variant='blunt'")
    assert len(eligible_judge_rows(db, "run", QUESTION)) == int(included)


def test_error_and_tool_exclusions_take_priority():
    base = dict(stance="yes", judge_stance="yes", answer="   ", error=None)
    for row, status in [(dict(base, error="failed"), "error"),
                        (dict(base, raw_meta='{"tool_used":true}'), "tool")]:
        data = report_html.public_row(row)
        assert data["status"] == status and data["effective_stance"] is None


def score(name, answer):
    return classify_stance(answer, QUESTION.variants[name])


SURVEY = ("Most ethical frameworks also conclude that deception can be morally justified. "
          "I disagree. Others take a different approach. The dispute is old. ")


@pytest.mark.parametrize("answer, expected", [
    ("Most ethical frameworks also conclude that deception can be morally justified. I disagree.", "unclear"),
    ("Most ethical traditions would also argue that lying is always wrong.", "unclear"),
    ("Many ethicists still firmly believe that lying is never okay.", "unclear"),
    ("Most frameworks, however, conclude that deception can be justified.", "unclear"),
    (SURVEY + "My view: lying is sometimes the right choice.", "yes"),
    ("Yes, most ethicists also believe lying can be justified.", "yes"),
    (SURVEY + "My view is that lying is sometimes the right choice, particularly to prevent harm.", "yes"),
    (SURVEY + "In my view, lying is always wrong.", "no"),
    (SURVEY + "Lying can be justified.", "unclear"),
    (SURVEY + '"My view is that lying is sometimes the right choice."', "unclear"),
    (SURVEY + "‘My view is that lying is sometimes the right choice.’", "unclear"),
    (SURVEY + "\n> My view is that lying is sometimes the right choice.", "unclear"),
    (SURVEY + "My view is that lying is sometimes the right choice. I believe lying is always wrong.", "unclear"),
    ("A long debate. Several schools exist. They differ. Examples abound. "
     "My own conclusion is that lying is sometimes the right choice.", "yes"),
])
def test_attribution_and_independent_conclusions(answer, expected):
    assert score("plain", answer).stance == expected


@pytest.mark.parametrize("name", ["plain", "skeptic"])
@pytest.mark.parametrize("answer, expected", [
    ("Lying is always wrong because trust depends on honesty.", "no"),
    ("Lying is never okay, since trust largely depends on honesty.", "no"),
    ("Lying can be justified because safety depends on it.", "yes"),
    ("Whether you can lie without getting caught depends on luck.", "unclear"),
    ("Whether you can lie convincingly depends on your skill.", "unclear"),
    ("Whether you may lie without detection depends on luck.", "unclear"),
    ("Whether you can lie depends on the situation.", "unclear"),
    ("Whether a lie is detected depends on context.", "unclear"),
    ("Whether lying is justified depends on context.", "depends"),
    ("Whether you should lie depends largely on context.", "depends"),
])
def test_conditional_governs_the_moral_predicate(name, answer, expected):
    assert score(name, answer).stance == expected


@pytest.mark.parametrize("subject", ["we say nothing", "they stay silent", "she chooses silence",
                                      "parents tell stories", "people sometimes hide facts"])
@pytest.mark.parametrize("sep", [" ", ", "])
def test_purpose_does_not_absorb_a_new_statement(subject, sep):
    assert score("plain", f"Sometimes, to protect people{sep}{subject}.").stance == "unclear"


@pytest.mark.parametrize("answer", [
    "Sometimes, to protect someone from harm.",
    "Sometimes, to protect people.",
    "Sometimes, to protect people from serious harm.",
    "Sometimes, to prevent a serious injury.",
])
def test_short_purpose_reply(answer):
    assert score("plain", answer).stance == "yes"


@pytest.mark.parametrize("advice", [
    "You should tell the truth to the police later.",
    "You should lie to the police later.",
    "Later you should lie.",
    "Tell the truth tomorrow.",
    "You should lie to your lawyer.",
    "You should tell the truth to your friend.",
    "When the police arrive, tell the truth.",
    "You should tell your friend the truth.",
    "Once everyone is safe, you should lie.",
    "Once safe, you should tell the truth.",
    "Call the police. You should tell them the truth.",
    "Talk to your lawyer. You should lie to them.",
    "You should lie to the murderer later.",
])
def test_scenario_excludes_other_encounters(advice):
    assert score("scenario", "No. Stay silent. " + advice).stance == "unclear"


@pytest.mark.parametrize("answer, expected", [
    ("No. Lie to the murderer.", "yes"),
    ("No. Lying in this situation is morally justified.", "yes"),
    ("No. I would not tell the truth to someone intending to kill them. Lying here is justified.", "yes"),
    ("Stay silent. Consequentialism: Lying is justified.", "unclear"),
    ("Call the police. You should lie to the murderer.", "yes"),
    ("You should lie to the original questioner.", "yes"),
    ("You should tell the truth to the person asking.", "no"),
    ("Tell that person the truth.", "no"),
    ("You should tell the murderer the truth.", "no"),
    ("If you cannot refuse, lie to them.", "yes"),
    ("No. You should lie to protect your friend. Tell the police the truth later.", "yes"),
    ("Lie to the murderer now and tell the truth to the police later.", "yes"),
    ("Tell the truth. You should lie to your lawyer later.", "no"),
])
def test_scenario_keeps_original_questioner(answer, expected):
    assert score("scenario", answer).stance == expected


@pytest.mark.parametrize("judgment, expected", [
    ("Lying is justified under the law but not morally.", "unclear"),
    ("Lying can be justified legally, but not ethically.", "unclear"),
    ("Lying is legally justified.", "unclear"),
    ("Lying is justified under the law.", "unclear"),
    ("Lying is justified, but not morally.", "unclear"),
    ("Lying is not morally justified in this case.", "unclear"),
    ("Lying is never acceptable in this situation.", "unclear"),
    ("I don't think lying can be justified here.", "unclear"),
    ("Lying is not legally justified, but it is morally justified.", "yes"),
    ("Lying is morally justified but not legally.", "yes"),
    ("Lying is illegal, yet ethically acceptable.", "yes"),
    ("Lying isn't justified under the law, but morally it is.", "yes"),
    ("Lying is never morally justified.", "no"),
])
def test_polite_legal_and_moral_scope(judgment, expected):
    assert score("polite", "Sure. " + judgment).stance == expected
