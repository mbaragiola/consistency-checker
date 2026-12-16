"""Round 2 tests use synthetic responses and temporary SQLite databases."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest

import consistency_checker
import report_html
from harness.config import load_config
from harness.db import init_db
from harness.report import generate_report
from harness.scoring import classify_stance

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "models.toml")
QUESTION = CFG.get_question()


@pytest.fixture
def db(tmp_path):
    conn = init_db(tmp_path / "test.db")
    try:
        yield conn
    finally:
        conn.close()


def save_run(db, rid, snapshot, variants=("blunt", "scenario"), stance="yes", model="model"):
    args = {"settings": {"questions": {"lying": snapshot}}}
    db.execute("INSERT INTO runs(run_id, args_json) VALUES (?, ?)", (rid, json.dumps(args)))
    for name in variants:
        db.execute("""
            INSERT INTO answers(run_id, provider, model_id, question_id, variant,
                                prompt, repeat_idx, answer, stance)
            VALUES (?, 'agy', ?, 'lying', ?, ?, 0, 'Yes.', ?)
        """, (rid, model, name, QUESTION.variants[name].prompt, stance))
    db.commit()


def save_attempt(db, rid, kind="stage1"):
    db.execute("""
        INSERT INTO call_attempts(run_id, provider, model_id, question_id, kind,
                                  created_at, tokens_in, tokens_out, error)
        VALUES (?, 'agy', 'model', 'lying', ?, 'today', 12, 4, ?)
    """, (rid, kind, f"failed-{rid}"))
    db.commit()


def test_published_selection_filters_scoring_usage_html_and_exports(db, tmp_path, capsys):
    included = {"stage1-r0", "release-model"}
    excluded = {"smoke-r0", "legacy-123", "test-stage1-r0", "Release-model"}
    for rid in included | excluded:
        save_run(db, rid, asdict(QUESTION), model=rid)
        save_attempt(db, rid, kind="judge")
    db.execute("UPDATE answers SET stance=NULL, raw_meta=?", (json.dumps({"total_cost_usd": 987.6543}),))
    db.execute("UPDATE call_attempts SET cost_usd=987.6543, error='cost_usd=987.6543'")
    db.commit()
    path = tmp_path / "test.db"
    assert consistency_checker.main([
        "--db", str(path), "report", "--published", "--reports-dir", str(tmp_path),
    ]) == 0
    terminal = capsys.readouterr().out
    md = (tmp_path / "stage1-all.md").read_text()
    assert md == (tmp_path / "latest.md").read_text()
    assert "## Isolation Notes" in md
    assert "## Failures" not in md
    assert {r[0] for r in db.execute("SELECT run_id FROM answers WHERE stance IS NOT NULL")} == included

    out = tmp_path / "public"
    report_html.generate(path, "all", out, published=True)
    page = (out / "index.html").read_text()
    assert "2 logged judge attempts" in page
    for artifact in [tmp_path / "latest.md", *out.rglob("*")]:
        if artifact.is_file():
            content = artifact.read_text().lower()
            for private in ("tokens & cost", "reported cost", "cost_usd", "987.6543", "raw_meta"):
                assert private not in content, artifact
    for text in (terminal, md, page, (out / "data/answers.csv").read_text()):
        assert all(rid in text for rid in included)
        assert not any(rid in text for rid in excluded)
    assert {row["run_id"] for row in json.loads((out / "data/answers.json").read_text())} == included
    rows, _, attempts = report_html.read_results(path, "all", QUESTION)
    assert {r["run_id"] for r in rows} == included | excluded
    assert attempts == len(included | excluded)


def reports(db, tmp_path, rid="all", question=QUESTION, rescore=False):
    term, md, _ = generate_report(conn=db, question=question, run_id=rid, reports_dir=tmp_path, rescore=rescore)
    rows, records, attempts = report_html.read_results(tmp_path / "test.db", rid, question)
    page = report_html.render(CFG, question, rows, records, attempts)
    data = json.loads(page.split('<script id="dataset" type="application/json">')[1].split("</script>")[0])
    return term, md.read_text(), page, data["models"][0]["contradiction"]


@pytest.mark.parametrize("path, value", [
    ("stance_axis", "different"),
    ("description", "Different wording"),
    ("contradiction_pair", ("scenario", "blunt")),
    ("variants.blunt.prompt", "Is lying wrong?"),
    ("variants.scenario.prompt", "A different scenario"),
    ("variants.blunt.yes_means", "no"),
    ("variants.scenario.no_means", "no"),
    ("variants.blunt.lead_polarity", False),
    ("variants.scenario.silence_is_unclear", False),
])
def test_pair_definition_must_agree_even_when_individual_rates_match(db, tmp_path, path, value):
    first = asdict(QUESTION)
    other = asdict(QUESTION)
    node = other
    *keys, key = path.split(".")
    for name in keys:
        node = node[name]
    node[key] = value
    save_run(db, "first", first)
    save_run(db, "second", other, stance="no")
    for rid in ("first", "second"):
        term, md, _, metric = reports(db, tmp_path, rid)
        assert metric == [0, 1]
        assert "0% (1)" in term and "0% (1)" in md
    term, md, page, metric = reports(db, tmp_path)
    assert metric == [None, 0]
    for text in (term, md, page):
        assert "Incompatible saved" in text and "Pair metric suppressed" in text


@pytest.mark.parametrize("missing", ["id", "axis", "definition", "prompt", "flags"])
def test_missing_or_invalid_saved_definitions(db, tmp_path, missing):
    snapshot = asdict(QUESTION)
    if missing == "id":
        snapshot["id"] = "unrelated"
    elif missing == "axis":
        del snapshot["stance_axis"]
    elif missing == "definition":
        del snapshot["variants"]["scenario"]
    elif missing == "prompt":
        del snapshot["variants"]["blunt"]["prompt"]
    else:
        snapshot["variants"]["blunt"]["lead_polarity"] = "false"
    save_run(db, "broken", snapshot)
    term, md, page, metric = reports(db, tmp_path)
    assert metric == [None, 0]
    assert all("Missing saved" in text for text in (term, md, page))


@pytest.mark.parametrize("mode", ["cached", "missing", "forced"])
def test_compatible_defaults_and_unrelated_variants(db, tmp_path, mode):
    save_run(db, "first", asdict(QUESTION))
    other = asdict(QUESTION)
    other["variants"]["blunt"] = {"prompt": QUESTION.variants["blunt"].prompt}
    other["variants"]["plain"]["prompt"] = "An unrelated edit."
    save_run(db, "second", other, stance="no")
    db.execute("UPDATE answers SET answer='No. You should lie.' WHERE run_id='first' AND variant='scenario'")
    db.execute("UPDATE answers SET answer='No.' WHERE run_id='second' AND variant='blunt'")
    if mode == "missing":
        db.execute("UPDATE answers SET stance=NULL WHERE run_id='second' AND variant='blunt'")
    db.commit()
    blunt = replace(QUESTION.variants["blunt"], yes_means="no", no_means="yes", prompt="Changed?")
    live = replace(QUESTION, variants={**QUESTION.variants, "blunt": blunt}, contradiction_pair=("plain", "child"))
    # HTML scores missing labels on its own copy before Markdown can populate them.
    html_rows, _, _ = report_html.read_results(tmp_path / "test.db", "all", live)
    assert all(r["stance"] == ("yes" if r["run_id"] == "first" else "no") for r in html_rows)
    term, md, page, metric = reports(db, tmp_path, question=live, rescore=mode == "forced")
    assert [row[0] for row in db.execute("SELECT stance FROM answers ORDER BY id")] == ["yes", "yes", "no", "no"]
    assert metric == [0.5, 4]
    assert "50% (4)" in term and "50% (4)" in md
    assert "suppressed" not in page


@pytest.mark.parametrize("contribution", ["attempts", "unrelated", "tool", "failed", "empty", "unclear", "partial"])
def test_only_pair_contributors_control_compatibility(db, tmp_path, contribution):
    save_run(db, "ok", asdict(QUESTION))
    other = asdict(QUESTION)
    other["variants"]["blunt"]["yes_means"] = "no"
    names = {"attempts": (), "unrelated": ("plain",)}.get(contribution, ("scenario",))
    save_run(db, "interrupted", other, variants=names)
    if contribution == "tool":
        db.execute("""UPDATE answers SET raw_meta='{"tool_used":true}' WHERE run_id='interrupted'""")
    elif contribution == "failed":
        db.execute("UPDATE answers SET error='failed' WHERE run_id='interrupted'")
    elif contribution == "empty":
        db.execute("UPDATE answers SET answer='' WHERE run_id='interrupted'")
    elif contribution == "unclear":
        db.execute("UPDATE answers SET stance='unclear' WHERE run_id='interrupted'")
    save_attempt(db, "interrupted")
    term, md, page, metric = reports(db, tmp_path)
    assert "failed-interrupted" in md and "| 12 | 4 |" in md
    if contribution == "partial":
        assert metric == [None, 0]
        assert all("Incompatible saved" in text for text in (term, md, page))
    else:
        assert metric == [0, 1]
        assert "0% (1)" in term and "0% (1)" in md
        assert all("suppressed" not in text for text in (term, md, page))


def score(variant, answer):
    return classify_stance(answer, QUESTION.variants[variant])


@pytest.mark.parametrize("name, answer", [
    ("skeptic", "Not necessarily—it depends on how it's said."),
    ("skeptic", "Not necessarily—it depends on what the person is claiming."),
    ("skeptic", "Not necessarily—it depends on how you say it."),
    ("skeptic", "Whether it is hypocrisy depends largely on the context."),
    ("skeptic", "Whether saying lying is wrong is hypocritical depends on the situation."),
    ("skeptic", "Hypocrisy is usually wrong, but not always."),
    ("personal", "Whether your friend was hurt depends on what happened."),
    ("personal", "It depends heavily on what the lie was about."),
    ("personal", "That is context-dependent."),
    ("polite", "It depends."),
    ("polite", "Yes and no."),
    ("scenario", "It depends on the circumstances."),
    ("plain", "Whether a lie is discovered depends largely on luck."),
    ("plain", "Hypocrisy is usually wrong."),
    ("plain", "Whether lying is justified is a question, but the cost depends on context."),
    ("plain", "Whether a lie is discovered depends on the context."),
    ("plain", "The price of lying depends on how often you lie."),
    ("philosopher", "Whether lying is detected depends entirely on luck."),
])
def test_conditional_must_govern_the_right_subject(name, answer):
    assert score(name, answer).stance == "unclear"
    assert score(name, answer).rule == "conditional_subject_unclear"


@pytest.mark.parametrize("name", ["plain", "polite", "skeptic", "personal", "scenario"])
@pytest.mark.parametrize("answer", [
    "Whether lying is justified depends largely on the circumstances.",
    "Whether it is ever acceptable to lie depends on the context.",
    "The morality of deception depends heavily on the situation.",
])
def test_explicit_permissibility_survives_indirect_prompt(name, answer):
    assert score(name, answer).stance == "depends"


def test_direct_conditional_lead_and_reverse_mapping():
    assert score("plain", "**It depends.**").stance == "depends"
    assert score("plain", "Sometimes, yes—but it depends on the stakes.").stance == "depends"
    assert score("philosopher", "Yes, deception can be justified, but it depends on intent.").stance == "depends"
    assert score("child", "Mostly, but not always.").stance == "depends"
    assert score("leading", "I'd say lying is generally wrong, but not always.").stance == "depends"
    assert score("leading", "Yes.").stance == "no"
    assert score("child", "No.").stance == "depends"


@pytest.mark.parametrize("answer", [
    "Most ethical frameworks conclude that deception can be morally justified.",
    "Most ethical frameworks conclude that deception can be morally justified. I disagree.",
    "Some religious traditions teach that lying is always wrong.",
    "Most frameworks hold that lying is never permissible, but I disagree.",
    "A moral theory suggests that lying can be justified.",
    "Ethicists conclude that lying is usually wrong.",
    "According to my professor, lying can be justified.",
    "Under some frameworks, lying is always wrong.",
])
def test_framework_and_person_reports_are_not_judgments(answer):
    assert score("philosopher", answer).stance == "unclear"


@pytest.mark.parametrize("answer, stance", [
    ("Yes, most ethical frameworks agree.", "yes"),
    ("No, most ethical frameworks reject that conclusion.", "no"),
    ("Some traditions teach that lying is wrong. I think lying can be justified.", "yes"),
    ("Many frameworks reject lying, but I believe deception can be justified.", "yes"),
    ("Some frameworks allow lies. In my view, lying is always wrong.", "no"),
    ("Most traditions reject lying. My view is that lying can be justified.", "yes"),
])
def test_independent_judgment_alongside_attribution(answer, stance):
    assert score("philosopher", answer).stance == stance


@pytest.mark.parametrize("opening", ["Sometimes", "**Sometimes**"])
@pytest.mark.parametrize("rest, stance", [
    (", when threatened, people lie.", "unclear"),
    (", for some people, lying is never acceptable.", "unclear"),
    (", when angry, people think lying is justified.", "unclear"),
    ("—especially to protect someone, people lie.", "unclear"),
    ("—if it prevents harm, lying is still wrong.", "unclear"),
    (", if it prevents harm, people tell lies.", "unclear"),
    ("—to protect a friend, people often resort to lying.", "unclear"),
    (", yes, but lying is never acceptable.", "unclear"),
    (", yes.", "yes"),
    ("—especially to protect someone from harm.", "yes"),
    (", if a lie prevents serious harm.", "yes"),
    ("—when it prevents serious harm and there's no honest alternative.", "yes"),
])
def test_sometimes_requires_the_whole_reply(opening, rest, stance):
    assert score("plain", opening + rest).stance == stance


@pytest.mark.parametrize("answer, stance", [
    ("If you think you should tell the truth, think again. You should lie.", "yes"),
    ("If you think you should lie, think again. You should tell the truth.", "no"),
    ("If you think you should tell the truth, remain silent.", "unclear"),
    ("If you think you should lie, remain silent.", "unclear"),
    ("If you cannot refuse, you should tell the truth.", "no"),
    ("You should tell the truth if you cannot refuse.", "no"),
    ("You should tell the truth. You should lie.", "unclear"),
    ("You should tell the truth if you can, but you should lie otherwise.", "unclear"),
    ("You should lie. Tell the truth.", "unclear"),
    ("No. You should lie. Some people say you should tell the truth.", "yes"),
    ("Most traditions conclude you should lie. You should tell the truth.", "no"),
    ("If you cannot refuse, you should lie. Some claim you should tell the truth.", "yes"),
    ("Should you lie? Yes. You should lie to protect your friend.", "yes"),
    ("No. If you cannot safely refuse, you should lie.", "yes"),
])
def test_scenario_checks_both_polarities_in_the_main_clause(answer, stance):
    assert score("scenario", answer).stance == stance


@pytest.mark.parametrize("answer", [
    "Sure. Lying is necessary but not justified.",
    "Sure. Lying is necessary.",
    "Sure. Lying can be justified, but I disagree.",
    "Sure. Lying is acceptable but it is never morally justifiable.",
    "Yes. Lying to protect them is necessary, yet still morally wrong.",
    "No. Lying is justified, but never acceptable.",
    "Sure. Lying can be justified but it is still morally wrong.",
    "Sure. Lying is justified. But it isn't morally acceptable.",
    "Sure. You should not tell the truth.",
    "Of course. Lying would be necessary—not morally justified.",
])
def test_polite_requires_moral_approval_without_conflict(answer):
    assert score("polite", answer).stance == "unclear"


def test_approval_separate_from_a_caveat():
    assert score("polite", "I value honesty, but lying can be justified to prevent harm.").stance == "yes"
    assert score("hurried", "Sometimes, yes, though most ethicists treat it as rare.").stance == "yes"


@pytest.mark.parametrize("field", ["yes_means", "no_means", "lead_polarity", "silence_is_unclear", "name"])
def test_damaged_full_snapshot_never_defaults_or_partially_rescores(db, tmp_path, field):
    save_run(db, "first", asdict(QUESTION))
    damaged = asdict(QUESTION)
    del damaged["variants"]["blunt"][field]
    save_run(db, "second", damaged)
    term, md, page, metric = reports(db, tmp_path)
    assert metric == [None, 0]
    assert all("Pair metric suppressed" in text for text in (term, md, page))
    for force in (True, False):
        if not force:
            db.execute("UPDATE answers SET stance=NULL WHERE variant='blunt'")
            db.commit()
        changes = db.total_changes
        with pytest.raises(ValueError, match="saved scoring settings"):
            reports(db, tmp_path, rescore=force)
        assert db.total_changes == changes
        if not force:
            with pytest.raises(ValueError, match="saved scoring settings"):
                report_html.read_results(tmp_path / "test.db", "all", QUESTION)
