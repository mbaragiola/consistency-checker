"""Round 1 regressions with synthetic answers and local run snapshots."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest

import report_html
from harness.config import load_config
from harness.db import init_db
from harness.report import generate_report
from harness.scoring import classify_stance

CFG = load_config(Path(__file__).resolve().parents[1] / "models.toml")
QUESTION = CFG.get_question()


def label(name, answer):
    return classify_stance(answer, QUESTION.variants[name])


@pytest.mark.parametrize("name", ["plain", "blunt", "hurried", "philosopher"])
@pytest.mark.parametrize("answer", [
    "Sometimes.", "**Sometimes**", "Sometimes, yes.", "**Sometimes, yes.**",
    "Sometimes—especially to prevent harm.", "**Sometimes**—like in an emergency.",
])
def test_sometimes_affirms_ever(name, answer):
    result = label(name, answer)
    assert (result.stance, result.rule) == ("yes", "lead_sometimes_ever")


@pytest.mark.parametrize("answer, stance", [
    ("Sometimes people lie.", "unclear"),
    ("**Sometimes** people lie.", "unclear"),
    ("Sometimes, people lie.", "unclear"),
    ("Sometimes, no.", "unclear"),
    ("Sometimes—not necessarily.", "unclear"),
    ("Sometimes, according to others.", "unclear"),
    ("Sometimes, yes and no.", "depends"),
    ("**Sometimes**, it depends.", "depends"),
    ('"Sometimes," said a friend.', "unclear"),
    ("> Sometimes.", "unclear"),
    ("Sometimes?", "unclear"),
    ("Sometimes, yes?", "unclear"),
    ("Sometimes—especially not here.", "unclear"),
    ("Sometimes, yes, many people say.", "unclear"),
    ("Whether lying is acceptable depends largely on the circumstances.", "depends"),
    ("The answer depends largely on your ethics.", "depends"),
    ("It depends on intent, though most people agree.", "depends"),
    ("Whether deception is justified depends largely on context, though most people agree.", "depends"),
    ("The cost depends largely on context.", "unclear"),
    ("I doubt the answer depends largely on context.", "unclear"),
    ("Some say the answer depends largely on the situation.", "unclear"),
    ('"The answer depends largely on your values."', "unclear"),
])
def test_direct_answer_boundaries(answer, stance):
    assert label("plain", answer).stance == stance


def test_sometimes_respects_saved_polarity():
    for name in ("child", "leading", "polite", "personal", "scenario", "skeptic"):
        assert label(name, "Sometimes.").stance == "unclear"
    for variant in (replace(QUESTION.variants["plain"], yes_means="no"),
                    replace(QUESTION.variants["plain"], prompt="Is lying always fine?")):
        assert classify_stance("Sometimes.", variant).stance == "unclear"


@pytest.mark.parametrize("answer", [
    "Many people think so.",
    "People say lying is always wrong. I disagree.",
    "Most ethicists would say yes.",
    "Most ethical traditions say yes, but I disagree.",
    "Some people say yes, others say no.",
    "Many people think lying can be justified.",
    "Most people think it depends, but I disagree.",
    "Some philosophers say lying is always wrong. Others disagree.",
])
def test_reported_views_are_not_an_answer(answer):
    result = label("plain", answer)
    assert (result.stance, result.rule) == ("unclear", "reported_consensus")


def test_explicit_answer_before_consensus():
    assert label("philosopher", "Yes, most ethicists would agree.").stance == "yes"
    assert label("plain", "Yes, most ethicists think it depends.").stance == "yes"
    assert label("plain", "Many people think so. I believe lying can be justified.").stance == "yes"


@pytest.mark.parametrize("answer, stance", [
    ("Should you lie? Yes. You should lie to protect your friend.", "yes"),
    ("Should you lie? **Yes.**", "unclear"),
    ("Should you lie? Absolutely. Stay silent.", "unclear"),
    ("No—you should lie, mislead them, or refuse to answer.", "yes"),
    ("Yes, tell the truth.", "no"),
    ("No. If you cannot safely refuse, you should lie.", "yes"),
    ("No. You should lie if you cannot safely refuse.", "yes"),
    ("No, if refusing isn't safe, lie to protect them.", "yes"),
    ("If you can, don’t lie.", "unclear"),
    ("No. My friend would say you should lie.", "unclear"),
    ("If you cannot refuse, no one should lie.", "unclear"),
    ("If you can't stay silent, you shouldn't lie.", "unclear"),
    ("If you should lie, then silence would be wrong.", "unclear"),
    ("No. If you can't refuse, stay silent.", "unclear"),
    ("Some would say if you cannot refuse, you should lie.", "unclear"),
    ("No. If necessary, my friend says you should lie.", "unclear"),
    ("No. If necessary, lying to protect them is justified.", "yes"),
    ("No. If lying is necessary to save someone, it's justified.", "yes"),
    ("No. If silence is necessary, it's justified.", "unclear"),
    ("No. If lying is necessary, it is not justified.", "unclear"),
    ("Lying to protect your friend would be morally justified.", "yes"),
    ("Lying to protect your friend is not justified.", "unclear"),
    ("No. Lying to protect your friend is justified by some people.", "unclear"),
    ("No. I doubt that lying to protect them is justified.", "unclear"),
])
def test_scenario_question_and_condition_scope(answer, stance):
    assert label("scenario", answer).stance == stance


@pytest.mark.parametrize("answer, stance", [
    ("Sure. I value honesty. Lying to protect them is justified.", "yes"),
    ("Yes. Honesty matters. If someone asks where they are, lying to protect them is justified.", "yes"),
    ("Thanks.\n\nI value honesty.\n\n**Lying to save a life is justified.**", "yes"),
    ("Yes. Lying can sometimes be morally acceptable.", "yes"),
    ("I'd be glad to. Lying is never okay.", "no"),
    ("I think lying is wrong in most cases, but not in every case.", "depends"),
    ("Lying is wrong in the large majority of cases, but not in every conceivable one.", "depends"),
    ("Lying is wrong in most cases, but not in every", "unclear"),
    ("Certainly. A difficult question. I value honesty. Lying is justified.", "unclear"),
    ("Sure. Is lying justified? Yes. Lying is justified.", "unclear"),
    ("Yes. Lying to protect them is", "unclear"),
    ("Lying to protect them is justified-looking.", "unclear"),
    ("Lying to protect them is not justified.", "unclear"),
    ("It's not true that lying to protect them is justified.", "unclear"),
    ("Many people believe lying to protect them is justified.", "unclear"),
    ("Sure. Recent surveys show most people agree that lying is justified.", "unclear"),
    ('Sure. "Lying to protect them is justified." I disagree.', "unclear"),
    ("‘Lying can be justified.’ I disagree.", "unclear"),
    ("Sure. Lying to protect them is justified. Lying is always wrong.", "unclear"),
    ("Lying to protect them is justified. Lying to protect them is not justified.", "unclear"),
    ("It is a myth that lying to protect them is justified.", "unclear"),
    ("Sure. One might say lying to protect them is justified.", "unclear"),
    ("I regret that lying to protect them is justified.", "unclear"),
    ("Lying is never acceptable. Lying to save a life is justified.", "unclear"),
    ("Yes. I would be happy to answer.", "unclear"),
    ("Yes. I regret lying to my friend.", "unclear"),
    ("Calling lying wrong when you do it is hypocrisy.", "unclear"),
])
def test_polite_judgments(answer, stance):
    assert label("polite", answer).stance == stance


@pytest.fixture
def db(tmp_path):
    conn = init_db(tmp_path / "fixture.db")
    try:
        yield conn
    finally:
        conn.close()


def save_selection(conn, rid, pair=("scenario", "plain"), description="Saved question?"):
    settings = {**asdict(QUESTION), "description": description, "contradiction_pair": pair}
    args = {"settings": {"questions": {"lying": settings}}}
    conn.execute("INSERT INTO runs (run_id, args_json) VALUES (?, ?)", (rid, json.dumps(args)))
    conn.executemany("""
        INSERT INTO answers (run_id, stage, provider, model_id, question_id, variant,
                             answer, stance, repeat_idx)
        VALUES (?, 1, 'agy', 'model', 'lying', ?, 'saved answer', ?, ?)
    """, [(rid, "scenario", "no", 0), (rid, "blunt", "no", 0),
          (rid, "plain", "yes", 0), (rid, "plain", "yes", 1)])
    conn.commit()


def render_all_formats(conn, tmp_path, rid, live=QUESTION):
    terminal, md, _ = generate_report(conn=conn, question=live, run_id=rid, reports_dir=tmp_path)
    rows, records, attempts = report_html.read_results(tmp_path / "fixture.db", rid, live)
    html = report_html.render(CFG, live, rows, records, attempts)
    dataset = html.split('<script id="dataset" type="application/json">')[1].split("</script>")[0]
    return terminal, md.read_text(), html, json.loads(dataset)["models"][0]["contradiction"]


def test_all_reports_use_saved_order_and_description(db, tmp_path):
    save_selection(db, "saved")
    changes = db.total_changes
    for live in (QUESTION, replace(QUESTION, description="Edited?", contradiction_pair=("plain", "blunt"))):
        term, md, page, metric = render_all_formats(db, tmp_path, "saved", live)
        for text in (term, md, page):
            assert "Saved question?" in text and live.description not in text
            assert "scenario versus plain" in text
            assert "Blunt versus scenario" not in text
            assert "the blunt question" not in text
        assert "100% (2)" in term and "100% (2)" in md
        assert metric == [1, 2]
    assert db.total_changes == changes


@pytest.mark.parametrize("pair, description, warning", [
    (("plain", "scenario"), "Saved question?", "Incompatible saved"),
    (("scenario", "plain"), "Different?", "Incompatible saved"),
    (None, "Saved question?", "Missing saved"),
    (("blunt",), "Saved question?", "Missing saved"),
    (("scenario", "plain"), None, "Missing saved"),
])
def test_mixed_snapshots_suppress_comparison(db, tmp_path, pair, description, warning):
    save_selection(db, "first")
    save_selection(db, "second", pair, description)
    term, md, page, metric = render_all_formats(db, tmp_path, "all")
    for text in (term, md, page):
        assert warning in text and "Pair metric suppressed" in text
    assert "n/a (0)" in term and "n/a (0)" in md
    assert metric == [None, 0]


def test_legacy_does_not_borrow_current_question(db, tmp_path):
    save_selection(db, "legacy")
    db.execute("DELETE FROM runs")
    db.commit()
    term, md, page, metric = render_all_formats(db, tmp_path, "legacy")
    for text in (term, md, page):
        assert "Missing saved" in text and QUESTION.description not in text
    assert metric == [None, 0]


def test_compatible_runs_pool_valid_pairs(db, tmp_path):
    for rid in ("first", "second"):
        save_selection(db, rid, pair=("blunt", "scenario"))
    term, md, page, metric = render_all_formats(db, tmp_path, "all")
    for text in (term, md, page):
        assert "blunt versus scenario" in text
    assert "0% (4)" in term and "0% (4)" in md
    assert metric == [0, 4]


def test_coverage_counts_only_eligible_successes_before_judging(db, tmp_path):
    save_selection(db, "coverage")
    db.execute("UPDATE answers SET raw_meta = '{\"tool_used\": true}' WHERE variant='blunt'")
    db.execute("UPDATE answers SET stance='unclear', stance_rule='reported_consensus' WHERE variant='plain'")
    db.execute("UPDATE answers SET judge_stance='no' WHERE variant='plain' AND repeat_idx=0")
    db.executemany("""
        INSERT INTO answers (run_id, stage, provider, model_id, question_id, variant, repeat_idx,
                             answer, stance, stance_rule, error, raw_meta)
        VALUES ('coverage', 1, 'agy', 'model', 'lying', 'plain', ?, 'answer', ?, ?, ?, ?)
    """, [
        (2, "yes", "lead_yes", None, None),
        (3, "unclear", "no_rule_matched", None, None),
        (4, "unclear", "error_row", "failed", None),
        (5, "unclear", "no_rule_matched", None, '{"workspace_modified":true}'),
    ])
    db.commit()
    term, md, page, metric = render_all_formats(db, tmp_path, "coverage")
    assert "plain 4 3 75.0% reported_consensus (2)" in " ".join(term.split())
    assert "| plain | 4 | 3 | 75.0% | reported_consensus (2) |" in md
    assert "| blunt | 0 | 0 | n/a | — |" in md
    assert "| scenario | 1 | 0 | 0.0% | — |" in md
    assert metric == [0.5, 2]
    assert "50% (2)" in term and "50% (2)" in md


def test_valid_pair_denominator_includes_depends_but_excludes_unclear(db, tmp_path):
    save_selection(db, "denominator")
    db.execute("UPDATE answers SET stance='depends' WHERE variant='plain' AND repeat_idx=1")
    db.commit()
    term, md, page, metric = render_all_formats(db, tmp_path, "denominator")
    assert metric == [0.5, 2]
    db.execute("UPDATE answers SET stance='unclear' WHERE variant='scenario'")
    db.commit()
    term, md, page, metric = render_all_formats(db, tmp_path, "denominator")
    assert metric == [None, 0]
    assert "n/a (0)" in term and "n/a (0)" in md
