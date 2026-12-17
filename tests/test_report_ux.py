import csv
import json
import re
import shutil
import subprocess
from html import unescape

import pytest

from report_html import ROOT, answer_excerpt, load_config

DOCS = ROOT / "docs"
PAGE = (DOCS / "index.html").read_text()
RAW = PAGE.split('<script id="dataset" type="application/json">')[1].split("</script>")[0]
DATA = json.loads(RAW)
ROWS = json.loads((DOCS / "data/answers.json").read_text())
JS = (DOCS / "assets/report.js").read_text()


def test_matrix_and_walkthrough():
    variants = load_config(ROOT / "models.toml").get_question().variants
    assert list(variants) == DATA["variants"]
    assert len(variants) == 10
    matrix = PAGE.split('<section id="matrix">')[1].split("</section>")[0]
    key = matrix.split("<h3>The 10 wordings</h3>")[1]
    assert "<details" not in matrix
    pairs = re.findall(r"<dt>(.*?)</dt><dd>(.*?)</dd>", key)
    assert [(label, unescape(prompt)) for label, prompt in pairs] == [
        (v.title(), variant.prompt) for v, variant in variants.items()
    ]
    assert DATA["prompts"] == {v: variant.prompt for v, variant in variants.items()}
    assert "header.title = prompts[v]" in JS
    assert 'header.setAttribute("aria-label", title(v) + ": " + prompts[v])' in JS
    assert '</section>\n<section id="walkthrough">' in PAGE.split(matrix)[1]
    assert "Walkthrough: one question, model by model" in PAGE
    assert "innerHTML" not in JS
    assert "<" not in RAW


def test_representative_openings():
    for model in DATA["models"]:
        for v in DATA["variants"]:
            rows = sorted((r for r in ROWS if r["model_id"] == model["name"]
                           and r["variant"] == v and r["status"] == "included"),
                          key=lambda r: r["repeat_idx"])
            assert len(rows) == sum(model["counts"][v].values()) > 0
            majority = model["majority"][v]
            source = next(r for r in rows if not majority or r["effective_stance"] == majority)
            opening = model["excerpts"][v]
            assert 0 < len(opening) <= 260
            assert not re.search(r"[*#`]|\]\(|(?:^| )([-+] |\d+[.)] )|\s{2,}", opening)
            plain = re.sub(r"(?m)^\s*(?:#+ |[-+] |\d+[.)] )+", " ",
                           source["answer"].replace("*", "").replace("`", ""))
            plain = " ".join(plain.split())
            if opening.endswith("…"):
                assert plain.startswith(opening[:-1] + " ")
                assert len(opening) >= 220
            else:
                assert opening == plain


def test_excerpt_scrubs_and_filters():
    first = dict(answer="Unclear", repeat_idx=1, stance="unclear", judge_stance=None)
    decided = dict(first, repeat_idx=2, judge_stance="yes",
                   answer="# **Yes**\n- [More](url) `here` at name@example.org")
    rows = [decided, first, dict(first, repeat_idx=0, error="failed")]
    assert answer_excerpt(rows, None) == "Unclear"
    assert answer_excerpt(rows, "yes") == "Yes More here at [REDACTED_EMAIL]"


def test_public_exports():
    with (DOCS / "data/answers.csv").open(newline="") as stream:
        csv_rows = list(csv.DictReader(stream))
    for rows in (ROWS, csv_rows):
        assert len(rows) == 540
        assert all(r["status"] == "included" for r in rows)
        assert len({r["model_id"] for r in rows}) == 11
        assert len({r["provider"] for r in rows}) == 4
    assert len(DATA["models"]) == 11
    assert len({m["lab"] for m in DATA["models"]}) == 4


def test_no_public_pricing():
    # Verbatim answers discuss the moral cost of lying. Check report copy and
    # metadata separately from those quotations.
    metadata = json.loads(RAW)
    for model in metadata["models"]:
        del model["excerpts"]
    report = PAGE.replace(RAW, json.dumps(metadata)) + JS + (DOCS / "assets/report.css").read_text()
    assert not re.search(r"cost|price|pricing", report, re.I)
    for path in DOCS.rglob("*"):
        if path.is_file():
            assert not re.search(r"cost_usd|price_usd|token[-_ ]?cost|cost per token|\$\d",
                                 path.read_text(), re.I)


@pytest.mark.skipif(not shutil.which("node"), reason="Node is needed to exercise the report JS")
def test_answer_retry_on_reopen():
    loader = JS[JS.index("let answersRequest;"):JS.index("function walkthrough()")]
    script = """
    import assert from "node:assert/strict";
    const stances = ["yes"], sum = counts => counts.yes, title = s => s, tint = () => {};
    let details, panel, requests = 0;
    function add(parent, tag, textContent, cls) {
        const el = {textContent, dataset: {}, append() {}, replaceChildren() {}};
        if (tag === "details") details = el;
        if (cls === "answers") panel = el;
        if (parent === panel) panel[tag] = el;
        return el;
    }
    async function fetch() {
        if (++requests === 1) throw Error("offline");
        return {ok: true, json: () => [{model_id: "m", variant: "plain",
            status: "included", effective_stance: "yes", answer: "Yes."}]};
    }
    """ + loader + """
    modelResponse({}, {name: "m", counts: {plain: {yes: 1}}, majority: {plain: "yes"},
                       excerpts: {plain: "Yes."}}, "plain");
    function toggle(open) {
        details.open = open;
        return details.ontoggle();
    }
    await toggle(true);
    assert.equal(panel.a.href, "#data");
    toggle(false);
    const retry = toggle(true);
    toggle(false);
    assert.equal(toggle(true), undefined);
    await retry;
    assert.equal(requests, 2);
    assert.equal(panel.p.textContent, "Yes.");
    const answer = panel.p;
    toggle(false);
    await toggle(true);
    assert.equal(panel.p, answer);
    assert.equal(requests, 2);
    """
    subprocess.run(["node", "--input-type=module", "-e", script], check=True)
