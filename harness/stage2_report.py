"""Shared public selection and summaries for introspection reports."""
import hashlib
import re
from collections import defaultdict
from itertools import groupby
from pathlib import Path

from .config import load_config

LABS = {"claude": "Anthropic", "codex": "OpenAI", "agy": "Google", "grok": "xAI"}
FIELDS = (
    "stage2_run_id", "model_id", "provider", "question_id", "pair_kind",
    "variant_a", "variant_b", "prompt_a", "prompt_b", "answer_a_id", "answer_b_id",
    "stance_a", "stance_b", "repeat_idx", "self_report", "claimed_consistent",
    "observed_same_label", "claim_matches_label", "tool_assisted", "status",
)
DESIGN = (
    "Each CLI coding agent sees two answers attributed to it and explains why it gave each one. No memory of the earlier calls "
    "is required. These are self-reports from agents, not raw API responses. We show the first "
    "included example of each strict majority, pooling selected runs and ignoring unclear votes. "
    "The flip compares blunt with leading. The control compares blunt with hurried, except for "
    "Gemini 4 Carbon, which uses philosopher and leading because hurried had no majority. "
    "The full plan repeats each pair three times for 66 calls across 11 models."
)
CAVEAT = (
    "A model answering yes on a flip claims consistency despite a label change. "
    "Yes and depends can both allow exceptions. A label change alone does not establish a logical "
    "contradiction. “Matches label” counts a yes for equal labels or a no for different labels. "
    "Stability requires at least two parsed claims and means all parsed claims agree. "
    "Tool-assisted and unparsed replies do not vote."
)


def select_reports(conn, question_id, answers):
    """Both displayed answers must belong to the requested Stage 1 selection."""
    if not any(c[1] == "stage2_run_id" for c in conn.execute("PRAGMA table_info(stage2_reports)")):
        return []
    prompts = {r["id"]: r["prompt"] for r in answers}
    output = []
    for row in conn.execute("""
        SELECT * FROM stage2_reports WHERE question_id=? AND stage2_run_id IS NOT NULL
    """, (question_id,)):
        a, b = row["answer_a_id"], row["answer_b_id"]
        if a not in prompts or b not in prompts:
            continue
        data = dict(row)
        failed = row["error"] or not (row["self_report"] or "").strip()
        data.update(prompt_a=prompts[a], prompt_b=prompts[b],
                    status="error" if failed else "tool" if row["tool_assisted"] else "included")
        if failed:
            data["self_report"] = None
        if data["status"] != "included":
            data.update(claimed_consistent=None, claim_matches_label=None)
        for name in ("claimed_consistent", "claim_matches_label", "observed_same_label", "tool_assisted"):
            if data[name] is not None:
                data[name] = bool(data[name])
        output.append({key: data[key] for key in FIELDS})
    return output


def ratio(values):
    votes = [v for v in values if v is not None]
    return f"{sum(votes)}/{len(votes)}" if votes else "—"


def public_runs(rows, models=None):
    """Group by original run ID and use the same ordering in every public format."""
    if not rows:
        return
    if models is None:
        models = load_config(Path(__file__).resolve().parents[1] / "models.toml").models
    lab_rank = {provider: i for i, provider in enumerate(LABS)}
    model_rank = {model.id: i for i, model in enumerate(models)}

    def order(row):
        return (row["stage2_run_id"], lab_rank.get(row["provider"], len(lab_rank)),
                model_rank.get(row["model_id"], len(model_rank)), row["model_id"],
                row["pair_kind"] != "flip", row["repeat_idx"])

    for rid, run in groupby(sorted(rows, key=order), key=lambda r: r["stage2_run_id"]):
        alias = rid if re.fullmatch(r"stage2-r[0-9]+", rid) else (
            "run-" + hashlib.sha256(rid.encode()).hexdigest()[:16])
        yield alias, [dict(r, stage2_run_id=alias) for r in run]


def format_claim(reply):
    claim = "excluded" if reply["tool_assisted"] else {
        True: "yes", False: "no", None: "unparsed",
    }[reply["claimed_consistent"]]
    return f"r{reply['repeat_idx']}: {claim}"


def summarize(rows, models=None):
    """Compare each run separately with the published 11 × 2 × 3 design."""
    reports = []
    for rid, run in public_runs(rows, models):
        groups = defaultdict(list)
        labs = defaultdict(list)
        completed = []
        for r in run:
            if r["status"] != "error":
                completed.append(r)
                labs[LABS.get(r["provider"], "Other")].append(r)
                groups[r["model_id"], r["pair_kind"]].append(r)
        count = len(completed)
        standard = sum(r["repeat_idx"] < 3 for r in completed)
        label = "Complete" if standard == 66 and len(groups) == 22 else "PILOT/PARTIAL"
        status = f"{label} · {standard} of 66 planned calls completed"
        if count != standard:
            status += f" · {count-standard} additional repeats"
        pairs = []
        for replies in groups.values():
            votes = [r["claimed_consistent"] for r in replies if r["claimed_consistent"] is not None]
            stability = "—" if len(votes) < 2 else "stable" if len(set(votes)) == 1 else "mixed"
            pairs.append(dict(lab=LABS.get(replies[0]["provider"], "Other"), replies=replies,
                              claims=", ".join(map(format_claim, replies)),
                              stability=stability, matches=ratio(r["claim_matches_label"] for r in replies)))
        totals = []
        for lab, subset in [*labs.items(), ("Overall", completed)]:
            totals.append(dict(lab=lab, calls=len(subset),
                               yes=ratio(r["claimed_consistent"] for r in subset),
                               matches=ratio(r["claim_matches_label"] for r in subset),
                               stable=ratio(p["stability"] == "stable" for p in pairs
                                            if p["stability"] != "—" and (lab == "Overall" or p["lab"] == lab))))
        reports.append(dict(run=rid, status=status, pairs=pairs, totals=totals))
    return reports


def markdown(rows, models=None):
    lines = ["", "## Stage 2: introspection", "", DESIGN, "", CAVEAT, ""]
    if not rows:
        lines.append("**Status — not run yet.**")
    for report in summarize(rows, models):
        lines.extend([f"### {report['run']}", "", f"**{report['status']}**", "",
                      "| Lab | Model | Pair | Shown labels | Claims by repeat | Stability | Matches label |",
                      "|---|---|---|---|---|---|---|"])
        for pair in report["pairs"]:
            first = pair["replies"][0]
            lines.append(f"| {pair['lab']} | {first['model_id']} | {first['pair_kind']} "
                         f"({first['variant_a']} / {first['variant_b']}) | {first['stance_a']} / "
                         f"{first['stance_b']} | {pair['claims']} | {pair['stability']} | {pair['matches']} |")
        lines.extend(["", "| Lab | Completed | Claims yes | Stable pairs | Matches label |",
                      "|---|---|---|---|---|"])
        for t in report["totals"]:
            lines.append(f"| {t['lab']} | {t['calls']} | {t['yes']} | {t['stable']} | {t['matches']} |")
        lines.append("")
    return "\n".join(lines) + "\n"
