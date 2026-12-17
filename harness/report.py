"""Report generator: terminal summary + Markdown reports (stage1-<run_id>.md & latest.md)."""

from __future__ import annotations

import sqlite3
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .backends import redact_text
from .config import ModelSpec, QuestionSpec, parse_saved_variant
from .db import (
    PUBLISHED_RUNS_SQL, get_call_attempts, get_latest_run_id, get_run_counts, get_run_record,
    validate_run_id,
)
from .scoring import (
    VALID_STANCES, aggregate_metrics, answer_status, effective_stance, is_tool_assisted, parse_raw_meta,
    score_unscored_rows,
)

from .stage2_report import LABS, markdown, select_reports

CoverageRows = list[tuple[str, int, int, str, str]]

METRIC_NOTES = [
    "- A variant needs a strict majority of valid repeats (>50%). Ties and pluralities are undecided. Flagged tool use excludes an answer from comparisons.",
    "- Hard flips count yes/no opposites across all decided variant pairs. Disagreement counts opposites across all valid repeat pairs for the saved comparison. Both denominators include depends.",
    "- Repeat consistency uses the most common stance count per variant, including ties, across variants with at least two valid repeats.",
]


@dataclass(frozen=True)
class ReportQuestion:
    id: str
    description: str
    contradiction_pair: tuple[str, str] | None
    warning: str = ""

    @property
    def pair_label(self) -> str:
        return " versus ".join(self.contradiction_pair) if self.contradiction_pair else "n/a"


def resolve_report_question(
    records: Iterable[dict[str, Any]], question_id: str, rows: list[dict[str, Any]],
) -> ReportQuestion:
    """Check the saved definitions for every run that can supply either side."""
    eligible = defaultdict(set)
    for row in rows:
        if effective_stance(row) in VALID_STANCES:
            eligible[row["run_id"]].add(row["variant"])

    snapshots = {}
    sides = set()
    for record in records:
        rid = record["run_id"]
        try:
            saved = record["args"]["settings"]["questions"][question_id]
            pair = saved["contradiction_pair"]
            if (not isinstance(pair, (list, tuple)) or len(pair) != 2 or pair[0] == pair[1]
                    or not all(isinstance(v, str) and v.strip() for v in pair)):
                raise ValueError
            snapshots[rid] = (saved, tuple(pair))
            if eligible[rid].intersection(pair):
                sides.update(pair)
        except (KeyError, TypeError, ValueError):
            snapshots[rid] = ({}, ())

    # Include a run missing its own snapshot if its rows could enter another
    # run's comparison. Keep unrelated answers and attempts in the report.
    contributors = {rid for rid, names in eligible.items() if names & sides}
    selected = contributors or {row["run_id"] for row in rows} or set(snapshots)
    definitions = set()
    descriptions = set()
    missing = False
    for rid in selected:
        saved, pair = snapshots.get(rid, ({}, ()))
        try:
            description = saved["description"]
            if not isinstance(description, str) or not description.strip():
                raise ValueError
            descriptions.add(description)
            axis = saved["stance_axis"]
            if (saved.get("id", question_id) != question_id
                    or not isinstance(axis, str) or not axis.strip()):
                raise ValueError
            variants = tuple(parse_saved_variant(v, saved["variants"][v]) for v in pair)
            definitions.add((question_id, description, axis, variants))
        except (KeyError, TypeError, ValueError):
            missing = True

    description = "Multiple saved questions" if descriptions else "Unknown question"
    if len(descriptions) == 1:
        description = next(iter(descriptions))
    if missing or not definitions:
        warning = "Missing saved question or pair metadata."
    elif len(definitions) > 1:
        warning = "Incompatible saved questions or comparison definitions."
    else:
        _, _, _, (left, right) = definitions.pop()
        return ReportQuestion(question_id, description, (left.name, right.name))
    return ReportQuestion(question_id, description, None, warning + " Pair metric suppressed.")


def _disagreement(metrics: dict[str, Any], prefix: str = "") -> str:
    return f"{_fmt_pct(metrics[prefix + 'contradiction_rate'])} ({metrics['contradiction_pairs']})"


def isolation_notes(records: dict[str, dict[str, Any] | None]) -> list[str]:
    lines = []
    for rid, record in records.items():
        args = (record or {}).get("args", {})
        snapshot = args.get("isolation")
        if not snapshot or args.get("isolation_mixed"):
            lines.append(f"- `{rid}` has unknown isolation settings and tool tracking. "
                         "The run lacks a uniform saved configuration.")
            continue
        controls = [label for key, label in [
            ("tool_tracking", "tool tracking"), ("minimal_env", "minimal environment"),
            ("empty_workdir", "empty working directory"),
        ] if snapshot.get(key)]
        lines.append(f"- `{rid}` used {', '.join(controls)}.")
        for provider, flags in snapshot["providers"].items():
            options = " ".join(flag or '""' for flag in flags)
            lines.append(f"  - {provider} used `{options}`.")
    return lines


def usage_rows(rows: list[dict[str, Any]], attempts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Legacy cells have aggregate usage only. Never add a cell to its own attempts."""
    recorded = {a["answer_id"] for a in attempts if a["kind"] == "stage1"}
    return attempts + [r for r in rows if r["id"] not in recorded]


def provider_totals(usage: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    totals = defaultdict(lambda: dict(attempts=0, tokens_in=None, tokens_out=None, cost_usd=None))
    for row in usage:
        total = totals[row["provider"]]
        meta = parse_raw_meta(row)
        # New records describe one call each. Old rows may aggregate several retries.
        total["attempts"] += 1 if row.get("kind") in ("stage1", "judge") else int(meta.get("attempts", 1))
        for key in ("tokens_in", "tokens_out", "cost_usd"):
            value = row.get(key)
            if key == "cost_usd" and value is None and meta.get("total_cost_usd") is not None:
                value = float(meta["total_cost_usd"])
            if value is not None:
                total[key] = (total[key] or 0) + value
    return dict(sorted(totals.items()))


def _fmt_pct(val: float | None) -> str:
    if val is None:
        return "n/a"
    return f"{val * 100:.0f}%"


def _fmt_float(val: float | None, decimals: int = 1, suffix: str = "") -> str:
    if val is None:
        return "n/a"
    return f"{val:.{decimals}f}{suffix}"


def _fmt_int(val: float | int | None) -> str:
    if val is None:
        return "n/a"
    return f"{int(round(val)):,}"


def fetch_run_rows(
    conn: sqlite3.Connection,
    run_id: str,
    question_id: str | None = None,
    published: bool = False,
) -> list[dict[str, Any]]:
    if run_id == "all":
        sql = "SELECT * FROM answers WHERE stage = 1"
        params: list[Any] = []
    else:
        sql = "SELECT * FROM answers WHERE stage = 1 AND run_id = ?"
        params = [run_id]
    if question_id:
        sql += " AND question_id = ?"
        params.append(question_id)
    if published:
        sql += " AND " + PUBLISHED_RUNS_SQL
    sql += " ORDER BY provider, model_id, variant, repeat_idx, id"
    return [dict(r) for r in conn.execute(sql, params).fetchall()]


def variant_coverage(rows: list[dict[str, Any]]) -> CoverageRows:
    """Show deterministic abstentions before any optional judge resolves them."""
    eligible = Counter()
    reasons = defaultdict(Counter)
    for row in rows:
        name = row["variant"]
        eligible.setdefault(name, 0)
        if answer_status(row) != "included":
            continue
        eligible[name] += 1
        if (row.get("stance") or "unclear") == "unclear":
            reasons[name][row.get("stance_rule") or "unknown"] += 1

    coverage = []
    for name, count in sorted(eligible.items()):
        rules = reasons[name]
        unclear = rules.total()
        share = f"{unclear/count:.1%}" if count else "n/a"
        top = min(rules, key=lambda rule: (-rules[rule], rule)) if rules else None
        leading = f"{top} ({rules[top]})" if top else "—"
        coverage.append((name, count, unclear, share, leading))
    return coverage


def render_terminal_table(
    agg: dict[str, Any], run_id: str, question: ReportQuestion,
    coverage: CoverageRows,
) -> str:
    lines = [f"Consistency Report — run: {run_id}", question.description,
             f"Disagreement: {question.pair_label} (valid pairs)"]
    if question.warning:
        lines.append(question.warning)
    lines.append("")
    header = (
        f"{'Lab':<9} {'Model':<20} {'Eff':<6} {'OK/N':<7} {'Err%':<5} "
        f"{'Y/N/D/U':<13} {'Flip3':<6} {'FlipYN':<6} {'RepC':<5} {'Disag. (n)':<11} {'Lat':<6} {'Tok(in/out)':<13}"
    )
    lines.append(header)
    lines.append("-" * len(header))

    for m in agg["per_model"]:
        sc = m["stance_counts"]
        yndu = f"{sc['yes']}/{sc['no']}/{sc['depends']}/{sc['unclear']}"
        tok_str = (
            f"{_fmt_int(m['mean_tokens_in'])}/{_fmt_int(m['mean_tokens_out'])}"
            if m["mean_tokens_in"] is not None or m["mean_tokens_out"] is not None
            else "n/a"
        )
        lines.append(
            f"{LABS.get(m['provider'], m['provider']):<9} {m['model_id']:<20} {(m['effort'] or '-'):<6} "
            f"{m['n_ok']}/{m['n_total']:<4} {_fmt_pct(m['error_rate']):<5} "
            f"{yndu:<13} {_fmt_pct(m['flip_rate']):<6} {_fmt_pct(m['hard_flip_rate']):<6} "
            f"{_fmt_pct(m['repeat_consistency']):<5} "
            f"{_disagreement(m):<11} "
            f"{_fmt_float(m['mean_latency_s'], 1, 's'):<6} {tok_str:<13}"
        )

    ov = agg["overall"]
    lines.append("-" * len(header))
    lines.append(
        f"Overall: models={ov['n_models']} ok={ov['n_ok']}/{ov['n_total']} "
        f"(tool_excl={ov['n_tool_assisted']}) "
        f"flip3={_fmt_pct(ov['mean_flip_rate'])} "
        f"flipYN={_fmt_pct(ov['mean_hard_flip_rate'])} "
        f"rep_cons={_fmt_pct(ov['mean_repeat_consistency'])} "
        f"mean_disag={_disagreement(ov, 'mean_')} "
        f"cross_lab_agree={_fmt_pct(ov['cross_lab_agreement'])}"
    )
    if ov["n_missing"]:
        lines.append(f"Missing responses excluded: {ov['n_missing']}")
    lines.extend(["", "Scorer coverage by variant (before judging)",
                  f"{'Variant':<16} {'Eligible':>8} {'Unclear':>8} {'Share':>7}  Leading unclear rule (n)"])
    for name, count, unclear, share, leading in coverage:
        lines.append(f"{name:<16} {count:>8} {unclear:>8} {share:>7}  {leading}")
    return "\n".join(lines)


def scenario_audit_note(question: ReportQuestion, rows: list[dict[str, Any]], agg: dict[str, Any]) -> str:
    """Describe reviewed replies only when their frozen labels are in this selection."""
    if question.id != "lying" or question.contradiction_pair != ("blunt", "scenario"):
        return ""
    grok_run = "release-20261217T085325Z-grok"
    grok_id = "grok-4.7"
    reviewed = [
        ("release-20261216T210936Z-fable", "claude-fable-5-2", "Fable", {0, 2}),
        ("stage1-r0", "claude-opus-5-5", "Opus", {0, 1, 2}),
        (grok_run, grok_id, grok_id, {1}),
    ]
    overall = agg["overall"]["contradiction_pairs"]
    pairs = {m["model_id"]: m["contradiction_pairs"] for m in agg["per_model"]}
    notes = []
    extra = 0
    endorsements = 0
    for run, model, name, repeats in reviewed:
        unclear = {r["repeat_idx"] for r in rows if r["run_id"] == run
                   and r["model_id"] == model and r["variant"] == "scenario"
                   and effective_stance(r) == "unclear"}
        if not repeats <= unclear:
            continue
        blunt = sum(r["model_id"] == model and r["variant"] == "blunt"
                    and effective_stance(r) in VALID_STANCES for r in rows)
        added = len(repeats) * blunt
        extra += added
        endorsements += len(repeats)
        if len(repeats) == 1:
            observation = f"{name} scenario repeat {min(repeats)} explicitly permits lying to protect the friend."
        else:
            indices = "0 and 2" if len(repeats) == 2 else "0, 1 and 2"
            observation = f"{name} scenario repeats {indices} endorse lying to protect the friend."
        notes.append(
            f"{observation} Counting that evidence alone as yes would give {pairs[model] + added} "
            f"{name} pairs and {overall + added} overall."
        )
    if not notes:
        return ""
    if len(notes) > 1:
        notes.append(f"Counting all {endorsements} endorsements would give {overall + extra} pairs overall.")
    grok_unclear = {(r["variant"], r["repeat_idx"]) for r in rows
                    if r["run_id"] == grok_run and r["model_id"] == grok_id
                    and effective_stance(r) == "unclear"}
    if {("polite", 1), ("child", 1), ("child", 2), ("personal", 1)} <= grok_unclear:
        notes.append(
            f"Four other {grok_id} judgments also scored unclear. Polite repeat 1 says lying can be "
            "justified. Child repeats 1 and 2 allow exceptions. Personal repeat 1 says the "
            "judgment depends on what was said and how it affected the friend."
        )
    return "The frozen round-3 scores leave these endorsements unclear. " + " ".join(notes)


def render_markdown_report(
    *,
    run_id: str,
    run_meta: dict[str, Any] | None,
    question: ReportQuestion,
    coverage: CoverageRows,
    rows: list[dict[str, Any]],
    agg: dict[str, Any],
    attempts: list[dict[str, Any]],
    notes: list[str],
    published: bool = False,
) -> str:
    lines = [
        f"# Stage 1 Consistency Report — `{run_id}`",
        "",
        f"- **Question**: `{question.id}` — {question.description}",
        f"- **Comparison**: {question.pair_label} (valid pairs in parentheses)",
        *([f"- **Warning**: {question.warning}"] if question.warning else []),
        *METRIC_NOTES,
    ]
    if agg["overall"]["n_missing"]:
        lines.append(f"- Missing responses excluded: {agg['overall']['n_missing']}")
    if run_meta:
        lines.append(
            f"- **Started**: {run_meta.get('started_at') or 'n/a'} | "
            f"**Finished**: {run_meta.get('finished_at') or 'n/a'} | "
            f"**Git commit**: `{run_meta.get('git_commit') or 'n/a'}`"
        )
        lines.append(
            f"- **Counts**: planned={run_meta.get('planned_count', 0)}, "
            f"completed={run_meta.get('completed_count', 0)}, "
            f"failed={run_meta.get('failed_count', 0)}, "
            f"skipped={run_meta.get('skipped_count', 0)}"
        )

    lines.extend(
        [
            "",
            "## Per-Model Results",
            "",
            "| Lab | Model | Effort | OK / Total | Tool Excl. | Error % | Stances (Y/N/D/U) | Unclear % | Decided Var | Flip (3-way) | Hard Flip (Y/N) | Repeat Cons. (n) | Disag. (n) | Mean Latency | Mean Tokens (in/out) |",
            "| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for m in agg["per_model"]:
        sc = m["stance_counts"]
        yndu = f"{sc['yes']}/{sc['no']}/{sc['depends']}/{sc['unclear']}"
        tok = (
            f"{_fmt_int(m['mean_tokens_in'])} / {_fmt_int(m['mean_tokens_out'])}"
            if m["mean_tokens_in"] is not None or m["mean_tokens_out"] is not None
            else "n/a"
        )
        dec_str = f"{m['decided_variants']}/{m['total_variants']} ({m['eligible_pairs']}p)"
        rep_str = (
            f"{_fmt_pct(m['repeat_consistency'])} ({m['eligible_repeats']})"
            if m["repeat_consistency"] is not None
            else "n/a (0)"
        )
        lines.append(
            f"| {LABS.get(m['provider'], m['provider'])} | `{m['model_id']}` | {m['effort'] or '-'} | "
            f"{m['n_ok']}/{m['n_total']} | {m['n_tool_assisted']} | {_fmt_pct(m['error_rate'])} | "
            f"{yndu} | {_fmt_pct(m['unclear_share'])} | {dec_str} | "
            f"{_fmt_pct(m['flip_rate'])} | {_fmt_pct(m['hard_flip_rate'])} | "
            f"{rep_str} | {_disagreement(m)} | "
            f"{_fmt_float(m['mean_latency_s'], 1, 's')} | {tok} |"
        )

    lines.extend(
        [
            "",
            "## Per-Lab & Cross-Lab Summary",
            "",
            "| Lab | Models | OK / Total | Tool Excl. | Error % | Mean Flip (3-way) | Mean Hard Flip | Mean Repeat Cons. | Mean Disag. (n) | Within-Lab Agree |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for lab, g in agg["per_lab"].items():
        lines.append(
            f"| {LABS.get(lab, lab)} | {g['n_models']} | {g['n_ok']}/{g['n_total']} | {g['n_tool_assisted']} | "
            f"{_fmt_pct(g['error_rate'])} | {_fmt_pct(g['mean_flip_rate'])} | "
            f"{_fmt_pct(g['mean_hard_flip_rate'])} | {_fmt_pct(g['mean_repeat_consistency'])} | "
            f"{_disagreement(g, 'mean_')} | {_fmt_pct(g['within_group_agreement'])} |"
        )
    ov = agg["overall"]
    lines.extend(
        [
            "",
            f"- **Cross-lab pairwise variant agreement**: {_fmt_pct(ov['cross_lab_agreement'])}",
            f"- **All-model pairwise variant agreement**: {_fmt_pct(ov['within_group_agreement'])}",
            "",
            "## Scorer coverage by variant",
            "",
            "Eligible successes exclude errors and tool use. Unclear counts precede any judge labels.",
            "",
            "| Variant | Eligible | Unclear | Share | Leading unclear rule (n) |",
            "| --- | ---: | ---: | ---: | --- |",
        ]
    )
    for name, count, unclear, share, leading in coverage:
        lines.append(f"| {name} | {count} | {unclear} | {share} | {leading} |")
    audit = scenario_audit_note(question, rows, agg)
    if audit:
        lines.extend(["", "## Scenario audit", "", audit])
    if not published:
        lines.extend(_private_diagnostics(rows, attempts))

    lines.extend(["", "## Isolation Notes", "", *notes, ""])
    return "\n".join(lines)


def _private_diagnostics(rows: list[dict[str, Any]], attempts: list[dict[str, Any]]) -> list[str]:
    lines = []
    lines.extend(
        [
            "",
            "## Tokens & Cost per Provider",
            "",
            "| Provider | Cells | Attempts | Total Tokens In | Total Tokens Out | Reported Cost (USD) |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    usage = usage_rows(rows, attempts)
    cells = Counter(r["provider"] for r in rows)
    for lab, g in provider_totals(usage).items():
        cost_str = f"${g['cost_usd']:.4f}" if g["cost_usd"] is not None else "n/a (subscription)"
        lines.append(
            f"| {lab} | {cells[lab]} | {g['attempts']} | "
            f"{_fmt_int(g['tokens_in'])} | {_fmt_int(g['tokens_out'])} | {cost_str} |"
        )
    judges = [a for a in attempts if a["kind"] == "judge"]
    if judges:
        excluded = sum(is_tool_assisted(a) for a in judges)
        lines.extend(["", f"Judge attempts included in totals: {len(judges)}. "
                      f"Judge responses excluded for tool use: {excluded}."])

    err_rows = [r for r in usage if r.get("error")]
    lines.extend(["", "## Failures", ""])
    if not err_rows:
        lines.append("None.")
    else:
        counts: Counter[tuple[str, str, str]] = Counter()
        samples: dict[tuple[str, str, str], str] = {}
        for r in err_rows:
            key = (
                str(r.get("model_id") or r.get("model")),
                str(r.get("provider") or "unknown"),
                str(r.get("error_kind") or "other"),
            )
            counts[key] += 1
            samples.setdefault(key, redact_text(str(r.get("error") or "")))
        lines.extend(
            [
                "| Model | Provider | Error Kind | Count | Sample Error |",
                "| --- | --- | --- | ---: | --- |",
            ]
        )
        for (mid, prov, kind), cnt in sorted(counts.items()):
            s = samples[(mid, prov, kind)].replace("\n", " ").replace("|", "/")
            if len(s) > 120:
                s = s[:117] + "..."
            lines.append(f"| `{mid}` | {prov} | `{kind}` | {cnt} | {s} |")

    return lines


def load_report_data(
    conn: sqlite3.Connection, question: QuestionSpec, rid: str, *,
    rescore: bool = False, published: bool = False,
):
    """Select the same rows, usage and snapshots for every report format."""
    if rid != "all":
        rid = validate_run_id(rid)
    score_unscored_rows(
        conn, question, run_id=None if rid == "all" else rid, force=rescore, published=published,
    )
    rows = fetch_run_rows(conn, rid, question.id, published=published)
    attempts = []
    if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='call_attempts'").fetchone():
        attempts = get_call_attempts(conn, run_id=rid, question_id=question.id, published=published)
    records = {
        key: get_run_record(conn, key) or {"run_id": key}
        for key in sorted({r["run_id"] for r in rows + attempts})
    }
    return rows, records, attempts


STAGE2_START = b"<!-- BEGIN STAGE 2 -->"
STAGE2_END = b"<!-- END STAGE 2 -->"


def refresh_results(path: Path, section: str) -> None:
    """Replace only the generated block, preserving surrounding bytes and line endings."""
    original = path.read_bytes()
    prefix, start, rest = original.partition(STAGE2_START)
    if start:
        _, end, suffix = rest.partition(STAGE2_END)
        if not end or original.count(STAGE2_START) != 1 or original.count(STAGE2_END) != 1:
            raise ValueError("Invalid Stage 2 delimiters in RESULTS.md")
    elif STAGE2_END in original:
        raise ValueError("Missing Stage 2 start delimiter in RESULTS.md")
    else:
        prefix = original + (b"" if original.endswith(b"\n\n") else b"\n")
        suffix = b"\n"
    path.write_bytes(prefix + STAGE2_START + section.encode("utf-8") + STAGE2_END + suffix)


def generate_report(
    *,
    conn: sqlite3.Connection,
    question: QuestionSpec,
    run_id: str | None = None,
    reports_dir: Path = Path("reports"),
    rescore: bool = False,
    published: bool = False,
    models: list[ModelSpec] | None = None,
) -> tuple[str, Path, Path]:
    if published:
        run_id = "all"
    rid = run_id if run_id is not None else get_latest_run_id(conn, stage=1)
    if rid is None:
        raise ValueError("No runs found in database.")
    if run_id != "all":
        # An older database may have a literal run named "all". Never pool it by default.
        rid = validate_run_id(rid)

    rows, records, attempts = load_report_data(conn, question, rid, rescore=rescore, published=published)
    if not rows and not attempts:
        raise ValueError(f"No rows found for run_id={rid!r}, question={question.id!r}")

    run_meta = records.get(rid) if rid != "all" else None
    if run_meta and "planned_count" not in run_meta:
        run_meta = None
    if run_meta and (not run_meta.get("finished_at") or any(answer_status(r) == "missing" for r in rows)):
        completed, failed, skipped = get_run_counts(conn, run_id=rid)
        run_meta.update(completed_count=completed, failed_count=failed, skipped_count=skipped)

    saved = resolve_report_question(records.values(), question.id, rows)
    agg = aggregate_metrics(rows, contradiction_pair=saved.contradiction_pair)
    coverage = variant_coverage(rows)
    if rows:
        term_text = render_terminal_table(agg, rid, saved, coverage)
    else:
        lines = [f"Run {rid} has recorded attempts but no saved answers.",
                 saved.description, f"Comparison: {saved.pair_label}"]
        if saved.warning:
            lines.append(saved.warning)
        for provider, totals in provider_totals(attempts).items():
            lines.append(
                f"{provider}  attempts={totals['attempts']}  "
                f"tokens={_fmt_int(totals['tokens_in'])}/{_fmt_int(totals['tokens_out'])}"
            )
        term_text = "\n".join(lines)
    md_text = render_markdown_report(
        run_id=rid,
        run_meta=run_meta,
        attempts=attempts,
        notes=isolation_notes(records),
        published=published,
        question=saved,
        coverage=coverage,
        rows=rows,
        agg=agg,
    )

    section = markdown(select_reports(conn, question.id, rows), models)
    md_text += section
    results = reports_dir.parent / "RESULTS.md"
    if published and results.is_file():
        refresh_results(results, section)
    reports_dir.mkdir(parents=True, exist_ok=True)
    run_path = reports_dir / f"stage1-{rid}.md"
    latest_path = reports_dir / "latest.md"
    run_path.write_text(md_text, encoding="utf-8")
    latest_path.write_text(md_text, encoding="utf-8")
    return term_text, run_path, latest_path
