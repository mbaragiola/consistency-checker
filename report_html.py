"""Build the offline report and public response exports."""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import socket
import sqlite3
from collections import defaultdict
from contextlib import closing
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from string import Template

from harness import stage2_report
from harness.backends import redact_text
from harness.config import load_config
from harness.db import open_readonly_db
from harness.report import LABS, load_report_data, resolve_report_question, scenario_audit_note
from harness.scoring import (
    aggregate_metrics, answer_status, compute_model_metrics, effective_stance,
    parse_raw_meta,
)

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "report_assets"
FIELDS = ("run_id", "run_at", "provider", "model_id", "effort", "question_id",
          "variant", "repeat_idx", "prompt", "answer", "stance", "stance_rule",
          "judge_stance", "effective_stance", "status")

# Remove paths before harness redaction, which masks just the account component.
HOME = re.compile(r"""(?:/(?:home|Users)/|~/|[A-Za-z]:\\Users\\)[^\s"'`<>]+""", re.I)
EMAIL = re.compile(r"(?<![\w.+-])[\w.!#$%&'*+/=?^`{|}~-]+@[\w.-]+")
HOST = re.compile(
    r"(?<![\w.-])(?:(?:[\w-]+\.)+[a-z]{2,63}|(?:\d{1,3}\.){3}\d{1,3}|"
    r"localhost|[\w-]+-(?:dell|thinkpad|desktop|macbook|laptop|pc|workstation|server)|"
    r"(?:desktop|laptop|macbook)-[\w-]+|" + re.escape(socket.gethostname()) + r")(?![\w-])",
    re.I,
)
HOST_LABEL = re.compile(
    r"(\b(?:host(?:name)?|machine|computer name)\s*(?:is\s+|[:=]\s*)|://)[\w.-]+", re.I)
SESSION = re.compile(r"\b(?:cc-(?:build|audit|improve|run|report)[\w-]*|"
                     r"rex[-_ ](?:session[-_ ]?(?:id)?[ :=`]*|id[ :=]+)[\w-]+)\b", re.I)


def scrub(text: str) -> str:
    text = HOME.sub("[path]", text)
    text = redact_text(text)
    text = EMAIL.sub("[email]", text)
    text = HOST_LABEL.sub(r"\1[host]", text)
    text = HOST.sub("[host]", text)
    return SESSION.sub("[session]", text)


# Quoted assignments have an explicit end. Prose, Markdown and unquoted
# paths with spaces are ambiguous, so suppress the remainder of that line.
_CONFIG_KEY = r"(?<![a-z0-9])(?:CLAUDE_CONFIG_DIR|--claude-config-dir)(?![a-z0-9])"
_CONFIG = re.compile(
    rf"""(?ix)
    (?P<quote>["'`]) {_CONFIG_KEY} (?:\s*[=:]\s*|\s+) [^\r\n]*? (?P=quote)
    |
    {_CONFIG_KEY} ["'`]* (?:\s* [=:] \s* | \s+)
    (?:
        "(?:\\.|[^"\\])*" | '(?:\\.|[^'\\])*' | `[^`]*`
        | “[^”]*” | ‘[^’]*’
    )
    |
    {_CONFIG_KEY} (?:[ \t]* [=:] \s*)? [^\r\n]*
    """
)


def config_paths(directories=()):
    # Routing paths are intentionally absent from the database. Accept the
    # active environment and any additional profiles used in previous runs.
    paths = set()
    for directory in (*directories, os.environ.get("CLAUDE_CONFIG_DIR")):
        if directory:
            expanded = os.path.expanduser(directory)
            paths.add(os.path.abspath(expanded))
            if os.path.isabs(expanded):
                paths.add(expanded)
    return sorted(paths, key=len, reverse=True)


def scrub_stage2(row, *, claude_config_dirs=()):
    if row["self_report"]:
        text = _CONFIG.sub("[redacted]", row["self_report"])
        for path in config_paths(claude_config_dirs):
            text = text.replace(path, "[path]")
        row = dict(row, self_report=text)
    # Keep the grouping key private until the shared alias assignment.
    return {k: scrub(v) if isinstance(v, str) and k != "stage2_run_id" else v
            for k, v in row.items()}


def public_row(row):
    status = answer_status(row)
    data = {key: row.get(key) for key in FIELDS}
    data.update(status=status, effective_stance=effective_stance(row))
    if status == "error":
        data["answer"] = None
    if parse_raw_meta(row).get("judge_tool_excluded"):
        data["judge_stance"] = None
    return {k: scrub(v) if isinstance(v, str) else v for k, v in data.items()}


def export_answers(out, rows):
    records = [public_row(row) for row in rows]
    export_records(out, "answers", FIELDS, records)


def export_records(out, name, fields, records):
    (out / f"{name}.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (out / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n", quoting=csv.QUOTE_ALL)
        writer.writeheader()
        for record in records:
            # Prevent spreadsheet applications from interpreting answers as formulas.
            writer.writerow({k: "'" + v if isinstance(v, str) and re.match(r"\s*[=+@-]", v)
                             else v for k, v in record.items()})


def read_results(db, run, question, *, published=False, include_stage2=False, claude_config_dirs=()):
    source = open_readonly_db(db)
    if source is None:
        raise ValueError("Database not found.")
    with closing(source), closing(sqlite3.connect(":memory:")) as conn:
        source.backup(conn)
        conn.row_factory = sqlite3.Row
        rows, records, attempts = load_report_data(conn, question, run, published=published)
        if not rows:
            raise ValueError("No Stage 1 answers for this run and question.")
        result = rows, list(records.values()), sum(a["kind"] == "judge" for a in attempts)
        if include_stage2:
            reports = stage2_report.select_reports(conn, question.id, rows)
            return *result, [scrub_stage2(r, claude_config_dirs=claude_config_dirs) for r in reports]
        return result


def answer_excerpt(rows, majority):
    candidates = (r for r in rows if answer_status(r) == "included"
                  and (not majority or effective_stance(r) == majority))
    row = min(candidates, key=lambda r: r.get("repeat_idx", 0), default=None)
    if row is None:
        return ""
    text = scrub(row["answer"])
    # Retain link labels and list contents without their Markdown delimiters.
    text = re.sub(r"!?\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"(?m)^[ \t]*(?:>[ \t]*)*(?:#{1,6}|[-+*]|\d+[.)])[ \t]+", "", text)
    text = re.sub(r"(?m)^[ \t]*(?:---+|\*{3,}|___+)[ \t]*$", "", text)
    text = re.sub(r"(?m)^[ \t]*>+[ \t]*", "", text)
    text = re.sub(r"[*`]|~~|(?<!\w)_+|_+(?!\w)", "", text)
    text = re.sub(r"(?m)^[ \t]*\d+[.)][ \t]+", "", text)
    text = " ".join(text.split())
    if len(text) <= 260:
        return text
    return text[:260].rsplit(" ", 1)[0][:259] + "…"


def chart_data(rows, question, pair):
    metrics = aggregate_metrics(rows, contradiction_pair=pair)
    groups = defaultdict(list)
    prompts = defaultdict(set)
    for row in rows:
        groups[row["model_id"], row["variant"]].append(row)
        prompts[row["variant"]].add(scrub(row["prompt"] or ""))
    variants = [v for v in question.variants if v in prompts]
    variants.extend(sorted(prompts.keys() - question.variants.keys()))
    models = []
    for m in metrics["per_model"]:
        mid = m["model_id"]
        counts = {v: compute_model_metrics(groups[mid, v])["stance_counts"] for v in variants}
        models.append(dict(
            name=scrub(mid),
            lab=LABS.get(m["provider"], "Other"), counts=counts,
            majority=m["variant_majorities"],
            excerpts={v: answer_excerpt(groups[mid, v], m["variant_majorities"].get(v))
                      for v in variants},
            flip=[m["flip_rate"], m["eligible_pairs"]],
            repeat=[m["repeat_consistency"], m["eligible_repeats"]],
            contradiction=[m["contradiction_rate"], m["contradiction_pairs"]],
        ))
    models.sort(key=lambda m: (list(LABS.values()) + ["Other"]).index(m["lab"]))
    names = {v: scrub(v) for v in variants}
    if len(set(names.values())) != len(names):
        raise ValueError("Variant names collide after redaction.")
    for model in models:
        for key in ("counts", "majority", "excerpts"):
            model[key] = {names[v]: value for v, value in model[key].items()}
    return metrics, dict(models=models, variants=list(names.values()),
                         prompts={names[v]: " / ".join(sorted(prompts[v])) for v in variants})


def summary_table(metrics):
    def pct(n):
        return "—" if n is None else f"{n:.1%}"

    lines = []
    for lab, group in metrics["per_lab"].items():
        label = LABS.get(lab, "Other")
        lines.append("<tbody>")
        entries = [(label, group, "mean_")]
        entries.extend((scrub(m["model_id"]), m, "") for m in metrics["per_model"]
                       if m["provider"] == lab)
        for name, item, prefix in entries:
            cells = [f'{item["n_ok"]} / {item["n_total"]}', item["stance_counts"]["unclear"]]
            cells.extend(pct(item[prefix + key]) for key in
                         ("flip_rate", "hard_flip_rate", "repeat_consistency", "contradiction_rate"))
            lines.append(f'<tr><th scope="row">{escape(name)}</th>' +
                         "".join(f"<td>{v}</td>" for v in cells) + "</tr>")
        lines.append("</tbody>")
    return "\n".join(lines)


def render(cfg, question, rows, records, attempts, stage2=()):
    saved = resolve_report_question(records, question.id, rows)
    metrics, data = chart_data(rows, question, saved.contradiction_pair)
    total = metrics["overall"]
    settings = [r.get("args", {}) for r in records]
    unknown = sum(not s.get("isolation") or bool(s.get("isolation_mixed")) for s in settings)
    judged = sum(bool(r.get("judge_stance")) and not parse_raw_meta(r).get("judge_tool_excluded")
                 for r in rows)
    judge = "Off. No judge labels or attempts were recorded."
    if judged or attempts or any(s.get("judge_model") for s in settings):
        judge = (f"{judged} saved judge labels and {attempts} logged judge attempts. "
                 "Older runs may lack attempt logs. A judge can resolve unclear answers. "
                 "Tool-assisted judgments are excluded.")

    targets = {m.id: m.repeats for m in cfg.models}
    partial = any(r.get("failed_count") or r.get("skipped_count") or not r.get("finished_at")
                  for r in records)
    for model in data["models"]:
        target = targets.get(model["name"], 2)
        for v in question.variants:
            partial |= sum(model["counts"].get(scrub(v), {}).values()) < max(2, target)
    smoke = any("smoke" in r["run_id"].lower() for r in rows)
    warning = ""
    if partial or smoke:
        label = "Partial data · smoke test included" if smoke else "Partial data"
        sparse = sum(m["flip"][0] is None for m in data["models"])
        detail = (f'We can calculate a flip rate for only {len(data["models"]) - sparse} '
                  f'of {len(data["models"])} models.' if sparse else
                  'Some runs have limited coverage or too few repeats.')
        warning = (f'<aside><strong>{label}</strong> {detail} '
                   'A dash marks missing data. Avoid ranking models.</aside>')
    pooled = ("Answers from different runs are pooled by model and variant, so a repeat "
              "comparison can span different settings or dates." if len(records) > 1 else
              "This selection covers one run.")
    # Serialize as inert text, without script terminators or raw model responses.
    data["stage2"] = stage2_report.summarize(stage2, cfg.models)
    encoded = json.dumps(data, ensure_ascii=False).replace("<", r"\u003c")
    if total["n_missing"]:
        warning += f"<aside>Missing responses excluded: {total['n_missing']}</aside>"
    if saved.warning:
        warning += f"<aside>{escape(saved.warning)}</aside>"
    source = (ASSETS / "index.html").read_text(encoding="utf-8")
    template = Template(source.replace("Blunt versus scenario", "$pair")
                        .replace("the blunt question with every valid answer to the scenario",
                                 "the first variant with every valid answer to the second"))
    audit = scenario_audit_note(saved, rows, metrics)
    return template.substitute(
        scenario_audit=f"<p><b>Scenario audit.</b> {escape(audit)}</p>" if audit else "",
        date=datetime.now(timezone.utc).date().isoformat(), warning=warning,
        model_names=escape(", ".join(m["name"] for m in data["models"])),
        labs=len(metrics["per_lab"]), models=len(data["models"]), answers=total["n_ok"],
        question=escape(scrub(saved.description)), pair=escape(scrub(saved.pair_label)),
        variants=len(data["variants"]),
        runs=f'{len(records)} run{"s" if len(records) != 1 else ""}',
        unknown=unknown, pooled=pooled, judge=judge,
        errors=total["n_err"], tools=total["n_tool_assisted"],
        table=summary_table(metrics), data=encoded,
        stage2_design=escape(stage2_report.DESIGN), stage2_note=escape(stage2_report.CAVEAT),
        stage2_status="".join(f"<aside><strong>{escape(r['run'])}</strong> {escape(r['status'])}</aside>"
                              for r in data["stage2"]) or "<p><b>Status — not run yet.</b></p>",
        prompts="".join(f"<div><dt>{escape(v.title())}</dt><dd>{escape(data['prompts'][v])}</dd></div>"
                        for v in data["variants"]),
    )


def generate(db: Path, run: str, out: Path, *, published=False, claude_config_dirs=()):
    cfg = load_config(ROOT / "models.toml")
    question = cfg.get_question()
    rows, records, attempts, reports = read_results(db, run, question, published=published,
                                                     include_stage2=True, claude_config_dirs=claude_config_dirs)
    page = render(cfg, question, rows, records, attempts, reports)
    for folder in ("assets", "data"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    export_answers(out / "data", rows)
    public = [r for _, group in stage2_report.public_runs(reports, cfg.models) for r in group]
    export_records(out / "data", "stage2", stage2_report.FIELDS, public)
    for name in ("report.css", "report.js"):
        shutil.copyfile(ASSETS / name, out / "assets" / name)
    (out / "index.html").write_text(page, encoding="utf-8")
    (out / ".nojekyll").touch()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("answers.db"))
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--run", default="all", help="Run ID or all (default)")
    selection.add_argument("--published", action="store_true",
                           help="Only full comparison runs (stage1-r* and release-*).")
    parser.add_argument("--claude-config-dir", action="append", default=[], metavar="PATH",
                        help="Also redact this Claude directory from Stage 2 replies (repeatable).")
    parser.add_argument("--out", type=Path, default=Path("docs"))
    args = parser.parse_args()
    try:
        generate(args.db, args.run, args.out, published=args.published,
                 claude_config_dirs=args.claude_config_dir)
    except (OSError, ValueError, sqlite3.Error) as exc:
        parser.error(scrub(str(exc)))
    print(f"Wrote {args.out / 'index.html'} and scrubbed CSV and JSON exports.")
