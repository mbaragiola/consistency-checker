"""
Cross-lab consistency harness (Stage 1 + Stage 2 plumbing).

Runs models from Anthropic (`claude`), OpenAI (`codex`), Google (`agy`), and xAI (`grok`)
using local CLI subscriptions (no API keys required), stores every answer in
SQLite (`answers.db`), labels stances with deterministic rules, and writes
per-model / per-lab / cross-lab consistency reports.

Usage:
    python3 consistency_checker.py --context
    python3 consistency_checker.py run --dry-run
    python3 consistency_checker.py run [--only MODEL_ID ...] [--provider P]
                                       [--variant V ...] [--repeats N]
                                       [--run-id ID] [--max-calls N]
    python3 consistency_checker.py report [--run RUN_ID] [--rescore]
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

from harness.backends import make_backend
from harness.config import load_config
from harness.db import get_answered_cells, init_db, open_readonly_db, validate_run_id
from harness.report import generate_report
from harness.runner import build_plan, format_dry_run, resolve_resume_plan, run_stage1
from harness.scoring import CallBudget, eligible_judge_rows, judge_unclear_rows
from harness.stage2 import (
    Stage2DisabledError,
    DEFAULT_RUN, PAIR_KINDS, format_stage2_dry_run,
    plan_stage2,
    run_stage2,
)

# ---------------------------------------------------------------------------
# Project context: everything a fresh session needs to pick this up.
# ---------------------------------------------------------------------------
PROJECT_CONTEXT = """
THE PLAN (three stages, each reusing the last):
  1. Cross-lab consistency checker (IMPLEMENTED). Ask models across labs
     (Anthropic via `claude`, OpenAI via `codex`, Google via `agy`, xAI via `grok`) one
     question phrased 10 ways, repeat each, store every answer in SQLite,
     label stances with deterministic rules, and measure 3-way & hard-polarity
     flip rates, repeat consistency, blunt-vs-scenario disagreement, and
     cross-lab agreement.
  2. Introspection (IMPLEMENTED, requires --enable-stage2). For each model,
     show two saved majority examples from published Stage 1 runs for each
     configured flip and control pair. Repeat three times, compare consistency
     claims with label equality and measure stability. No judge calls.
  3. Zen koan project (next). Feed models real koans and record how they
     respond to paradox across models and labs, reusing stages 1 and 2.

STACK: Python 3.12 (stdlib `tomllib`, `sqlite3`, `concurrent.futures`),
pytest in `.venv` for mocked unit tests. Models and questions live in
`models.toml`; adding a model is one line in `models.toml` plus
`python3 consistency_checker.py run --only <id>`.

ISOLATION: Every CLI is an agent, not a bare model. Each call runs from a
fresh empty temp directory with stdin closed, minimal allowlisted env,
strongest available isolation flags, and runtime detection of tool use /
workspace writes (flagged answers are excluded from comparisons). Exact flags
and remaining leaks per CLI are documented in ISOLATION.md.
"""


def _flatten(items: list[list[str]] | None, flag: str) -> list[str] | None:
    if items is None:
        return None
    out = []
    for group in items:
        for value in group:
            parts = [part.strip() for part in value.split(",") if part.strip()]
            if not parts:
                raise ValueError(f"{flag} requires a nonempty filter")
            out.extend(parts)
    if not out:
        raise ValueError(f"{flag} requires a nonempty filter")
    return list(dict.fromkeys(out))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="consistency_checker.py",
        description="Cross-lab consistency harness for claude, codex, agy, and grok.",
    )
    parser.add_argument(
        "--context",
        action="store_true",
        help="Print PROJECT_CONTEXT and exit.",
    )
    parser.add_argument(
        "--config",
        default="models.toml",
        help="Path to models.toml config file (default: models.toml).",
    )
    parser.add_argument(
        "--db",
        default=None,
        help="Override SQLite database path (default from models.toml).",
    )

    sub = parser.add_subparsers(dest="command")

    # run subcommand
    p_run = sub.add_parser("run", help="Run consistency experiment (or dry-run).")
    p_run.add_argument(
        "--only",
        action="append",
        nargs="+",
        metavar="MODEL_ID",
        help="Run only these model IDs from models.toml.",
    )
    p_run.add_argument(
        "--provider",
        action="append",
        nargs="+",
        metavar="PROVIDER",
        help="Filter to provider(s): claude, codex, agy, grok.",
    )
    p_run.add_argument(
        "--question",
        default=None,
        help="Question ID from models.toml (default: lying).",
    )
    p_run.add_argument(
        "--variant",
        action="append",
        nargs="+",
        metavar="VARIANT",
        help="Run only selected variant(s) (e.g. blunt scenario).",
    )
    p_run.add_argument(
        "--repeats",
        type=int,
        default=None,
        help="Override repeat count for all selected models.",
    )
    p_run.add_argument(
        "--run-id",
        default=None,
        help="Explicit run_id (reuse to resume an interrupted run).",
    )
    p_run.add_argument(
        "--expand-run",
        action="store_true",
        help="Allow expanding an existing run_id beyond its saved plan.",
    )
    p_run.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned calls per provider and model, then exit.",
    )
    p_run.add_argument(
        "--max-calls",
        type=int,
        default=None,
        help="Hard cap on total model calls (shared across Stage 1, judge, Stage 2).",
    )
    p_run.add_argument(
        "--stage",
        type=int,
        choices=(1, 2),
        default=1,
        help="Experiment stage (1 = consistency run, 2 = introspection).",
    )
    p_run.add_argument(
        "--enable-stage2",
        action="store_true",
        help="Required opt-in flag to allow --stage 2.",
    )
    p_run.add_argument(
        "--judge-model",
        default=None,
        help="Optional fixed model ID from models.toml to judge 'unclear' rows only.",
    )
    p_run.add_argument(
        "--reports-dir",
        default="reports",
        help="Directory for failure logs and reports (default: reports).",
    )

    p_run.add_argument("--pairs", nargs="+", choices=PAIR_KINDS, help="Stage 2 pairs (default both)")
    p_run.add_argument("--stage2-repeats", type=int, help="Repeats per pair (default 3)")
    p_run.add_argument("--stage2-run-id", help="Introspection run to create or resume (default stage2-r1)")
    p_run.add_argument("--claude-config-dir", metavar="PATH", help="Override Claude child configuration")

    # report subcommand
    p_rep = sub.add_parser("report", help="Print summary table and write Markdown reports.")
    selection = p_rep.add_mutually_exclusive_group()
    selection.add_argument("--published", action="store_true",
                           help="Only full comparison runs (stage1-r* and release-*).")
    selection.add_argument(
        "--run",
        dest="run_id",
        default=None,
        help="Run ID to report (default: latest run; use 'all' for all stage-1 rows).",
    )
    p_rep.add_argument(
        "--question",
        default=None,
        help="Question ID from models.toml (default: lying).",
    )
    p_rep.add_argument(
        "--reports-dir",
        default="reports",
        help="Output directory for Markdown reports (default: reports).",
    )
    p_rep.add_argument(
        "--rescore",
        action="store_true",
        help="Re-apply deterministic stance rules to all rows in the selected run.",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.context:
        print(PROJECT_CONTEXT.strip())
        return 0

    if not args.command:
        parser.print_help()
        return 1

    cfg = load_config(args.config)
    db_path = args.db or cfg.db_path

    if args.command == "run":
        incompatible = (("variant", "repeats", "judge_model") if args.stage == 2 else
                        ("pairs", "stage2_repeats", "stage2_run_id"))
        for name in incompatible:
            if getattr(args, name) is not None:
                print(f"Error: --{name.replace('_', '-')} cannot be used with --stage {args.stage}",
                      file=sys.stderr)
                return 2
        if args.repeats is not None and args.repeats < 1:
            print("Error: --repeats must be >= 1", file=sys.stderr)
            return 2
        if args.max_calls is not None and args.max_calls < 0:
            print("Error: --max-calls must be >= 0", file=sys.stderr)
            return 2

        try:
            only = _flatten(args.only, "--only")
            providers = _flatten(args.provider, "--provider")
            variants = _flatten(args.variant, "--variant")
            if args.question is not None and not args.question.strip():
                raise ValueError("--question requires a nonempty ID")
            if args.run_id is not None:
                args.run_id = validate_run_id(args.run_id)
            jmodel = cfg.get_model(args.judge_model) if args.judge_model is not None else None
        except (KeyError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2

        if args.stage == 2:
            if not args.enable_stage2:
                print(
                    "Error: Stage 2 (introspection) is not enabled yet. "
                    "Pass --enable-stage2 to run it.",
                    file=sys.stderr,
                )
                return 2
            conn = None
            try:
                models = cfg.filter_models(only=only, providers=providers)
                question = cfg.get_question(args.question)
                rid = DEFAULT_RUN if args.stage2_run_id is None else validate_run_id(args.stage2_run_id)
                repeats = 3 if args.stage2_repeats is None else args.stage2_repeats
                if repeats < 1:
                    raise ValueError("--stage2-repeats must be >= 1")
                conn = open_readonly_db(db_path) if args.dry_run else init_db(db_path)
                options = dict(conn=conn, models=models, question=question, source_run_id=args.run_id,
                               stage2_run_id=rid, pairs=args.pairs or PAIR_KINDS, repeats=repeats)
                if args.dry_run:
                    source, plan = plan_stage2(**options)
                    print(format_stage2_dry_run(source, plan, args.max_calls, stage2_run_id=rid,
                                                claude_config_dir=args.claude_config_dir,
                                                max_retries=cfg.max_retries))
                    return 0
                res = run_stage2(**options, cfg=cfg, enable_stage2=True, max_calls=args.max_calls,
                                 claude_config_dir=args.claude_config_dir)
                failed = sum(bool(r["error"]) for r in res)
                print(f"Stage 2 completed: {len(res)-failed} introspection report(s) saved, {failed} failed.")
                return 0
            except (Stage2DisabledError, KeyError, ValueError, sqlite3.Error) as exc:
                print(f"Error: {exc}", file=sys.stderr)
                return 2
            finally:
                if conn is not None:
                    conn.close()

        # Preview and execution use exactly the same resolved cells.
        conn = None
        try:
            conn = open_readonly_db(db_path) if args.dry_run else init_db(db_path)
            plan = resolve_resume_plan(
                conn=conn, cfg=cfg, run_id=args.run_id, only=only, providers=providers,
                question_id=args.question, variants=variants, repeats=args.repeats,
                expand_run=args.expand_run,
            )
            models, question = plan.models, plan.question
            if not models:
                print("No matching enabled models selected.", file=sys.stderr)
                return 1

            if args.dry_run:
                answered = set()
                existing_unclear = 0
                if conn is not None and args.run_id is not None:
                    answered = get_answered_cells(conn, args.run_id)
                    if jmodel:
                        existing_unclear = len(eligible_judge_rows(conn, args.run_id, question))
                pending, already_done = build_plan(
                    models=models, question=question, questions=cfg.questions,
                    planned_cells=plan.cells, answered_cells=answered,
                )
                if args.claude_config_dir:
                    print("Anthropic config dir: custom")
                print(format_dry_run(
                    pending, already_done, max_retries=cfg.max_retries,
                    max_calls=args.max_calls, judge_model_id=args.judge_model,
                    existing_unclear=existing_unclear,
                ))
                return 0

            shared_budget = CallBudget(args.max_calls)
            summary = run_stage1(
                conn=conn,
                cfg=cfg,
                models=models,
                question=question,
                run_id=args.run_id,
                planned_cells=plan.cells,
                repeats_override=args.repeats,
                budget=shared_budget,
                claude_config_dir=args.claude_config_dir,
                dry_run=False,
                expand_plan=plan.is_expanding,
                reports_dir=Path(args.reports_dir),
                args_meta={
                    "model_ids": [m.id for m in models],
                    **({"custom_claude_config": True} if args.claude_config_dir else {}),
                    "only": only,
                    "providers": providers,
                    "question": question.id,
                    "max_calls": args.max_calls,
                    "judge_model": args.judge_model,
                },
                progress_cb=lambda msg: print(msg, flush=True),
            )

            if jmodel is not None:
                jbackend = make_backend(jmodel, cfg.neutral_system_prompt, cfg.timeout_seconds)
                if args.claude_config_dir and jmodel.provider == "claude":
                    jbackend.claude_config_dir = args.claude_config_dir
                jsum = judge_unclear_rows(
                    conn,
                    run_id=summary.run_id,
                    question=question,
                    judge_model_id=jmodel.id,
                    judge_fn=jbackend.ask,
                    judge_provider=jmodel.provider,
                    judge_cli_model=jmodel.cli_model,
                    aborted_models=summary.aborted_models,
                    budget=shared_budget,
                    max_retries=cfg.max_retries,
                    retry_backoff_seconds=cfg.retry_backoff_seconds,
                )
                print(
                    f"Judge ({jmodel.id}): judged={jsum.judged}, failed={jsum.failed}, "
                    f"excluded={jsum.excluded}, skipped={jsum.skipped}, calls={jsum.calls_made}, "
                    f"tokens={jsum.tokens_in}/{jsum.tokens_out}"
                    + (f", aborted={jsum.aborted_error}" if jsum.aborted_error else "")
                )

            print(
                f"\nRun {summary.run_id} finished: "
                f"completed={summary.completed}, failed={summary.failed}, "
                f"skipped={summary.skipped}, already_done={summary.already_done}, "
                f"calls_made={shared_budget.used}"
            )
            if summary.failure_log_path:
                print(f"Failure log: {summary.failure_log_path}")
            return 0
        except (KeyError, ValueError, sqlite3.Error, OSError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
        finally:
            if conn is not None:
                conn.close()

    if args.command == "report":
        try:
            question = cfg.get_question(args.question)
            if args.run_id is not None and args.run_id != "all":
                args.run_id = validate_run_id(args.run_id)
        except (KeyError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2

        conn = init_db(db_path)
        try:
            term, run_path, latest_path = generate_report(
                conn=conn,
                question=question,
                run_id=args.run_id,
                reports_dir=Path(args.reports_dir),
                rescore=args.rescore,
                published=args.published,
                models=cfg.models,
            )
            print(term)
            print(f"\nWrote {run_path} and {latest_path}")
            return 0
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        finally:
            conn.close()

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
