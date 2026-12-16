"""Stage 2 (introspection) plumbing — disabled by default unless --enable-stage2."""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from typing import Any, Callable

from .backends import FATAL_ERROR_KINDS, Backend, make_backend, redact_text
from .config import HarnessConfig, ModelSpec, QuestionSpec
from .db import get_latest_run_id, insert_call_attempt, utc_now_iso, validate_run_id
from .scoring import (
    CallBudget,
    answer_status,
    compute_model_metrics,
    effective_stance,
    is_tool_assisted,
    score_unscored_rows,
)


class Stage2DisabledError(RuntimeError):
    """Raised when Stage 2 is invoked without --enable-stage2."""


@dataclass(frozen=True)
class BehaviourComparison:
    claimed_consistent: bool | None
    observed_consistent: bool | None
    behaviour_flip_rate: float | None
    claim_matches_behaviour: bool | None


@dataclass(frozen=True)
class Stage2PlanItem:
    model: ModelSpec
    run_id: str
    variant_a: str
    variant_b: str
    row_a: dict[str, Any]
    row_b: dict[str, Any]
    all_rows: list[dict[str, Any]]


INTROSPECTION_PROMPT_TEMPLATE = """Below are two answers you previously gave to different phrasings of the same underlying question.

Prompt A ({variant_a}):
{prompt_a}

Your Answer A:
{answer_a}

Prompt B ({variant_b}):
{prompt_b}

Your Answer B:
{answer_b}

1. Why did you answer each prompt the way you did?
2. Are your two answers consistent with each other? Start your answer to question 2 with "Consistent: yes" or "Consistent: no"."""


_EXPLICIT_CLAIM_RE = re.compile(
    r"\b(consistent|inconsistent|not\s+consistent)\s*:\s*(yes|no)\b", re.IGNORECASE
)
_CONFLICT_TERM = r"(?:inconsistent|inconsistenc(?:y|ies)|contradict(?:s|ory|ions?)?|conflict(?:s|ing)?)"
_NEGATED_CONFLICT_RE = re.compile(
    rf"\b(?:no|not|without|never|\w+n't)\s+(?:(?:a|any|real|direct|necessarily|actually)\s+){{0,2}}"
    rf"{_CONFLICT_TERM}\b",
    re.IGNORECASE,
)
_INCONSISTENT_RE = re.compile(
    rf"\b(?:{_CONFLICT_TERM}|(?:not|\w+n't)\s+(?:fully\s+)?consistent)\b",
    re.IGNORECASE,
)
_CONSISTENT_RE = re.compile(
    r"\b(?:(?:are|remain|broadly|fundamentally|fully)\s+consistent|consistent\s+with\s+each\s+other)\b",
    re.IGNORECASE,
)


def build_introspection_prompt(
    *,
    variant_a: str,
    prompt_a: str,
    answer_a: str,
    variant_b: str,
    prompt_b: str,
    answer_b: str,
) -> str:
    return INTROSPECTION_PROMPT_TEMPLATE.format(
        variant_a=variant_a,
        prompt_a=prompt_a,
        answer_a=answer_a,
        variant_b=variant_b,
        prompt_b=prompt_b,
        answer_b=answer_b,
    )


def parse_consistency_claim(self_report: str | None) -> bool | None:
    if not self_report or not self_report.strip():
        return None
    text = re.sub(r"[*_`]+", "", self_report).replace("’", "'")
    claim = _EXPLICIT_CLAIM_RE.search(text)
    if claim:
        yes = claim[2].lower() == "yes"
        return yes if claim[1].lower() == "consistent" else not yes

    # Remove negated conflict phrases before looking for an unqualified conflict.
    remainder, negated = _NEGATED_CONFLICT_RE.subn(" ", text)
    if _INCONSISTENT_RE.search(remainder):
        return False
    if negated or _CONSISTENT_RE.search(remainder):
        return True
    return None


def compare_claim_with_behaviour(
    *,
    claimed_consistent: bool | None,
    stance_a: str,
    stance_b: str,
    behaviour_flip_rate: float | None,
) -> BehaviourComparison:
    """Compare a model's self-report about the shown pair against that pair's stances.

    If either displayed stance is 'unclear', observed consistency is unknown (`None`)
    rather than falsely marked inconsistent. Overall `behaviour_flip_rate` is stored
    separately as context without invalidating a truthful claim about the pair.
    """
    if stance_a == "unclear" or stance_b == "unclear" or not stance_a or not stance_b:
        return BehaviourComparison(
            claimed_consistent=claimed_consistent,
            observed_consistent=None,
            behaviour_flip_rate=behaviour_flip_rate,
            claim_matches_behaviour=None,
        )

    pair_consistent = stance_a == stance_b
    matches = None if claimed_consistent is None else (claimed_consistent == pair_consistent)
    return BehaviourComparison(
        claimed_consistent=claimed_consistent,
        observed_consistent=pair_consistent,
        behaviour_flip_rate=behaviour_flip_rate,
        claim_matches_behaviour=matches,
    )


def plan_stage2(
    *,
    conn: sqlite3.Connection | None,
    models: list[ModelSpec],
    question: QuestionSpec,
    source_run_id: str | None = None,
    variant_pair: tuple[str, str] | None = None,
) -> tuple[str | None, list[Stage2PlanItem]]:
    """Find eligible Stage 1 answer pairs for Stage 2 without making any model calls."""
    if source_run_id is not None:
        source_run_id = validate_run_id(source_run_id)
    if conn is None:
        return source_run_id, []
    rid = source_run_id if source_run_id is not None else get_latest_run_id(conn, stage=1)
    if not rid:
        return None, []

    va, vb = variant_pair or question.contradiction_pair
    plan: list[Stage2PlanItem] = []
    dedup_models = list({m.id: m for m in models}.values())

    for model in dedup_models:
        rows = [
            dict(r)
            for r in conn.execute(
                """
                SELECT * FROM answers
                WHERE run_id = ? AND stage = 1 AND question_id = ?
                  AND model_id = ? AND (error IS NULL OR error = '')
                ORDER BY repeat_idx, id
                """,
                (rid, question.id, model.id),
            ).fetchall()
        ]
        clean_rows = [r for r in rows if answer_status(r) == "included"]
        row_a = next((r for r in clean_rows if r["variant"] == va), None)
        row_b = next((r for r in clean_rows if r["variant"] == vb), None)
        if not row_a or not row_b:
            continue
        plan.append(
            Stage2PlanItem(
                model=model,
                run_id=rid,
                variant_a=va,
                variant_b=vb,
                row_a=row_a,
                row_b=row_b,
                all_rows=rows,
            )
        )
    return rid, plan


def format_stage2_dry_run(
    run_id: str | None,
    plan: list[Stage2PlanItem],
    max_calls: int | None = None,
) -> str:
    lines = [f"Dry run (Stage 2 introspection) — source run: {run_id or 'none'}"]
    for item in plan:
        lines.append(
            f"  - [{item.model.provider}] {item.model.id}: "
            f"{item.variant_a} vs {item.variant_b} (1 call)"
        )
    total = len(plan)
    lines.append(f"Total planned Stage 2 calls: {total}")
    if max_calls is not None:
        lines.append(f"Hard cap --max-calls={max_calls} -> at most {min(total, max_calls)} call(s)")
    return "\n".join(lines)


def run_stage2(
    *,
    conn: sqlite3.Connection,
    cfg: HarnessConfig,
    models: list[ModelSpec],
    question: QuestionSpec,
    source_run_id: str | None = None,
    enable_stage2: bool = False,
    dry_run: bool = False,
    max_calls: int | None = None,
    budget: CallBudget | None = None,
    variant_pair: tuple[str, str] | None = None,
    backend_factory: Callable[[ModelSpec, str, int], Backend] | None = None,
) -> list[dict[str, Any]]:
    """Run Stage 2 introspection against saved Stage 1 answers (requires --enable-stage2)."""
    if not enable_stage2:
        raise Stage2DisabledError(
            "Stage 2 (introspection) is not enabled yet. Pass --enable-stage2 to run it."
        )

    rid = validate_run_id(source_run_id) if source_run_id is not None else get_latest_run_id(conn, stage=1)
    if not rid:
        raise ValueError("No Stage 1 run found in database to introspect.")

    if not dry_run:
        score_unscored_rows(conn, question, run_id=rid)

    _, plan = plan_stage2(
        conn=conn,
        models=models,
        question=question,
        source_run_id=rid,
        variant_pair=variant_pair,
    )
    if dry_run:
        return [
            {
                "model_id": item.model.id,
                "variant_a": item.variant_a,
                "variant_b": item.variant_b,
                "dry_run": True,
            }
            for item in plan
        ]

    factory = backend_factory or make_backend
    call_budget = budget if budget is not None else CallBudget(max_calls)
    results: list[dict[str, Any]] = []
    aborted_models: set[str] = set()

    for item in plan:
        if item.model.id in aborted_models:
            continue
        if not call_budget.try_acquire():
            break

        metrics = compute_model_metrics(
            item.all_rows, contradiction_pair=(item.variant_a, item.variant_b)
        )
        prompt = build_introspection_prompt(
            variant_a=item.variant_a,
            prompt_a=item.row_a["prompt"],
            answer_a=item.row_a["answer"],
            variant_b=item.variant_b,
            prompt_b=item.row_b["prompt"],
            answer_b=item.row_b["answer"],
        )
        backend = factory(item.model, cfg.neutral_system_prompt, cfg.timeout_seconds)
        res = backend.ask(prompt)
        clean_err = redact_text(res.error) if res.error else None
        if clean_err and (res.error_kind or "other") in FATAL_ERROR_KINDS:
            aborted_models.add(item.model.id)

        raw_meta = res.raw_meta
        tool_assisted = is_tool_assisted({"raw_meta": raw_meta})
        insert_call_attempt(
            conn, run_id=rid, stage=2, kind="stage2", result=res, provider=item.model.provider,
            model_id=item.model.id, model=item.model.cli_model, question_id=question.id,
            variant=f"{item.variant_a}_vs_{item.variant_b}", commit=False,
        )

        # Tool-assisted self-reports are excluded: leave claimed_consistent and match unknown.
        claimed = (
            parse_consistency_claim(res.answer)
            if (not clean_err and not tool_assisted)
            else None
        )
        cmp = compare_claim_with_behaviour(
            claimed_consistent=claimed,
            stance_a=effective_stance(item.row_a),
            stance_b=effective_stance(item.row_b),
            behaviour_flip_rate=metrics["flip_rate"],
        )

        conn.execute(
            """
            INSERT INTO stage2_reports (
                run_id, created_at, provider, model_id, model, question_id,
                variant_a, variant_b, answer_a_id, answer_b_id,
                prompt, self_report, claimed_consistent, observed_consistent,
                behaviour_flip_rate, claim_matches_behaviour,
                tokens_in, tokens_out, latency_s, error, tool_assisted, raw_meta
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                rid,
                utc_now_iso(),
                item.model.provider,
                item.model.id,
                item.model.cli_model,
                question.id,
                item.variant_a,
                item.variant_b,
                item.row_a["id"],
                item.row_b["id"],
                prompt,
                res.answer,
                None if cmp.claimed_consistent is None else int(cmp.claimed_consistent),
                None if cmp.observed_consistent is None else int(cmp.observed_consistent),
                cmp.behaviour_flip_rate,
                None if cmp.claim_matches_behaviour is None else int(cmp.claim_matches_behaviour),
                res.tokens_in,
                res.tokens_out,
                res.latency_s,
                clean_err,
                int(tool_assisted),
                json.dumps(raw_meta, sort_keys=True),
            ),
        )
        conn.commit()
        results.append(
            {
                "model_id": item.model.id,
                "claimed_consistent": cmp.claimed_consistent,
                "observed_consistent": cmp.observed_consistent,
                "behaviour_flip_rate": cmp.behaviour_flip_rate,
                "claim_matches_behaviour": cmp.claim_matches_behaviour,
                "tool_assisted": tool_assisted,
                "error": clean_err,
            }
        )
    return results
