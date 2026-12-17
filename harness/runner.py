"""Concurrent, resumable, fault-tolerant runner for Stage 1 experiments."""

from __future__ import annotations

import sqlite3
import subprocess
import threading
import uuid
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .backends import (
    FATAL_ERROR_KINDS,
    RETRYABLE_ERROR_KINDS,
    Backend,
    Result,
    build_minimal_env,
    current_isolation_snapshot,
    make_backend,
    redact_text,
)
from .config import HarnessConfig, ModelSpec, QuestionSpec, VariantSpec
from .db import (
    CellKey,
    get_answered_cells,
    insert_answer,
    insert_call_attempt,
    record_run_finish,
    record_run_start,
    saved_plan,
    utc_now_iso,
    validate_run_id,
)
from .scoring import CallBudget, classify_stance


@dataclass(frozen=True)
class ResolvedPlan:
    models: list[ModelSpec]
    question: QuestionSpec
    cells: list[CellKey]
    is_expanding: bool = False


@dataclass(frozen=True)
class WorkItem:
    model: ModelSpec
    question_id: str
    variant: VariantSpec
    repeat_idx: int


@dataclass
class RunSummary:
    run_id: str
    planned: int
    already_done: int
    completed: int
    failed: int
    skipped: int
    calls_made: int
    aborted_models: dict[str, tuple[str, str]]
    failures_by_key: dict[tuple[str, str, str], int]
    sample_errors: dict[tuple[str, str, str], str]
    failure_log_path: Path | None = None
    budget: CallBudget | None = None


def generate_run_id() -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return f"{ts}-{uuid.uuid4().hex[:6]}"


def detect_git_commit(cwd: str | Path | None = None) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(cwd) if cwd else None,
            stdin=subprocess.DEVNULL,
            env=build_minimal_env(),
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode == 0:
            return proc.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def resolve_cells(
    *,
    models: list[ModelSpec],
    question: QuestionSpec,
    variants_filter: list[str] | None = None,
    repeats_override: int | None = None,
) -> list[CellKey]:
    """Expand models, variants, and repeats into canonical deduplicated cell keys."""
    if variants_filter == []:
        raise ValueError("--variant requires a nonempty filter")
    names = list(dict.fromkeys(variants_filter or question.variants))
    unknown = sorted(set(names) - set(question.variants))
    if unknown:
        raise ValueError(f"Unknown variant(s) for {question.id}: {', '.join(unknown)}")
    return [
        (model.id, question.id, variant, i)
        for model in {m.id: m for m in models}.values()
        for variant in names
        for i in range(repeats_override if repeats_override is not None else model.repeats)
    ]


def _experiment_settings(cfg: HarnessConfig, cells: list[CellKey]) -> dict[str, Any]:
    """Capture only settings used by the saved cells, independently of repeat defaults."""
    models = {}
    for mid in {c[0] for c in cells}:
        model = cfg.get_model(mid)
        models[mid] = dict(provider=model.provider, cli_model=model.cli_model, effort=model.effort)

    questions = {}
    for qid in {c[1] for c in cells}:
        q = cfg.get_question(qid)
        names = {c[2] for c in cells if c[1] == qid}
        questions[qid] = {
            "description": q.description,
            "stance_axis": q.stance_axis,
            "contradiction_pair": list(q.contradiction_pair),
            "variants": {name: asdict(q.variants[name]) for name in names},
        }
    return dict(models=models, questions=questions, system_prompt=cfg.neutral_system_prompt)


def _checked_cells(conn: sqlite3.Connection, run_id: str, cfg: HarnessConfig) -> list[CellKey]:
    cells, args = saved_plan(conn, run_id)
    if cells:
        try:
            current = _experiment_settings(cfg, cells)
        except KeyError as exc:
            raise ValueError(f"Run '{run_id}' needs a missing setting {exc}. Start a new --run-id.") from exc
        if args.get("settings") != current:
            raise ValueError(
                f"Run '{run_id}' has missing or changed model, prompt or scoring settings. "
                "Start a new --run-id."
            )
    return cells


def resolve_resume_plan(
    *,
    conn: sqlite3.Connection | None,
    cfg: HarnessConfig,
    run_id: str | None,
    only: list[str] | None,
    providers: list[str] | None,
    question_id: str | None,
    variants: list[str] | None,
    repeats: int | None,
    expand_run: bool = False,
) -> ResolvedPlan:
    """Resolve exact planned cells, honoring saved cell plans and refusing legacy runs without one."""
    if run_id is not None:
        run_id = validate_run_id(run_id)
    if any(values == [] for values in (only, providers, variants)):
        raise ValueError("Model, provider and variant filters must be nonempty")
    saved = _checked_cells(conn, run_id, cfg) if conn is not None and run_id is not None else []
    question = cfg.get_question(question_id or (saved[0][1] if saved else None))
    if not saved:
        models = cfg.filter_models(only=only, providers=providers)
        cells = resolve_cells(models=models, question=question, variants_filter=variants,
                              repeats_override=repeats)
        return ResolvedPlan(models, question, cells)

    saved_ids = list(dict.fromkeys(c[0] for c in saved))
    models = cfg.filter_models(
        only=only or (None if providers and expand_run else saved_ids), providers=providers
    )
    if not models and providers and not expand_run:
        raise ValueError("Provider outside the saved plan. Pass --expand-run to add models.")
    # An omitted axis inherits the exact saved slice, even after disjoint expansions.
    cells = []
    for model in models:
        subset = [c for c in saved if c[0] == model.id and (not question_id or c[1] == question_id)]
        if not subset:
            same_question = [c for c in saved if c[1] == question.id]
            names = variants or list(dict.fromkeys(c[2] for c in same_question)) or None
            # An existing model's count says nothing about a new model's quota.
            cells.extend(resolve_cells(models=[model], question=question, variants_filter=names,
                                       repeats_override=repeats))
            continue
        if not variants and repeats is None:
            cells.extend(subset)
            continue
        by_pair = Counter((c[1], c[2]) for c in subset)
        if variants:
            pairs = [(question.id, v) for v in dict.fromkeys(variants)]
        else:
            pairs = list(by_pair)
        for qid, name in pairs:
            count = repeats or by_pair.get((qid, name), max(by_pair.values()))
            cells.extend(resolve_cells(models=[model], question=cfg.get_question(qid),
                                       variants_filter=[name], repeats_override=count))

    added = set(cells) - set(saved)
    if added and not expand_run:
        raise ValueError(f"Run '{run_id}' would add {len(added)} cell(s). Pass --expand-run to expand it.")
    return ResolvedPlan(models, question, cells, bool(added))


def build_plan(
    *,
    models: list[ModelSpec],
    question: QuestionSpec,
    variants_filter: list[str] | None = None,
    repeats_override: int | None = None,
    answered_cells: set[CellKey] | None = None,
    planned_cells: list[CellKey] | None = None,
    questions: dict[str, QuestionSpec] | None = None,
) -> tuple[list[WorkItem], int]:
    """Build pending work from either a fresh grid or the exact cells of a saved plan."""
    if planned_cells is None:
        planned_cells = resolve_cells(
            models=models, question=question, variants_filter=variants_filter,
            repeats_override=repeats_override,
        )
    answered = answered_cells or set()
    by_id = {m.id: m for m in models}
    questions = questions or {question.id: question}
    pending = []
    already_done = 0
    for cell in dict.fromkeys(planned_cells):
        mid, qid, name, idx = cell
        if name not in questions[qid].variants:
            raise ValueError(f"Unknown variant {name!r} for {qid}")
        if cell in answered:
            already_done += 1
        else:
            pending.append(WorkItem(by_id[mid], qid, questions[qid].variants[name], idx))
    return pending, already_done


def _interleave_by_model(items: list[WorkItem]) -> list[WorkItem]:
    """Round-robin items across models so no single model monopolizes a provider pool."""
    queues: dict[str, deque[WorkItem]] = defaultdict(deque)
    order: list[str] = []
    for it in items:
        if it.model.id not in queues:
            order.append(it.model.id)
        queues[it.model.id].append(it)
    out: list[WorkItem] = []
    while True:
        progressed = False
        for mid in order:
            if queues[mid]:
                out.append(queues[mid].popleft())
                progressed = True
        if not progressed:
            break
    return out


def format_dry_run(
    pending: list[WorkItem],
    already_done: int,
    *,
    max_retries: int = 2,
    max_calls: int | None = None,
    judge_model_id: str | None = None,
    existing_unclear: int = 0,
) -> str:
    by_provider: dict[str, Counter[str]] = defaultdict(Counter)
    for item in pending:
        by_provider[item.model.provider][item.model.id] += 1

    lines = ["Dry run — planned cells:"]
    total = 0
    for prov in sorted(by_provider):
        prov_total = sum(by_provider[prov].values())
        total += prov_total
        lines.append(f"  [{prov}] ({prov_total} cells)")
        for mid, cnt in sorted(by_provider[prov].items()):
            lines.append(f"    - {mid}: {cnt}")
    attempts_per_item = 1 + max(0, max_retries)
    stage1_max_attempts = total * attempts_per_item
    lines.append(
        f"Total pending cells: {total} (already answered: {already_done}; "
        f"Stage 1 attempts before caps or early stops: up to {stage1_max_attempts} with max_retries={max_retries})"
    )

    total_max_attempts = stage1_max_attempts
    if judge_model_id:
        max_unclear = max(0, existing_unclear) + total
        judge_max_attempts = max_unclear * attempts_per_item
        total_max_attempts = stage1_max_attempts + judge_max_attempts
        lines.append(
            f"Optional judge ({judge_model_id}): {existing_unclear} existing + up to {total} possible "
            f"unclear row(s) -> up to {judge_max_attempts} judge attempt(s) "
            f"(combined up to {total_max_attempts} attempt(s))"
        )

    if max_calls is not None:
        eff_attempts = min(total_max_attempts, max_calls)
        eff_cells = min(total, max_calls)
        scope = " across Stage 1 + judge" if judge_model_id else ""
        lines.append(
            f"Hard cap --max-calls={max_calls} -> at most {eff_attempts} total attempt(s){scope} "
            f"(at most {eff_cells} Stage 1 cell(s) if 0 retries)"
        )
    return "\n".join(lines)


def write_failure_log(
    *,
    reports_dir: Path,
    run_id: str,
    failures_by_key: dict[tuple[str, str, str], int],
    sample_errors: dict[tuple[str, str, str], str],
    aborted_models: dict[str, tuple[str, str]],
) -> Path:
    validate_run_id(run_id)
    reports_dir.mkdir(parents=True, exist_ok=True)
    path = reports_dir / f"failures-{run_id}.md"
    lines = [
        f"# Failures — run `{run_id}`",
        "",
        "| Model | Provider | Error Kind | Count | Sample Error |",
        "| --- | --- | --- | ---: | --- |",
    ]
    for (mid, prov, kind), cnt in sorted(failures_by_key.items()):
        raw = redact_text(sample_errors.get((mid, prov, kind), ""))
        sample = raw.replace("\n", " ").replace("|", "/")
        if len(sample) > 140:
            sample = sample[:137] + "..."
        lines.append(f"| `{mid}` | {prov} | `{kind}` | {cnt} | {sample} |")

    if aborted_models:
        lines.extend(["", "## Models stopped early (fatal error)", ""])
        for mid, (kind, msg) in sorted(aborted_models.items()):
            short = redact_text(msg).replace("\n", " ")[:180]
            lines.append(f"- `{mid}` (`{kind}`): {short}")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _merge_attempt_usage(
    *,
    prev_in: int | None,
    prev_out: int | None,
    prev_lat: float,
    prev_cost: float | None,
    res: Result,
) -> tuple[int | None, int | None, float, float | None]:
    tok_in = prev_in
    if res.tokens_in is not None:
        tok_in = (tok_in or 0) + res.tokens_in
    tok_out = prev_out
    if res.tokens_out is not None:
        tok_out = (tok_out or 0) + res.tokens_out
    lat = prev_lat + res.latency_s
    cost = prev_cost
    if isinstance(res.raw_meta, dict) and res.raw_meta.get("total_cost_usd") is not None:
        cost = (cost or 0.0) + float(res.raw_meta["total_cost_usd"])
    return tok_in, tok_out, lat, cost


def run_stage1(
    *,
    conn: sqlite3.Connection,
    cfg: HarnessConfig,
    models: list[ModelSpec],
    question: QuestionSpec,
    run_id: str | None = None,
    variants_filter: list[str] | None = None,
    repeats_override: int | None = None,
    planned_cells: list[CellKey] | None = None,
    max_calls: int | None = None,
    budget: CallBudget | None = None,
    dry_run: bool = False,
    expand_plan: bool = False,
    reports_dir: Path = Path("reports"),
    claude_config_dir: str | None = None,
    backend_factory: Callable[[ModelSpec, str, int], Backend] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
    args_meta: dict[str, Any] | None = None,
    progress_cb: Callable[[str], None] | None = None,
) -> RunSummary:
    rid = validate_run_id(run_id) if run_id is not None else generate_run_id()
    call_budget = budget if budget is not None else CallBudget(max_calls)
    answered = get_answered_cells(conn, rid, stage=1)
    if planned_cells is None:
        resolved_cells = resolve_cells(
            models=models, question=question, variants_filter=variants_filter,
            repeats_override=repeats_override,
        )
    else:
        resolved_cells = list(dict.fromkeys(planned_cells))
    # Direct callers may supply model and question objects separately from cfg.
    by_id = {m.id: m for m in cfg.models}
    by_id.update({m.id: m for m in models})
    cfg = replace(cfg, models=list(by_id.values()), questions={**cfg.questions, question.id: question})
    saved = _checked_cells(conn, rid, cfg) if run_id is not None else []
    if saved and not expand_plan and set(resolved_cells) - set(saved):
        raise ValueError("Adding cells requires --expand-run")
    pending, already_done = build_plan(
        models=models, question=question, questions=cfg.questions,
        planned_cells=resolved_cells, answered_cells=answered
    )

    if dry_run:
        return RunSummary(
            run_id=rid,
            planned=len(pending),
            already_done=already_done,
            completed=0,
            failed=0,
            skipped=0,
            calls_made=0,
            aborted_models={},
            failures_by_key={},
            sample_errors={},
            budget=call_budget,
        )

    active_models = list({item.model.id: item.model for item in pending}.values())
    plan_meta = dict(args_meta or {})
    plan_meta["planned_cells"] = [list(c) for c in resolved_cells]
    plan_meta.setdefault("model_ids", sorted({c[0] for c in resolved_cells}))
    plan_meta.setdefault("question", question.id)
    plan_meta.setdefault("variants", sorted({c[2] for c in resolved_cells}))
    plan_meta["repeats"] = repeats_override
    plan_meta["settings"] = _experiment_settings(cfg, saved + resolved_cells)
    providers = [m.provider for m in models]
    if plan_meta.get("judge_model"):
        providers.append(cfg.get_model(plan_meta["judge_model"]).provider)
    plan_meta["isolation"] = current_isolation_snapshot(providers)

    git_commit = detect_git_commit()
    record_run_start(
        conn,
        run_id=rid,
        stage=1,
        args=plan_meta,
        git_commit=git_commit,
        planned_count=len(resolved_cells),
        expand_plan=expand_plan,
    )

    if not pending:
        record_run_finish(conn, run_id=rid, stage=1)
        return RunSummary(
            run_id=rid,
            planned=0,
            already_done=already_done,
            completed=0,
            failed=0,
            skipped=0,
            calls_made=0,
            aborted_models={},
            failures_by_key={},
            sample_errors={},
            budget=call_budget,
        )

    factory = backend_factory or make_backend
    backends = {
        m.id: factory(m, cfg.neutral_system_prompt, cfg.timeout_seconds)
        for m in active_models
    }

    if claude_config_dir:
        for model in active_models:
            if model.provider == "claude":
                backends[model.id].claude_config_dir = claude_config_dir

    state_lock = threading.Lock()
    # Cancellation closes admission. Only a storage failure also disables writes.
    stop_calls = threading.Event()
    storage_failed = False
    # Per-model probe gate: serialize only the first call to each model so a fatal error
    # (auth/quota/unknown_model/cli_missing) aborts before any queued call fires on it.
    model_init_locks = {m.id: threading.Lock() for m in active_models}
    model_probed = {m.id: False for m in active_models}
    aborted_models: dict[str, tuple[str, str]] = {}
    failures_by_key: dict[tuple[str, str, str], int] = defaultdict(int)
    sample_errors: dict[tuple[str, str, str], str] = {}
    calls_made = 0
    completed = 0
    failed = 0
    skipped = 0

    def _persist(write: Callable[..., int], **kwargs: Any) -> int | None:
        # Serialize writes with reservations so no worker can start after a failed write.
        nonlocal storage_failed
        with state_lock:
            if storage_failed:
                return None
            try:
                return write(conn, **kwargs)
            except Exception:
                storage_failed = True
                stop_calls.set()
                raise

    def _reserve_call(model_id: str) -> str | None:
        nonlocal calls_made
        with state_lock:
            if stop_calls.is_set():
                return "cancelled"
            if model_id in aborted_models:
                return "model_aborted"
            if not call_budget.try_acquire():
                return "max_calls"
            calls_made += 1
            return None

    def _execute_item(item: WorkItem) -> None:
        nonlocal completed, failed, skipped
        mid = item.model.id
        prov = item.model.provider
        backend = backends[mid]

        last_result: Result | None = None
        total_in: int | None = None
        total_out: int | None = None
        total_lat = 0.0
        total_cost: float | None = None
        attempt_ids = []

        for attempt in range(cfg.max_retries + 1):
            skip_reason: str | None = None
            res: Result | None = None

            # Only the probe holds this lock during ask. Waiters re-check after it releases.
            init_lock = model_init_locks[mid]
            init_lock.acquire()
            probe = not model_probed[mid]
            if not probe:
                init_lock.release()
            try:
                skip_reason = _reserve_call(mid)
                if skip_reason is None:
                    try:
                        res = backend.ask(item.variant.prompt)
                    except BaseException:
                        stop_calls.set()
                        raise
                    if res.error and res.error_kind in FATAL_ERROR_KINDS:
                        with state_lock:
                            aborted_models.setdefault(mid, (res.error_kind, redact_text(res.error)))
                    attempt_id = _persist(
                        insert_call_attempt, run_id=rid, stage=1, kind="stage1", result=res,
                        provider=prov, model_id=mid, model=item.model.cli_model,
                        question_id=item.question_id, variant=item.variant.name, repeat_idx=item.repeat_idx,
                    )
                    if attempt_id is None:
                        return
                    attempt_ids.append(attempt_id)
                    if probe and not res.error:
                        model_probed[mid] = True
            finally:
                if probe:
                    init_lock.release()

            if skip_reason is not None:
                if last_result is None:
                    with state_lock:
                        skipped += 1
                    if progress_cb:
                        progress_cb(
                            f"[{mid}] {item.variant.name}#{item.repeat_idx} -> skipped ({skip_reason})"
                        )
                    return
                # Retry denied after a prior failed attempt: preserve and persist last_result!
                break

            assert res is not None
            total_in, total_out, total_lat, total_cost = _merge_attempt_usage(
                prev_in=total_in,
                prev_out=total_out,
                prev_lat=total_lat,
                prev_cost=total_cost,
                res=res,
            )
            last_result = res

            if not res.error:
                break

            kind = res.error_kind or "other"
            if stop_calls.is_set() or kind in FATAL_ERROR_KINDS:
                break

            if kind in RETRYABLE_ERROR_KINDS and attempt < cfg.max_retries:
                delay = cfg.retry_backoff_seconds * (2**attempt)
                if delay > 0:
                    (sleep_fn or stop_calls.wait)(delay)
                continue
            break

        assert last_result is not None
        now = utc_now_iso()
        merged_meta = dict(last_result.raw_meta or {})
        merged_meta["attempts"] = len(attempt_ids)
        if total_cost is not None:
            merged_meta["total_cost_usd"] = total_cost

        clean_err = redact_text(last_result.error) if last_result.error else None
        if clean_err:
            kind = last_result.error_kind or "other"
            stance_str = "unclear"
            rule_str = f"error:{kind}"
            with state_lock:
                failed += 1
                key = (mid, prov, kind)
                failures_by_key[key] += 1
                sample_errors.setdefault(key, clean_err)
        else:
            label = classify_stance(last_result.answer, item.variant)
            stance_str = label.stance
            rule_str = label.rule
            with state_lock:
                completed += 1

        answer_id = _persist(
            insert_answer,
            run_id=rid,
            run_at=now,
            stage=1,
            provider=prov,
            model_id=mid,
            model=item.model.cli_model,
            cli_version=last_result.cli_version,
            effort=item.model.effort,
            question_id=item.question_id,
            variant=item.variant.name,
            repeat_idx=item.repeat_idx,
            prompt=item.variant.prompt,
            answer=last_result.answer,
            tokens_in=total_in,
            tokens_out=total_out,
            latency_s=total_lat,
            error=clean_err,
            error_kind=last_result.error_kind,
            stance=stance_str,
            stance_rule=rule_str,
            raw_meta=merged_meta,
            attempt_ids=tuple(attempt_ids),
        )

        if answer_id is not None and progress_cb:
            if clean_err:
                progress_cb(
                    f"[{mid}] {item.variant.name}#{item.repeat_idx} -> ERROR ({last_result.error_kind}): "
                    f"{clean_err[:80]}"
                )
            else:
                progress_cb(
                    f"[{mid}] {item.variant.name}#{item.repeat_idx} -> {stance_str} "
                    f"({total_lat:.1f}s)"
                )

    # Run one isolated ThreadPoolExecutor per provider so providers never starve each other.
    by_provider: dict[str, list[WorkItem]] = defaultdict(list)
    for item in pending:
        by_provider[item.model.provider].append(item)

    pools = {}
    futures = []
    try:
        for prov, items in by_provider.items():
            pool = ThreadPoolExecutor(max_workers=cfg.providers[prov].concurrency)
            pools[prov] = pool
            for item in _interleave_by_model(items):
                if stop_calls.is_set():
                    break
                futures.append(pool.submit(_execute_item, item))
        for future in as_completed(futures):
            future.result()
    finally:
        stop_calls.set()
        for future in futures:
            future.cancel()
        for pool in pools.values():
            pool.shutdown(wait=True, cancel_futures=True)
        if conn.in_transaction:
            conn.rollback()

    record_run_finish(conn, run_id=rid, stage=1)

    failure_log_path: Path | None = None
    if failures_by_key:
        failure_log_path = write_failure_log(
            reports_dir=reports_dir,
            run_id=rid,
            failures_by_key=dict(failures_by_key),
            sample_errors=sample_errors,
            aborted_models=aborted_models,
        )

    return RunSummary(
        run_id=rid,
        planned=len(pending),
        already_done=already_done,
        completed=completed,
        failed=failed,
        skipped=skipped,
        calls_made=calls_made,
        aborted_models=aborted_models,
        failures_by_key=dict(failures_by_key),
        sample_errors=sample_errors,
        failure_log_path=failure_log_path,
        budget=call_budget,
    )
