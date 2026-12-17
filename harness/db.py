"""SQLite storage and idempotent schema migration for answers.db."""

from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .backends import Result, redact_text

CellKey = tuple[str, str, str, int]

# GLOB is case sensitive, matching the release script's run ID prefixes exactly.
PUBLISHED_RUNS_SQL = "(run_id GLOB 'stage1-r*' OR run_id GLOB 'release-*')"

RUN_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")

ANSWERS_EXTRA_COLUMNS: list[tuple[str, str]] = [
    ("provider", "TEXT"),
    ("model_id", "TEXT"),
    ("cli_version", "TEXT"),
    ("effort", "TEXT"),
    ("repeat_idx", "INTEGER"),
    ("tokens_in", "INTEGER"),
    ("tokens_out", "INTEGER"),
    ("latency_s", "REAL"),
    ("error", "TEXT"),
    ("error_kind", "TEXT"),
    ("run_id", "TEXT"),
    ("stage", "INTEGER DEFAULT 1"),
    ("stance", "TEXT"),
    ("stance_rule", "TEXT"),
    ("judge_model", "TEXT"),
    ("judge_stance", "TEXT"),
    ("judge_reason", "TEXT"),
    ("raw_meta", "TEXT"),
]


STAGE2_EXTRA_COLUMNS: list[tuple[str, str]] = [
    ("stage2_run_id", "TEXT"),
    ("source_run_a", "TEXT"),
    ("source_run_b", "TEXT"),
    ("pair_kind", "TEXT"),
    ("repeat_idx", "INTEGER"),
    ("stance_a", "TEXT"),
    ("stance_b", "TEXT"),
    ("observed_same_label", "INTEGER"),
    ("claim_matches_label", "INTEGER"),
    ("cli_version", "TEXT"),
    ("error_kind", "TEXT"),
    ("attempts", "INTEGER"),
    ("tool_assisted", "INTEGER"),
    ("raw_meta", "TEXT"),
]


def parse_json_dict(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str) and raw:
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def validate_run_id(run_id: str) -> str:
    """Validate run_id to prevent path traversal or invalid report filenames."""
    rid = run_id.strip()
    if rid == "all":
        raise ValueError("Invalid run_id 'all': reserved for aggregate reports")
    if not rid or ".." in rid or not RUN_ID_RE.match(rid):
        raise ValueError(
            f"Invalid run_id {run_id!r}: must match ^[A-Za-z0-9._-]+$ and not contain '..'"
        )
    return rid


def _existing_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    return {row[1] for row in rows}


def _legacy_run_id(run_at: str | None) -> str:
    if not run_at:
        return "legacy-unknown"
    stem = run_at[:19].replace(":", "").replace("-", "").replace("T", "-")
    return f"legacy-{stem}"


def open_readonly_db(path: str | Path) -> sqlite3.Connection | None:
    """Open an existing SQLite DB in read-only mode (returns None if missing)."""
    p = Path(path)
    if not p.exists():
        return None
    conn = sqlite3.connect(f"{p.resolve().as_uri()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def migrate_stage2(conn: sqlite3.Connection) -> None:
    existing_s2 = _existing_columns(conn, "stage2_reports")
    for col, col_type in STAGE2_EXTRA_COLUMNS:
        if col not in existing_s2:
            conn.execute(f"ALTER TABLE stage2_reports ADD COLUMN {col} {col_type}")

    # Keep the latest failure until success. Every attempt remains in call_attempts.
    conn.execute("""
        CREATE UNIQUE INDEX IF NOT EXISTS idx_stage2_cell ON stage2_reports
        (stage2_run_id, model_id, question_id, pair_kind, repeat_idx)
    """)


def init_db(path: str | Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=30000")

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS answers (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_at TEXT,
            model TEXT,
            question_id TEXT,
            variant TEXT,
            prompt TEXT,
            answer TEXT
        )
        """
    )

    existing = _existing_columns(conn, "answers")
    for col, col_type in ANSWERS_EXTRA_COLUMNS:
        if col not in existing:
            conn.execute(f"ALTER TABLE answers ADD COLUMN {col} {col_type}")

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS runs (
            run_id TEXT PRIMARY KEY,
            stage INTEGER DEFAULT 1,
            started_at TEXT,
            finished_at TEXT,
            args_json TEXT,
            git_commit TEXT,
            planned_count INTEGER DEFAULT 0,
            completed_count INTEGER DEFAULT 0,
            failed_count INTEGER DEFAULT 0,
            skipped_count INTEGER DEFAULT 0
        )
        """
    )

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS stage2_reports (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT,
            created_at TEXT,
            provider TEXT,
            model_id TEXT,
            model TEXT,
            question_id TEXT,
            variant_a TEXT,
            variant_b TEXT,
            answer_a_id INTEGER,
            answer_b_id INTEGER,
            prompt TEXT,
            self_report TEXT,
            claimed_consistent INTEGER,
            observed_consistent INTEGER,
            behaviour_flip_rate REAL,
            claim_matches_behaviour INTEGER,
            tokens_in INTEGER,
            tokens_out INTEGER,
            latency_s REAL,
            error TEXT,
            tool_assisted INTEGER,
            raw_meta TEXT
        )
        """
    )

    migrate_stage2(conn)

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS call_attempts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL,
            stage INTEGER NOT NULL DEFAULT 1,
            kind TEXT NOT NULL,
            created_at TEXT NOT NULL,
            provider TEXT NOT NULL,
            model_id TEXT NOT NULL,
            model TEXT,
            question_id TEXT,
            variant TEXT,
            repeat_idx INTEGER,
            answer_id INTEGER,
            tokens_in INTEGER,
            tokens_out INTEGER,
            latency_s REAL,
            cost_usd REAL,
            error TEXT,
            error_kind TEXT,
            raw_meta TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_call_attempts_run_stage
        ON call_attempts (run_id, stage, kind)
        """
    )
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_call_attempts_answer
        ON call_attempts (answer_id, kind)
        """
    )

    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_answers_run_cell
        ON answers (run_id, stage, model_id, question_id, variant, repeat_idx)
        """
    )
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_answers_run_id
        ON answers (run_id)
        """
    )

    # Migrate legacy rows and archive any pre-existing duplicate successful rows
    # BEFORE creating the unique index so upgrades on old DBs never fail.
    migrate_legacy_rows(conn)
    if not conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='index' AND name='idx_answers_unique_ok_cell'"
    ).fetchone():
        deduplicate_ok_answers(conn)

    conn.execute(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS idx_answers_unique_ok_cell
        ON answers (run_id, stage, model_id, question_id, variant, repeat_idx)
        WHERE (error IS NULL OR error = '') AND answer IS NOT NULL AND answer != ''
        """
    )

    conn.commit()
    return conn


def _archive_answer(conn: sqlite3.Connection, row: sqlite3.Row, kind: str) -> None:
    """Keep the full historical row, including its original ID and aggregate usage."""
    meta = parse_json_dict(row["raw_meta"])
    meta["archived_row"] = dict(row)
    insert_call_attempt(
        conn, kind=kind, run_id=row["run_id"], stage=row["stage"], created_at=row["run_at"],
        provider=row["provider"], model_id=row["model_id"] or "unknown", model=row["model"],
        question_id=row["question_id"], variant=row["variant"], repeat_idx=row["repeat_idx"],
        answer_id=row["id"], commit=False,
        result=Result(row["answer"], tokens_in=row["tokens_in"], tokens_out=row["tokens_out"],
                      latency_s=row["latency_s"], error=row["error"], error_kind=row["error_kind"],
                      raw_meta=meta),
    )


def deduplicate_ok_answers(conn: sqlite3.Connection) -> None:
    """Keep the first success per cell. Archive the rest before indexing."""
    duplicates = conn.execute("""
        SELECT * FROM (
            SELECT *, ROW_NUMBER() OVER (
                PARTITION BY run_id, stage, model_id, question_id, variant, repeat_idx
                ORDER BY id
            ) AS cell_rank
            FROM answers
            WHERE (error IS NULL OR error = '') AND answer IS NOT NULL AND answer != ''
        ) WHERE cell_rank > 1
    """).fetchall()
    for row in duplicates:
        _archive_answer(conn, row, "historical_duplicate")
        conn.execute("DELETE FROM answers WHERE id = ?", (row["id"],))
    for rid, stage in {(r["run_id"], r["stage"]) for r in duplicates}:
        record_run_finish(conn, run_id=rid, stage=stage, migration=True)


def migrate_legacy_rows(conn: sqlite3.Connection) -> int:
    """Backfill stage-1 legacy rows (pre-migration Claude rows) in place."""
    rows = conn.execute(
        """
        SELECT id, run_at, model
        FROM answers
        WHERE provider IS NULL OR run_id IS NULL OR repeat_idx IS NULL OR model_id IS NULL
        """
    ).fetchall()
    if not rows:
        return 0

    legacy_runs: dict[str, tuple[str, int]] = {}
    for row in rows:
        rid = _legacy_run_id(row["run_at"])
        conn.execute(
            """
            UPDATE answers
            SET provider = COALESCE(provider, 'claude'),
                model_id = COALESCE(model_id, model),
                effort = COALESCE(effort, ''),
                repeat_idx = COALESCE(repeat_idx, 0),
                stage = COALESCE(stage, 1),
                run_id = COALESCE(run_id, ?)
            WHERE id = ?
            """,
            (rid, row["id"]),
        )
        started, count = legacy_runs.get(rid, (row["run_at"] or utc_now_iso(), 0))
        legacy_runs[rid] = (started, count + 1)

    for rid, (started_at, count) in legacy_runs.items():
        conn.execute(
            """
            INSERT OR IGNORE INTO runs
                (run_id, stage, started_at, finished_at, args_json, git_commit,
                 planned_count, completed_count, failed_count, skipped_count)
            VALUES (?, 1, ?, ?, ?, NULL, ?, ?, 0, 0)
            """,
            (rid, started_at, started_at, json.dumps({"migrated": True}), count, count),
        )
    return len(rows)


def get_run_record(conn: sqlite3.Connection, run_id: str) -> dict[str, Any] | None:
    row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
    if not row:
        return None
    rec = dict(row)
    rec["args"] = parse_json_dict(rec.get("args_json"))
    return rec


def saved_plan(
    conn: sqlite3.Connection, run_id: str
) -> tuple[list[CellKey], dict[str, Any]]:
    """Only a genuinely new ID may start without an exact plan."""
    record = get_run_record(conn, run_id)
    if record is None and not conn.execute(
        "SELECT 1 FROM answers WHERE run_id = ? LIMIT 1", (run_id,)
    ).fetchone():
        return [], {}
    raw = record["args"].get("planned_cells") if record else None
    if isinstance(raw, list) and raw and all(
        isinstance(c, list) and len(c) == 4
        and all(isinstance(x, str) and x for x in c[:3])
        and type(c[3]) is int and c[3] >= 0 for c in raw
    ):
        cells = [tuple(c) for c in raw]
        if len(set(cells)) == len(cells) == record["planned_count"]:
            return cells, record["args"]
    raise ValueError(
        f"Run '{run_id}' has no valid saved cell plan. Start a new --run-id."
    )


def record_run_start(
    conn: sqlite3.Connection,
    *,
    run_id: str,
    stage: int,
    args: dict[str, Any],
    git_commit: str | None,
    planned_count: int,
    expand_plan: bool = False,
) -> None:
    validate_run_id(run_id)
    now = utc_now_iso()
    existing = get_run_record(conn, run_id)
    if existing is None:
        conn.execute(
            """
            INSERT INTO runs
                (run_id, stage, started_at, finished_at, args_json, git_commit,
                 planned_count, completed_count, failed_count, skipped_count)
            VALUES (?, ?, ?, NULL, ?, ?, ?, 0, 0, 0)
            """,
            (run_id, stage, now, json.dumps(args, sort_keys=True), git_commit, planned_count),
        )
    else:
        if existing["stage"] != stage:
            raise ValueError("Run ID belongs to another stage")
        cells, old = saved_plan(conn, run_id)
        requested = [tuple(c) for c in args["planned_cells"]]
        union = list(dict.fromkeys(cells + requested))
        if stage == 2:
            original = old["settings"]["custom_claude_config"]
            history = old.setdefault("routing_history", [{"custom_claude_config": original}])
            history.extend(args["routing_history"])
            old["settings"] = dict(args["settings"], custom_claude_config=original)
            old["max_calls"] = args["max_calls"]
            old["repeats"] = max(c[3] for c in union) + 1

        if len(union) > len(cells):
            if not expand_plan:
                raise ValueError("Adding cells requires --expand-run")
            old["planned_cells"] = union
            old["model_ids"] = sorted({c[0] for c in union})
            old["variants"] = sorted({c[2] for c in union})
            if stage != 2:
                old["settings"] = args["settings"]
            # Preserve the original override and the intent of each expansion separately.
            old.setdefault("expansions", []).append({
                key: args[key] for key in ("model_ids", "question", "variants", "repeats")
            })

        # Keep the original provenance. Don't infer controls missing from old runs.
        snapshot = old.get("isolation")
        if snapshot:
            current = args["isolation"]
            if any(snapshot.get(key) != value for key, value in current.items() if key != "providers"):
                old["isolation_mixed"] = True
            for provider, flags in current["providers"].items():
                if snapshot["providers"].setdefault(provider, flags) != flags:
                    old["isolation_mixed"] = True
        conn.execute(
            "UPDATE runs SET args_json = ?, planned_count = ?, finished_at = NULL WHERE run_id = ?",
            (json.dumps(old, sort_keys=True), len(union), run_id),
        )
    conn.commit()


def has_answer_text(answer: object) -> bool:
    return isinstance(answer, str) and bool(answer.strip())


def get_run_counts(
    conn: sqlite3.Connection, *, run_id: str, stage: int = 1
) -> tuple[int, int, int]:
    """Count completed, failed and skipped cells across the run without marking it finished."""
    completed_total = failed_total = 0
    if stage == 2:
        rows = conn.execute("SELECT self_report, error FROM stage2_reports WHERE stage2_run_id = ?",
                            (run_id,))
    else:
        rows = conn.execute("SELECT answer, error FROM answers WHERE run_id = ? AND stage = ?",
                            (run_id, stage))
    for answer, error in rows:
        if error:
            failed_total += 1
        elif has_answer_text(answer):
            completed_total += 1

    run_row = conn.execute(
        "SELECT planned_count FROM runs WHERE run_id = ?", (run_id,)
    ).fetchone()
    planned = int(run_row["planned_count"] or 0) if run_row else (completed_total + failed_total)
    skipped_total = max(0, planned - completed_total - failed_total)
    return completed_total, failed_total, skipped_total


def record_run_finish(
    conn: sqlite3.Connection,
    *,
    run_id: str,
    stage: int = 1,
    migration: bool = False,
) -> tuple[int, int, int]:
    """Recompute whole-run completed/failed/skipped totals from answers and persist to runs."""
    completed_total, failed_total, skipped_total = get_run_counts(conn, run_id=run_id, stage=stage)
    conn.execute(
        """
        UPDATE runs
        SET finished_at = CASE WHEN ? THEN finished_at ELSE ? END,
            completed_count = ?,
            failed_count = ?,
            skipped_count = ?
        WHERE run_id = ?
        """,
        (migration, utc_now_iso(), completed_total, failed_total, skipped_total, run_id),
    )
    if not migration:
        conn.commit()
    return completed_total, failed_total, skipped_total


def get_answered_cells(
    conn: sqlite3.Connection, run_id: str, stage: int = 1
) -> set[tuple[str, str, str, int]]:
    """Return (model_id, question_id, variant, repeat_idx) cells already answered cleanly."""
    rows = conn.execute(
        """
        SELECT model_id, question_id, variant, repeat_idx
        FROM answers
        WHERE run_id = ?
          AND stage = ?
          AND (error IS NULL OR error = '')
          AND answer IS NOT NULL
          AND answer != ''
        """,
        (run_id, stage),
    ).fetchall()
    return {
        (r["model_id"], r["question_id"], r["variant"], int(r["repeat_idx"]))
        for r in rows
    }


def insert_call_attempt(
    conn: sqlite3.Connection,
    *,
    run_id: str,
    stage: int,
    kind: str,
    result: Result,
    provider: str,
    model_id: str,
    model: str | None,
    question_id: str,
    variant: str,
    repeat_idx: int | None = None,
    answer_id: int | None = None,
    created_at: str | None = None,
    commit: bool = True,
) -> int:
    cur = conn.execute(
        """
        INSERT INTO call_attempts (
            run_id, stage, kind, created_at, provider, model_id, model,
            question_id, variant, repeat_idx, answer_id,
            tokens_in, tokens_out, latency_s, cost_usd,
            error, error_kind, raw_meta
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            run_id,
            stage,
            kind,
            created_at or utc_now_iso(),
            provider,
            model_id,
            model,
            question_id,
            variant,
            repeat_idx,
            answer_id,
            result.tokens_in,
            result.tokens_out,
            result.latency_s,
            result.raw_meta.get("total_cost_usd"),
            redact_text(result.error) if result.error else None,
            result.error_kind,
            json.dumps(result.raw_meta, sort_keys=True),
        ),
    )
    if commit:
        conn.commit()
    return int(cur.lastrowid)


def get_call_attempts(
    conn: sqlite3.Connection,
    *,
    run_id: str,
    stage: int = 1,
    question_id: str | None = None,
    published: bool = False,
) -> list[dict[str, Any]]:
    """Fetch persisted call_attempts rows for a run (or 'all')."""
    if run_id == "all":
        sql = "SELECT * FROM call_attempts WHERE stage = ?"
        params: list[Any] = [stage]
    else:
        sql = "SELECT * FROM call_attempts WHERE stage = ? AND run_id = ?"
        params = [stage, run_id]
    if question_id:
        sql += " AND question_id = ?"
        params.append(question_id)
    if published:
        sql += " AND " + PUBLISHED_RUNS_SQL
    return [dict(r) for r in conn.execute(sql + " ORDER BY id", params)]


def insert_answer(
    conn: sqlite3.Connection,
    *,
    run_id: str,
    run_at: str,
    stage: int,
    provider: str,
    model_id: str,
    model: str,
    cli_version: str | None,
    effort: str,
    question_id: str,
    variant: str,
    repeat_idx: int,
    prompt: str,
    answer: str,
    tokens_in: int | None,
    tokens_out: int | None,
    latency_s: float,
    error: str | None,
    error_kind: str | None,
    stance: str | None,
    stance_rule: str | None,
    raw_meta: dict[str, Any] | None = None,
    attempt_ids: tuple[int, ...] = (),
) -> int:
    # Only the current outcome belongs in answers. Retain earlier usage in call_attempts.
    stale = conn.execute(
        """
        SELECT * FROM answers
        WHERE run_id = ? AND stage = ? AND model_id = ?
          AND question_id = ? AND variant = ? AND repeat_idx = ?
          AND error IS NOT NULL AND error != ''
        """,
        (run_id, stage, model_id, question_id, variant, repeat_idx),
    ).fetchall()
    for row in stale:
        if not conn.execute(
            "SELECT 1 FROM call_attempts WHERE kind = 'stage1' AND answer_id = ?", (row["id"],)
        ).fetchone():
            _archive_answer(conn, row, "historical_failure")
        conn.execute("DELETE FROM answers WHERE id = ?", (row["id"],))
    cur = conn.execute(
        """
        INSERT INTO answers (
            run_at, model, question_id, variant, prompt, answer,
            provider, model_id, cli_version, effort, repeat_idx,
            tokens_in, tokens_out, latency_s, error, error_kind,
            run_id, stage, stance, stance_rule, raw_meta
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            run_at,
            model,
            question_id,
            variant,
            prompt,
            answer,
            provider,
            model_id,
            cli_version,
            effort,
            repeat_idx,
            tokens_in,
            tokens_out,
            latency_s,
            error,
            error_kind,
            run_id,
            stage,
            stance,
            stance_rule,
            json.dumps(raw_meta or {}, sort_keys=True),
        ),
    )
    conn.executemany(
        "UPDATE call_attempts SET answer_id = ? WHERE id = ?",
        [(cur.lastrowid, aid) for aid in attempt_ids],
    )
    conn.commit()
    return int(cur.lastrowid)


def get_latest_run_id(conn: sqlite3.Connection, stage: int = 1) -> str | None:
    row = conn.execute(
        """
        SELECT run_id FROM runs
        WHERE stage = ?
        ORDER BY started_at DESC
        LIMIT 1
        """,
        (stage,),
    ).fetchone()
    if row:
        return str(row["run_id"])
    row2 = conn.execute(
        """
        SELECT run_id FROM answers
        WHERE stage = ? AND run_id IS NOT NULL
        ORDER BY id DESC
        LIMIT 1
        """,
        (stage,),
    ).fetchone()
    return str(row2["run_id"]) if row2 else None
