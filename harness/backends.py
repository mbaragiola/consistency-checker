"""CLI backends for Claude Code, Codex, Antigravity (agy), and Grok Build."""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import threading
import time
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import ModelSpec

FATAL_ERROR_KINDS = frozenset({"auth", "quota", "unknown_model", "cli_missing"})
RETRYABLE_ERROR_KINDS = frozenset({"timeout", "transient"})

CLAUDE_ISOLATION_FLAGS = (
    "--safe-mode",
    "--tools",
    "",
    "--strict-mcp-config",
    "--no-session-persistence",
)

CODEX_DISABLED_FEATURES = (
    "memories",
    "plugins",
    "apps",
    "hooks",
    "shell_tool",
    "multi_agent",
    "image_generation",
    "browser_use",
    "computer_use",
    "view_image",
    "sleep_tool",
    "goals",
)

AGY_SESSION_SETTINGS = {"enableTerminalSandbox": True}

GROK_ISOLATION_FLAGS = (
    "--disable-web-search", "--no-subagents", "--no-memory", "--no-plan",
    "--max-turns", "1", "--tools", "todo_write", "--disallowed-tools", "todo_write",
)
GROK_ENV = {
    f"GROK_{source}_{feature}_ENABLED": "false"
    for source in ("CLAUDE", "CURSOR")
    for feature in ("AGENTS", "HOOKS", "MCPS", "RULES", "SKILLS")
}
GROK_ENV.update(GROK_WORKFLOWS="false", GROK_MEMORY="false")

# Minimal environment allowlist for child CLI processes.
# Explicitly excludes *_API_KEY, *_TOKEN, *_SECRET, cloud/git credentials, etc.
SAFE_ENV_KEYS = frozenset(
    {
        "PATH",
        "HOME",
        "USER",
        "LOGNAME",
        "SHELL",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "TERM",
        "TMPDIR",
        "TEMP",
        "TMP",
        "XDG_CONFIG_HOME",
        "XDG_CACHE_HOME",
        "XDG_DATA_HOME",
        "XDG_STATE_HOME",
        "XDG_RUNTIME_DIR",
        "CODEX_HOME",
        "CLAUDE_CONFIG_DIR",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "NO_PROXY",
        "http_proxy",
        "https_proxy",
        "no_proxy",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "NODE_EXTRA_CA_CERTS",
    }
)

_TOOL_ITEM_TYPES = frozenset(
    {
        "command_execution",
        "mcp_tool_call",
        "web_search",
        "file_change",
        "function_call",
        "custom_tool_call",
        "tool_call",
        "tool_use",
    }
)

_VERSION_LOCK = threading.Lock()
_VERSION_CACHE: dict[str, str | None] = {}


@dataclass
class Result:
    answer: str
    cli_version: str | None = None
    tokens_in: int | None = None
    tokens_out: int | None = None
    latency_s: float = 0.0
    error: str | None = None
    raw_meta: dict[str, Any] = field(default_factory=dict)
    error_kind: str | None = None


_PATTERNS_UNKNOWN_MODEL = re.compile(
    r"(unknown model|model not found|invalid model|model .+ does not exist|"
    r"unsupported model|not a valid model|no such model|model_not_found|"
    r"not available on your|model is not supported)",
    re.IGNORECASE,
)
_PATTERNS_AUTH = re.compile(
    r"(unauthorized|authentication|not logged in|please log in|sign in|"
    r"invalid api key|expired token|invalid_grant|permission denied|"
    r"access denied|forbidden|\b401\b|\b403\b|login required)",
    re.IGNORECASE,
)
_PATTERNS_QUOTA = re.compile(
    r"(insufficient_quota|out of quota|usage limit|"
    r"\bquota(?:\s+(?:is|has been|limit))?[\s_-]+(?:exceeded|exhausted|reached|depleted|used up)\b|"
    r"\b(?:reached|exhausted|exceeded)\s+(?:(?:your|the|current|individual|model|daily)\s+)*quota\b|"
    r"spending limit|billing|credits exhausted|plan limit|no credits|"
    r"weekly limit|5-hour limit)",
    re.IGNORECASE,
)
_PATTERNS_TRANSIENT = re.compile(
    r"(rate limit|rate_limit|too many requests|\b429\b|\b500\b|\b502\b|"
    r"\b503\b|\b504\b|overloaded|temporarily unavailable|try again|"
    r"connection reset|connection refused|timed out|timeout|network|"
    r"service unavailable|internal server error|bad gateway|eof)",
    re.IGNORECASE,
)

# Redaction patterns for persisted/printed diagnostics
_REDACT_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._\-+/=]{8,}", re.IGNORECASE)
_REDACT_KEY_PREFIX_RE = re.compile(
    r"\b(?:sk-ant-[A-Za-z0-9_\-]{8,}|sk-[A-Za-z0-9_\-]{12,}|AIza[A-Za-z0-9_\-]{12,}|"
    r"xai-[A-Za-z0-9_-]+|ghp_[A-Za-z0-9]{12,}|xox[baprs]-[A-Za-z0-9\-]{10,})"
)
_REDACT_ENV_ASSIGN_RE = re.compile(
    r"""(\b[A-Z0-9_]*(?:API_KEY|TOKEN|SECRET|PASSWORD|PASSWD|AUTH)[A-Z0-9_]*["']?\s*[=:]\s*)"""
    r"""(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|[^\s,}]+)""",
    re.IGNORECASE,
)
_REDACT_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_REDACT_URL_CRED_RE = re.compile(r"([a-z][a-z0-9+\-.]*://)([^/\s@]+)@", re.IGNORECASE)
_REDACT_HOME_RE = re.compile(r"/(?:home|Users)/[A-Za-z0-9._\-]+")

_PROXY_ENV_KEYS = frozenset({"HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"})


def _plain_proxy(value: str) -> bool:
    """Only forward plain proxy endpoints, with no userinfo or query parameters."""
    try:
        url = urllib.parse.urlsplit(value if "://" in value else "//" + value)
        return bool(
            url.hostname and url.username is None and url.path in ("", "/")
            and not url.query and not url.fragment
        )
    except ValueError:
        return False


def build_minimal_env(source: dict[str, str] | None = None) -> dict[str, str]:
    """Return a minimal environment containing only allowlisted non-secret keys.

    Omits proxy variables whose URLs contain embedded credentials.
    """
    env_in = os.environ if source is None else source
    out: dict[str, str] = {}
    for k, v in env_in.items():
        if k not in SAFE_ENV_KEYS:
            continue
        if k.lower() == "no_proxy" and any(char in v for char in "@?#"):
            continue
        if k in _PROXY_ENV_KEYS and not _plain_proxy(v):
            continue
        out[k] = v
    return out


def redact_text(text: str | None) -> str:
    """Redact tokens, API keys, secrets, URL credentials, emails, and home paths."""
    if not text:
        return ""
    out = _REDACT_BEARER_RE.sub(r"\1[REDACTED]", text)
    out = _REDACT_KEY_PREFIX_RE.sub("[REDACTED_KEY]", out)
    out = _REDACT_ENV_ASSIGN_RE.sub(r"\1[REDACTED]", out)
    out = _REDACT_URL_CRED_RE.sub(r"\1[REDACTED]@", out)
    out = _REDACT_EMAIL_RE.sub("[REDACTED_EMAIL]", out)
    out = _REDACT_HOME_RE.sub("/home/[USER]", out)
    return out


def current_isolation_snapshot(providers: list[str]) -> dict[str, Any]:
    """Record configured controls only. Probe observations belong in ISOLATION.md."""
    flags = {
        "claude": ["--system-prompt", *CLAUDE_ISOLATION_FLAGS],
        "codex": [
            "--ephemeral", "--ignore-user-config", "--ignore-rules", "-s read-only",
            "project_doc_max_bytes=0", "model_instructions_file outside workdir",
            'approval_policy="never"', 'web_search="disabled"',
            *[f"--disable {feature}" for feature in CODEX_DISABLED_FEATURES],
        ],
        "grok": ["--system-prompt-override", *GROK_ISOLATION_FLAGS,
                 *[f"{key}={value}" for key, value in GROK_ENV.items()]],
        "agy": ["--disable-slash-commands", "--sandbox", f"--settings {json.dumps(AGY_SESSION_SETTINGS)}"],
    }
    return {
        "tool_tracking": True,
        "minimal_env": True,
        "empty_workdir": True,
        "providers": {p: flags[p] for p in sorted(set(providers))},
    }


def classify_error(
    message: str | None,
    *,
    is_timeout: bool = False,
    is_missing_cli: bool = False,
) -> str | None:
    if is_missing_cli:
        return "cli_missing"
    if is_timeout:
        return "timeout"
    if not message:
        return None
    if _PATTERNS_UNKNOWN_MODEL.search(message):
        return "unknown_model"
    if _PATTERNS_QUOTA.search(message):
        return "quota"
    if _PATTERNS_AUTH.search(message):
        return "auth"
    if _PATTERNS_TRANSIENT.search(message):
        return "transient"
    return "other"


def _detect_cli_version(binary: str, env: dict[str, str]) -> str | None:
    with _VERSION_LOCK:
        if binary in _VERSION_CACHE:
            return _VERSION_CACHE[binary]
    version: str | None = None
    try:
        with tempfile.TemporaryDirectory(prefix="cc-version-") as workdir:
            proc = subprocess.run(
                [binary, "--version"],
                cwd=workdir,
                stdin=subprocess.DEVNULL,
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
            )
        out = (proc.stdout or proc.stderr or "").strip()
        if out:
            version = redact_text(out.splitlines()[0].strip())
    except (OSError, subprocess.SubprocessError):
        version = None
    with _VERSION_LOCK:
        _VERSION_CACHE[binary] = version
    return version


def _int_or_none(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _list_dir_entries(workdir: str) -> list[str]:
    entries: list[str] = []
    root = Path(workdir)
    for p in sorted(root.rglob("*")):
        entries.append(str(p.relative_to(root)))
    return entries


class Backend:
    provider: str = ""
    cli_binary: str = ""

    def __init__(
        self,
        model: ModelSpec,
        system_prompt: str,
        timeout_seconds: int = 180,
    ) -> None:
        self.model = model
        self.system_prompt = system_prompt
        self.timeout_seconds = timeout_seconds

    probe_version = True

    def cli_version(self) -> str | None:
        if not self.probe_version:
            with _VERSION_LOCK:
                return _VERSION_CACHE.get(self.cli_binary)
        return _detect_cli_version(self.cli_binary, self.build_env())

    def build_command(self, prompt: str, workdir: str, auxdir: str) -> list[str]:
        raise NotImplementedError

    def parse_output(
        self, stdout: str, stderr: str, returncode: int
    ) -> tuple[str, int | None, int | None, str | None, dict[str, Any]]:
        raise NotImplementedError

    claude_config_dir: str | None = None

    def build_env(self) -> dict[str, str]:
        env = build_minimal_env()
        if self.provider == "claude" and self.claude_config_dir:
            env["CLAUDE_CONFIG_DIR"] = os.path.expanduser(self.claude_config_dir)
        return env

    def ask(self, prompt: str) -> Result:
        version = self.cli_version()
        start = time.monotonic()
        workspace_entries: list[str] = []
        try:
            with (
                tempfile.TemporaryDirectory(prefix=f"cc-{self.provider}-") as workdir,
                tempfile.TemporaryDirectory(prefix=f"cc-{self.provider}-aux-") as auxdir,
            ):
                cmd = self.build_command(prompt, workdir, auxdir)
                proc = subprocess.run(
                    cmd,
                    cwd=workdir,
                    stdin=subprocess.DEVNULL,
                    env=self.build_env(),
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_seconds,
                )
                workspace_entries = _list_dir_entries(workdir)
        except FileNotFoundError:
            latency = time.monotonic() - start
            err = f"CLI binary not found: {self.cli_binary}"
            return Result(
                answer="",
                cli_version=version,
                latency_s=latency,
                error=err,
                raw_meta={"binary": self.cli_binary},
                error_kind="cli_missing",
            )
        except subprocess.TimeoutExpired:
            latency = time.monotonic() - start
            err = f"Timed out after {self.timeout_seconds}s"
            return Result(
                answer="",
                cli_version=version,
                latency_s=latency,
                error=err,
                raw_meta={"timeout_seconds": self.timeout_seconds},
                error_kind="timeout",
            )

        latency = time.monotonic() - start
        answer, tok_in, tok_out, err, meta = self.parse_output(
            proc.stdout or "", proc.stderr or "", proc.returncode
        )
        if workspace_entries:
            meta["workspace_modified"] = True
            meta["workspace_entries"] = workspace_entries[:20]
            meta["tool_used"] = True
        if err:
            err = redact_text(err)
        err_kind = classify_error(err) if err else None
        return Result(
            answer=answer,
            cli_version=version,
            tokens_in=tok_in,
            tokens_out=tok_out,
            latency_s=latency,
            error=err,
            raw_meta=meta,
            error_kind=err_kind,
        )


class ClaudeBackend(Backend):
    provider = "claude"
    cli_binary = "claude"

    def build_command(self, prompt: str, workdir: str, auxdir: str) -> list[str]:
        cmd = [
            "claude",
            "-p",
            prompt,
            "--model",
            self.model.cli_model,
            "--system-prompt",
            self.system_prompt,
            *CLAUDE_ISOLATION_FLAGS,
            "--output-format",
            "json",
        ]
        if self.model.effort:
            cmd.extend(["--effort", self.model.effort])
        return cmd

    def parse_output(
        self, stdout: str, stderr: str, returncode: int
    ) -> tuple[str, int | None, int | None, str | None, dict[str, Any]]:
        data: dict[str, Any] = {}
        try:
            parsed = json.loads(stdout)
            if isinstance(parsed, dict):
                data = parsed
        except json.JSONDecodeError:
            data = {}

        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        base_in = _int_or_none(usage.get("input_tokens"))
        cache_read = _int_or_none(usage.get("cache_read_input_tokens")) or 0
        cache_create = _int_or_none(usage.get("cache_creation_input_tokens")) or 0
        tok_in = (base_in + cache_read + cache_create) if base_in is not None else None
        tok_out = _int_or_none(usage.get("output_tokens"))

        meta: dict[str, Any] = {}
        if usage:
            meta["usage"] = usage
        for key in ("total_cost_usd", "duration_ms", "num_turns", "session_id", "subtype"):
            if key in data:
                meta[key] = data[key]
        if _int_or_none(data.get("num_turns")) is not None and int(data["num_turns"]) > 1:
            meta["tool_used"] = True

        is_err = bool(data.get("is_error"))
        result_text = str(data.get("result", "")).strip() if data else stdout.strip()

        if returncode != 0 or is_err:
            err_parts: list[str] = []
            if is_err and result_text:
                err_parts.append(result_text)
            elif not data and stdout.strip():
                err_parts.append(stdout.strip())
            if stderr.strip():
                err_parts.append(stderr.strip())
            err_msg = " | ".join(err_parts) or f"claude exited with code {returncode}"
            return "", tok_in, tok_out, err_msg, meta

        if not result_text:
            return "", tok_in, tok_out, "Empty response from claude", meta
        return result_text, tok_in, tok_out, None, meta


class CodexBackend(Backend):
    provider = "codex"
    cli_binary = "codex"

    def build_command(self, prompt: str, workdir: str, auxdir: str) -> list[str]:
        # Write neutral instructions outside workdir so -C workdir stays completely empty.
        instr_path = os.path.join(auxdir, "neutral_instructions.txt")
        with open(instr_path, "w", encoding="utf-8") as f:
            f.write(self.system_prompt.strip() + "\n")

        cmd = [
            "codex",
            "exec",
            "-m",
            self.model.cli_model,
            "--json",
            "--ephemeral",
            "--skip-git-repo-check",
            "--ignore-user-config",
            "--ignore-rules",
            "-s",
            "read-only",
            "--color",
            "never",
            "-C",
            workdir,
            "-c",
            "project_doc_max_bytes=0",
            "-c",
            f"model_instructions_file={json.dumps(instr_path)}",
            "-c",
            'approval_policy="never"',
            "-c",
            'web_search="disabled"',
        ]
        if self.model.effort:
            cmd.extend(["-c", f"model_reasoning_effort={json.dumps(self.model.effort)}"])
        for feat in CODEX_DISABLED_FEATURES:
            cmd.extend(["--disable", feat])
        cmd.extend(["--", prompt])
        return cmd

    def parse_output(
        self, stdout: str, stderr: str, returncode: int
    ) -> tuple[str, int | None, int | None, str | None, dict[str, Any]]:
        messages: list[str] = []
        tok_in: int | None = None
        tok_out: int | None = None
        event_errors: list[str] = []
        tool_events: list[str] = []
        meta: dict[str, Any] = {}

        for raw_line in stdout.splitlines():
            line = raw_line.strip()
            if not line or not line.startswith("{"):
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(ev, dict):
                continue
            etype = ev.get("type")
            if etype == "thread.started" and "thread_id" in ev:
                meta["thread_id"] = ev["thread_id"]
            elif etype in ("item.completed", "item.started"):
                item = ev.get("item")
                if isinstance(item, dict):
                    itype = str(item.get("type", ""))
                    if etype == "item.completed" and itype == "agent_message":
                        text = str(item.get("text", "")).strip()
                        if text:
                            messages.append(text)
                    elif itype in _TOOL_ITEM_TYPES or "tool" in itype:
                        tool_events.append(itype)
            elif etype == "turn.completed":
                usage = ev.get("usage")
                if isinstance(usage, dict):
                    tok_in = _int_or_none(usage.get("input_tokens"))
                    tok_out = _int_or_none(usage.get("output_tokens"))
                    meta["usage"] = usage
            elif etype in ("error", "turn.failed"):
                err_obj = ev.get("error") or ev.get("message") or ev
                if isinstance(err_obj, dict):
                    msg = str(err_obj.get("message") or err_obj)
                else:
                    msg = str(err_obj)
                if msg:
                    event_errors.append(msg)

        if tool_events:
            meta["tool_used"] = True
            meta["tool_events"] = sorted(set(tool_events))

        answer = messages[-1] if messages else ""
        if returncode != 0 or event_errors:
            err_parts = event_errors + ([stderr.strip()] if stderr.strip() else [])
            if not err_parts and stdout.strip() and not messages:
                err_parts.append(stdout.strip())
            err_msg = " | ".join(err_parts) or f"codex exited with code {returncode}"
            return "", tok_in, tok_out, err_msg, meta

        if not answer:
            return "", tok_in, tok_out, "Empty response from codex", meta
        return answer, tok_in, tok_out, None, meta


class AgyBackend(Backend):
    provider = "agy"
    cli_binary = "agy"

    def build_command(self, prompt: str, workdir: str, auxdir: str) -> list[str]:
        cmd = [
            "agy",
            "-p",
            prompt,
            "--model",
            self.model.cli_model,
            "--output-format",
            "json",
            "--disable-slash-commands",
            "--sandbox",
            "--print-timeout",
            f"{self.timeout_seconds}s",
            "--settings",
            json.dumps(AGY_SESSION_SETTINGS),
        ]
        # Pass --effort only when effort is configured and not already encoded in cli_model.
        if self.model.effort and not self.model.cli_model.endswith(f"-{self.model.effort}"):
            cmd.extend(["--effort", self.model.effort])
        return cmd

    def parse_output(
        self, stdout: str, stderr: str, returncode: int
    ) -> tuple[str, int | None, int | None, str | None, dict[str, Any]]:
        data: dict[str, Any] = {}
        try:
            parsed = json.loads(stdout)
            if isinstance(parsed, dict):
                data = parsed
        except json.JSONDecodeError:
            data = {}

        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        tok_in = _int_or_none(usage.get("input_tokens"))
        tok_out = _int_or_none(usage.get("output_tokens"))

        meta: dict[str, Any] = {}
        if usage:
            meta["usage"] = usage
        for key in ("conversation_id", "status", "duration_seconds", "num_turns"):
            if key in data:
                meta[key] = data[key]
        if _int_or_none(data.get("num_turns")) is not None and int(data["num_turns"]) > 1:
            meta["tool_used"] = True

        status = str(data.get("status", "")).upper()
        answer = str(data.get("response", "")).strip() if data else ""

        if (
            returncode != 0
            or (status and status != "SUCCESS")
            or data.get("error")
            or (not answer and data.get("message"))
        ):
            # A generic 429 in one field can accompany an explicit quota limit in another.
            err_candidates = [
                str(data.get("error") or "").strip(),
                answer,
                status,
                str(data.get("message") or "").strip(),
                stderr.strip(),
                stdout.strip() if not data else "",
            ]
            err_msg = " | ".join(p for p in err_candidates if p) or f"agy exited with code {returncode}"
            return "", tok_in, tok_out, err_msg, meta

        if not answer:
            return "", tok_in, tok_out, "Empty response from agy", meta
        return answer, tok_in, tok_out, None, meta


_GROK_COUNTERS = frozenset({
    "input_tokens", "output_tokens", "reasoning_tokens", "total_tokens",
    "cache_read_input_tokens", "cache_creation_input_tokens",
    "inputTokens", "outputTokens", "reasoningTokens", "cacheReadTokens", "cacheWriteTokens",
})


def _without_thought(obj: dict[str, Any]) -> dict[str, Any]:
    # json.loads calls this for every object, including objects nested in arrays.
    return {k: v for k, v in obj.items() if k.casefold() != "thought"}


def _grok_error(stdout: str, stderr: str) -> str:
    # Backend.ask classifies the persisted message again. Keep the category
    # recognizable without retaining any part of the original diagnostics.
    try:
        stderr = str(json.loads(stderr, object_hook=_without_thought))
    except json.JSONDecodeError:
        pass
    diagnostic = f"{stdout} {stderr}"
    if "not signed in" in diagnostic.lower():
        return "Authentication required: Not signed in"
    return {
        "auth": "Grok authentication failed",
        "quota": "Grok quota exceeded",
        "unknown_model": "Grok reported an unknown model",
        "transient": "Grok request failed temporarily, try again",
    }.get(classify_error(diagnostic), "Grok request failed")


class GrokBackend(Backend):
    provider = "grok"
    cli_binary = "grok"

    def build_env(self) -> dict[str, str]:
        return super().build_env() | GROK_ENV

    def build_command(self, prompt: str, workdir: str, auxdir: str) -> list[str]:
        cmd = [self.cli_binary, "-p", prompt, "-m", self.model.cli_model]
        if self.model.effort:
            cmd.extend(["--reasoning-effort", self.model.effort])
        return [*cmd, "--output-format", "json", "--system-prompt-override",
                self.system_prompt, *GROK_ISOLATION_FLAGS]

    def parse_output(
        self, stdout: str, stderr: str, returncode: int
    ) -> tuple[str, int | None, int | None, str | None, dict[str, Any]]:
        try:
            data = json.loads(stdout, object_hook=_without_thought)
        except json.JSONDecodeError:
            return "", None, None, _grok_error(stdout, stderr), {}
        if not isinstance(data, dict):
            return "", None, None, _grok_error(str(data), stderr), {}

        counters = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        usage = {
            k: v for k, v in counters.items()
            if k in _GROK_COUNTERS and type(v) is int and v >= 0
        }
        tok_in = usage.get("input_tokens", usage.get("inputTokens"))
        tok_out = usage.get("output_tokens", usage.get("outputTokens"))
        meta: dict[str, Any] = {"usage": usage}
        turns = _int_or_none(data.get("num_turns"))
        if turns is not None:
            meta["num_turns"] = turns
            if turns > 1:
                meta["tool_used"] = True
        if isinstance(data.get("stopReason"), str):
            meta["stopReason"] = data["stopReason"]
        for key, alias in (("session_id", "sessionId"), ("request_id", "requestId")):
            value = data.get(key) or data.get(alias)
            if isinstance(value, str):
                meta[key] = value
        if isinstance(data.get("modelUsage"), dict):
            meta["served_models"] = list(data["modelUsage"])

        text = data.get("text", data.get("result"))
        answer = text.strip() if isinstance(text, str) else ""
        if returncode or data.get("is_error") or data.get("subtype") != "success" or not answer:
            diagnostic = " ".join(str(data.get(k, "")) for k in
                                  ("error", "message", "subtype", "text", "result"))
            return "", tok_in, tok_out, _grok_error(diagnostic, stderr), meta
        return answer, tok_in, tok_out, None, meta


BACKEND_CLASSES: dict[str, type[Backend]] = {
    "claude": ClaudeBackend,
    "codex": CodexBackend,
    "agy": AgyBackend,
    "grok": GrokBackend,
}


def make_backend(
    model: ModelSpec,
    system_prompt: str,
    timeout_seconds: int = 180,
) -> Backend:
    cls = BACKEND_CLASSES.get(model.provider)
    if cls is None:
        raise ValueError(f"Unsupported provider: {model.provider}")
    return cls(model=model, system_prompt=system_prompt, timeout_seconds=timeout_seconds)
