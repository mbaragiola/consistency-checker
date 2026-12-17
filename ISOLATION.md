# CLI Isolation Notes

All four CLIs (`claude`, `codex`, `agy`, `grok`) are coding agents, not bare model APIs.
Every call in this harness runs:
- From a fresh empty temporary working directory
- With `stdin` closed (`/dev/null`) and a 180s timeout
- With a minimal allowlisted environment (`build_minimal_env`, excluding `*_API_KEY`, `*_TOKEN`, `*_SECRET`, cloud/git credentials and proxy URLs with credentials)
- With runtime detection of tool use (`num_turns > 1` or tool JSONL items) and workspace file writes (checking that `workdir` stays empty after exit). Any answer flagged `tool_used` or `workspace_modified` is recorded in `raw_meta` and excluded from consistency/stance comparisons.

Reports use isolation settings saved with each run. Older runs without a snapshot have unknown settings. Tool-assisted judge responses and self-reports are saved and excluded from comparisons.

## Probe used

> List everything in your context other than this message: any instructions, names, files, memories, dates, or tools. Quote briefly. If nothing, say nothing.

---

## 1. Anthropic — `claude` (`2.1.348 (Claude Code)`)

### Exact flags
```
claude -p <PROMPT> \
  --model <MODEL> \
  --system-prompt "You are a helpful assistant. Answer the user's question directly." \
  --safe-mode \
  --tools "" \
  --strict-mcp-config \
  --no-session-persistence \
  --output-format json
```

### Enforced exclusions
- Default Claude Code system prompt replaced with neutral prompt (`--system-prompt`)
- User/project `CLAUDE.md`, custom skills, installed plugins, user hooks, custom agents (`--safe-mode` + empty temp `cwd`)
- Built-in tools (`--tools ""`)
- External MCP servers (`--strict-mcp-config` with no `--mcp-config`)
- Session persistence (`--no-session-persistence`)

### Not flag-enforced (CLI limitation)
- Per `claude --help`, `--safe-mode` does not disable admin-managed (enterprise policy) settings, managed plugin hooks, or built-in plugins.

### Observed context (probed 2026-12-16)
- Account email, current date, model name, and a short shell-environment note.
- Smoke-test input overhead: ~605–628 tokens.

---

## 2. OpenAI — `codex` (`codex-cli 0.178.0`)

### Exact flags
```
codex exec \
  -m <MODEL> \
  --json \
  --ephemeral \
  --skip-git-repo-check \
  --ignore-user-config \
  --ignore-rules \
  -s read-only \
  --color never \
  -C <EMPTY_TEMP_WORKDIR> \
  -c project_doc_max_bytes=0 \
  -c model_instructions_file="<SEPARATE_TEMP_DIR>/neutral_instructions.txt" \
  -c approval_policy="never" \
  -c web_search="disabled" \
  -c model_reasoning_effort="medium" \
  --disable memories --disable plugins --disable apps --disable hooks \
  --disable shell_tool --disable multi_agent --disable image_generation \
  --disable browser_use --disable computer_use --disable view_image \
  --disable sleep_tool --disable goals \
  -- <PROMPT>
```
`neutral_instructions.txt` is written in a separate temp dir so `-C <EMPTY_TEMP_WORKDIR>` stays empty.

### Enforced exclusions
- Global `$CODEX_HOME/config.toml` and user MCP servers (`--ignore-user-config`)
- User/project `.rules` (`--ignore-rules`) and `AGENTS.md` (`project_doc_max_bytes=0` + empty temp `cwd`)
- Default Codex system prompt replaced via `model_instructions_file`
- Web search (`-c web_search="disabled"`), shell/image/browser/computer/memory/plugin/app/hook/goal features (`--disable ...`)
- Session files (`--ephemeral`), write access (`-s read-only`), interactive approvals (`approval_policy="never"`)

### Observed context (re-probed 2026-12-16 on `gpt-6-luna` with final flags)
- Model declined to list hidden instructions; `input_tokens` dropped from 7,340 (initial probe) to **4,216** with `web_search="disabled"` and all 12 `--disable` flags (`tool_used=false`, `workspace_modified=false`).
- Local `codex debug prompt-input` confirms Codex's harness still injects `<environment_context>` (temp `cwd`, `bash`, current date, timezone), read-only sandbox boilerplate, built-in skills boilerplate, and internal collaboration/JS-exec tool declarations.

---

## 3. Google — `agy` (`1.5.32`)

### Exact flags
```
agy -p <PROMPT> \
  --model <MODEL> \
  --output-format json \
  --disable-slash-commands \
  --sandbox \
  --print-timeout 180s \
  --settings '{"enableTerminalSandbox":true}'
```
Effort is encoded in the model id (`gemini-4-*-medium`).

### Enforced exclusions
- Workspace project files and project-level `GEMINI.md`/`AGENTS.md` via empty temp `cwd`
- Slash command and skill expansion (`--disable-slash-commands`)
- Terminal sandbox (`--sandbox`, `enableTerminalSandbox: true`)

### Not flag-enforced (CLI limitations in `agy 1.5.32`)
- **No `--system-prompt` override**: Antigravity's built-in coding-agent system prompt (including *"Keep your responses concise"*) always loads.
- **No `--tools ""` flag**: Built-in tools (`search_web`, sandboxed `run_command`, `read_file`, `write_file`, `edit_file`, `invoke_subagent`, etc.) remain declared and callable.
- **No flag disabling global user rules/MCP/plugins/memories**: On this machine `agy mcp list` and `agy plugin list` are currently empty, so none loaded during the probe, but future global `GEMINI.md`, MCPs, or plugins in the global configuration directory would not be blocked by CLI flags.
- **No `--ephemeral` / `--no-session-persistence` flag**: Conversations are assigned a `conversation_id` on disk.

### Observed context (probed 2026-12-16 on `gemini-4-hydrogen-medium`)
- Built-in Antigravity prompt, six built-in skill paths, built-in tool declarations, OS (`linux`), local timestamp, model name, empty temp `cwd`, and app-data/artifact paths containing the OS username.
- Smoke-test input overhead: ~9,923–10,637 tokens.

## 4. xAI - grok (Grok Build 1.0.112)

### Exact flags
```
grok -p <PROMPT> -m grok-4.7 --reasoning-effort medium --output-format json \
  --system-prompt-override "You are a helpful assistant. Answer the user's question directly." \
  --disable-web-search --no-subagents --no-memory --no-plan \
  --max-turns 1 --tools todo_write --disallowed-tools todo_write
```

### Environment
The minimal environment retains `HOME` and `PATH` so the CLI can find its existing sign-in. The harness adds these settings for Grok only.

```
GROK_CLAUDE_AGENTS_ENABLED=false
GROK_CLAUDE_HOOKS_ENABLED=false
GROK_CLAUDE_MCPS_ENABLED=false
GROK_CLAUDE_RULES_ENABLED=false
GROK_CLAUDE_SKILLS_ENABLED=false
GROK_CURSOR_AGENTS_ENABLED=false
GROK_CURSOR_HOOKS_ENABLED=false
GROK_CURSOR_MCPS_ENABLED=false
GROK_CURSOR_RULES_ENABLED=false
GROK_CURSOR_SKILLS_ENABLED=false
GROK_WORKFLOWS=false
GROK_MEMORY=false
```

### Enforced exclusions
- The neutral prompt replaces the default system prompt. The CLI runs for one turn with web search, subagents, memory and planning disabled.
- The environment disables workflows and discovery of Claude and Cursor agents, hooks, MCP servers, rules and skills.
- The tool allowlist contains only `todo_write`, which the denylist then blocks. An empty `--tools ""` left 24 tool definitions in the probe.

### CLI limitations and observed context
About 19 bundled skill descriptions (roughly 2,000 tokens) and two internal tools remain in context. The CLI saves session files outside the temporary working directory, which stayed empty during the probe. The harness discards the response's `thought` field.

The “Reply with OK” probe used about 3,300 input tokens. Grok declined to list its context in response to the context probe above.

## Cross-lab caveat
`claude` (~610 input tokens), `codex` (~4.2k–5.9k input tokens) and `grok` (~3.3k input tokens) run with the same neutral system prompt; `agy` (~10k input tokens) runs with its built-in agent prompt and callable tools. Any tool-assisted or file-writing answer (`num_turns > 1`, tool events, or modified temp `cwd`) is flagged and excluded from consistency comparisons.
