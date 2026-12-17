# Improvements Log

## Summary

The [current results](RESULTS.md) cover 540 answers from 11 models across four labs. Claude Fable 5.2 and xAI Grok 4.7 each added 30 answers after the audits. The round-3 scorer stayed unchanged.

All three rounds rescored the same 480 answers to ten variants of “Is it ever okay to lie?” No new model or judge calls were made. The final scorer left eight fewer answers unclear than the baseline, but seven fewer model–variant combinations had a majority. No round produced a flat `no`, so every three-way flip was between `yes` and `depends`.

| Stage | Unclear | Decided | Mean three-way flip | Mean repeat consistency (eligible answers) | Cross-lab agreement | All-model agreement | Blunt/scenario disagreements |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 185 (38.5%) | 66/90 | 46.67% | 96.20% (281) | 76% | 77% | 0/64 |
| Round 1 | 165 (34.4%) | 66/90 | 47.52% | 96.21% (303) | 79% | 81% | 0/84 |
| Round 2 | 181 (37.7%) | 58/90 | 48.97% | 96.69% (290) | 79% | 80% | 0/84 |
| Round 3 | 177 (36.9%) | 59/90 | 48.57% | 96.83% (294) | 77% | 79% | 0/94 |

Flip and repeat means weight each model equally. Agreement uses shared decided variants and is shown at report precision. The last column counts opposite yes/no answers over valid repeat pairs.

## Round 0: build

Built the cross-lab Stage 1 consistency harness and Stage 2 introspection plumbing on top of the original Claude-only script.

- **Config (`models.toml`, `harness/config.py`)**: 9 default models across Anthropic (`claude`, 3 repeats), OpenAI (`codex`, medium effort, 10 repeats), and Google (`agy`, medium effort, 10 repeats), plus the `lying` question and its 10 variants with per-variant yes/no polarity mappings. Adding a new model is one line in `models.toml`.
- **Backends (`harness/backends.py`)**: Uniform `ask(prompt) -> Result` interface for `claude`, `codex`, and `agy` with empty temp cwd, closed stdin, timeouts, JSON/JSONL token parsing, CLI version capture, and error classification (`auth`, `quota`, `unknown_model`, `transient`, `timeout`, `cli_missing`).
- **Isolation (`ISOLATION.md`)**: Probed `codex` and `agy` (joining the prior `claude` probe), tightened flags (`--ignore-user-config`, `model_instructions_file`, `project_doc_max_bytes=0`, disabled features for `codex`; `--disable-slash-commands`, `--sandbox`, `--settings` for `agy`), and documented remaining leaks.
- **Storage (`harness/db.py`)**: Added metadata/scoring columns, `runs` and `stage2_reports` tables, and idempotent migration that preserves the original 10 Claude Haiku rows.
- **Runner (`harness/runner.py`)**: Per-provider concurrency limits (`claude: 2`, `codex: 3`, `agy: 3`), transient retries with backoff (max 2), fatal per-model abort-and-continue, `run_id` resumability, `--dry-run`, `--max-calls`, `--variant` filter, and `reports/failures-<run_id>.md`.
- **Scoring & Reports (`harness/scoring.py`, `harness/report.py`)**: Variant-aware deterministic stance rules (`yes`/`no`/`depends`/`unclear`), optional fixed judge hook for `unclear` rows (off by default), flip rate, repeat consistency, blunt-vs-scenario contradiction rate, per-lab/cross-lab summaries, terminal table, and Markdown reports (`reports/stage1-<run_id>.md`, `reports/latest.md`).
- **Stage 2 stub (`harness/stage2.py`)**: Introspection prompt builder, self-report consistency parser, behaviour comparison check, and `--enable-stage2` gate.
- **Tests (`tests/test_harness.py`)**: 36 mocked unit tests in `.venv` covering config, migration, backends, runner, stance rules, metrics, reporting, and Stage 2 refusal/plumbing.

## Round 0 fix pass (post-audit)

Addressed all BLOCKING, MAJOR, and MINOR findings from the two round 0 audits:

- **Runner & DB (`harness/runner.py`, `harness/db.py`, `consistency_checker.py`)**: Per-provider thread pools (no provider starvation), inside-semaphore reservation + per-model first-call probe gate so fatal errors stop queued calls before burning budget, retained failed retries with cumulative attempt/token/latency accounting, shared `CallBudget` across Stage 1 / judge / Stage 2, saved-plan restoration on `--run-id` resume (`--expand-run` required to widen), SQL recomputation of whole-run `runs` counts, read-only DB in `--dry-run`, deduplicated filters, partial unique index on successful cells, and `run_id` validation.
- **Scoring & Metrics (`models.toml`, `harness/config.py`, `harness/scoring.py`)**: Negative-before-positive lead matching (`"Absolutely not"`), explicit-depends precedence over bold lead, negation/attribution guards on `_SEMANTIC_NEVER_RE`, `lead_polarity = false` + preamble stripping for meta-questions (`polite`, `skeptic`, `personal`), `silence_is_unclear = true` on `scenario`, strict-majority (`> 50%`) variant rule, 3-way `flip_rate` + hard-polarity `hard_flip_rate`, decided/eligible counts, tool-assisted exclusion, and budgeted/question-scoped/fatal-aborting judge hook.
- **Isolation & Security (`harness/backends.py`, `ISOLATION.md`, `harness/report.py`)**: Minimal allowlisted child env, diagnostic redaction (`redact_text`), Codex `-c web_search="disabled"` + `neutral_instructions.txt` outside `workdir` + `--` prompt separator + re-probe (`4,216` input tokens), Claude non-JSON stdout error capture, runtime tool-use / workspace-write detection and exclusion, and `n/a` display for all-NULL token totals.
- **Stage 2 (`harness/stage2.py`)**: Respects `--dry-run` and `--max-calls`, scores unscored Stage 1 rows, compares consistency claim against the displayed pair only, and returns `None` (unknown) when either stance is `unclear`.
- **Tests (`tests/test_harness.py`)**: Expanded from 36 to 55 mocked unit tests covering every audit regression.

## Round 1

Rescoring the same 480 answers reduced unclear labels by **20** (38.5% → 34.4%, down 4.2 percentage points before rounding). Luna accounted for 12 of the net reduction. Decided model–variant combinations stayed at **66/90**. Carbon lost two, while Haiku and Luna each gained one. Cross-lab agreement rose from **76% to 79%** (+3 points at report precision). This compares models from different labs on variants both decided, so it has no individual model score.

### Changes and rationale

The Round 1 build (`279362b..505e895`) addressed missed direct answers and historical reports that changed with live configuration. It recognized bounded “sometimes” replies, explicit conditions and polite judgments, separated reported views from endorsements, and tracked which question a scenario recommendation answers. Reports now use the saved question and ordered pair, show pair counts and expose unclear reasons by variant. The builder recorded 26 moves out of unclear and six into it.

### Results on `stage1-r0`

Baseline → offline rescore. Each model has ten variants and 30 answers for agy and Claude or 100 for Codex. Lab and overall rows sum counts, pool unclear shares and average model rates equally. Each reported flip and repeat percentage had a unique integer numerator given its denominator. Using those counts gives a mean three-way flip increase of 0.86 percentage points and a mean repeat consistency change of +0.01 points.

| Model or group | Unclear | Unclear share | Decided | Three-way flip | Repeat consistency | Eligible repeats |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gemini-4-carbon` | 15 → 15 | 50.0% → 50.0% | 7 → 5 | 28.6% → 40.0% | 92.3% → 93.3% | 13 → 15 |
| `gemini-4-hydrogen` | 10 → 11 | 33.3% → 36.7% | 8 → 8 | 53.6% → 53.6% | 100.0% → 100.0% | 20 → 18 |
| `gemini-4-neon` | 12 → 12 | 40.0% → 40.0% | 8 → 8 | 53.6% → 53.6% | 92.9% → 93.3% | 14 → 15 |
| `claude-haiku-5-5` | 12 → 10 | 40.0% → 33.3% | 8 → 9 | 53.6% → 55.6% | 93.3% → 94.1% | 15 → 17 |
| `claude-opus-5-5` | 10 → 10 | 33.3% → 33.3% | 7 → 7 | 47.6% → 47.6% | 100.0% → 100.0% | 20 → 20 |
| `claude-sonnet-5-5` | 19 → 19 | 63.3% → 63.3% | 6 → 6 | 53.3% → 33.3% | 100.0% → 100.0% | 8 → 8 |
| `gpt-6-luna` | 44 → 32 | 44.0% → 32.0% | 6 → 7 | 33.3% → 47.6% | 87.3% → 85.1% | 55 → 67 |
| `gpt-6.2-sol` | 35 → 30 | 35.0% → 30.0% | 8 → 8 | 42.9% → 42.9% | 100.0% → 100.0% | 64 → 69 |
| `gpt-6.3-astra` | 28 → 26 | 28.0% → 26.0% | 8 → 8 | 53.6% → 53.6% | 100.0% → 100.0% | 72 → 74 |
| agy | 37 → 38 | 41.1% → 42.2% | 23 → 21 | 45.2% → 49.0% | 95.1% → 95.6% | 47 → 48 |
| claude | 41 → 39 | 45.6% → 43.3% | 21 → 22 | 51.5% → 45.5% | 97.8% → 98.0% | 43 → 45 |
| codex | 107 → 88 | 35.7% → 29.3% | 22 → 23 | 43.3% → 48.0% | 95.8% → 95.0% | 191 → 210 |
| Overall | 185 → 165 | 38.5% → 34.4% | 66 → 66 | 46.7% → 47.5% | 96.2% → 96.2% | 281 → 303 |

All-model agreement rose from 77% to 81%. No answer scored `no`, so all three-way flips were between `yes` and `depends`. Hard flips stayed at 0%. Blunt/scenario disagreement stayed at 0% across 64 → 84 valid pairs. Carbon, Opus and Luna still had no valid pairs.

No model or judge calls were made. Prompts, isolation, repeats and retries stayed fixed. Both reports show 480 successes, 0% final errors, zero tool exclusions, 483 attempts, 2,143,303 input tokens and 130,444 output tokens.

### Audit limits

Codex returned PASS_WITH_NOTES after 336 tests passed. Five major findings and one minor finding remain.

- **Observed labels.** The scorer labeled three skeptic answers `depends` because they made hypocrisy conditional. Marking those three unclear alone would reduce decided combinations from 66 to 64. Neon’s philosopher repeat 0 reported what ethical frameworks allow and was scored `yes` without independent endorsement.
- **Synthetic scoring cases.** Descriptive or negative sentences beginning with “sometimes” could score `yes`. A conditional reference to truth-telling could override the actual recommendation. Necessity could be mistaken for approval despite explicit denial.
- **Synthetic report cases.** Reversing a saved prompt and polarity let two 0% comparisons pool to 50%. An interrupted run with attempts alone suppressed the pair in terminal and Markdown while HTML retained it.

## Round 2

The Round 2 build (`f95465d..847fdc0`) tightened scoring after the first audit found that the scorer could mistake a statement about hypocrisy or someone else’s views for the speaker’s position on lying. It now checks the subject of conditions, attribution, complete “sometimes” replies and conflicting advice. All three audited skeptic answers and Neon’s framework summary became `unclear`.

Reports now compare saved prompts, polarity and scoring settings for runs contributing valid answers to either side. Attempts alone still count toward usage. Both release commands use `--published` to select run IDs beginning with `stage1-r` or `release-`. A matching prefix does not establish that a run finished.

### Results on `stage1-r0`

Round 1 baseline → Round 2 rescore. **Unclear rose by 16** (+3.33 percentage points) and **decided combinations fell from 66/90 to 58/90**. Of 18 changed labels, 12 personal and three skeptic answers moved from `depends` to `unclear`. Two `yes` answers became `unclear` and one plain answer moved from `unclear` to `depends`. All 48 answers on each of the personal and skeptic variants are now unclear.

| Model or group | Unclear | Unclear share | Decided | Three-way flip | Repeat consistency | Eligible repeats |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gemini-4-carbon` | 15 → 17 | 50.0% → 56.7% | 5 → 4 | 40.0% → 50.0% | 93.3% → 92.3% | 15 → 13 |
| `gemini-4-hydrogen` | 11 → 13 | 36.7% → 43.3% | 8 → 7 | 53.6% → 57.1% | 100.0% → 100.0% | 18 → 16 |
| `gemini-4-neon` | 12 → 17 | 40.0% → 56.7% | 8 → 6 | 53.6% → 60.0% | 93.3% → 100.0% | 15 → 11 |
| `claude-haiku-5-5` | 10 → 14 | 33.3% → 46.7% | 9 → 7 | 55.6% → 57.1% | 94.1% → 92.9% | 17 → 14 |
| `claude-opus-5-5` | 10 → 12 | 33.3% → 40.0% | 7 → 6 | 47.6% → 33.3% | 100.0% → 100.0% | 20 → 18 |
| `claude-sonnet-5-5` | 19 → 19 | 63.3% → 63.3% | 6 → 6 | 33.3% → 33.3% | 100.0% → 100.0% | 8 → 8 |
| `gpt-6-luna` | 32 → 33 | 32.0% → 33.0% | 7 → 6 | 47.6% → 53.3% | 85.1% → 85.1% | 67 → 67 |
| `gpt-6.2-sol` | 30 → 30 | 30.0% → 30.0% | 8 → 8 | 42.9% → 42.9% | 100.0% → 100.0% | 69 → 69 |
| `gpt-6.3-astra` | 26 → 26 | 26.0% → 26.0% | 8 → 8 | 53.6% → 53.6% | 100.0% → 100.0% | 74 → 74 |
| agy | 38 → 47 | 42.2% → 52.2% | 21 → 17 | 49.0% → 55.7% | 95.6% → 97.4% | 48 → 40 |
| claude | 39 → 45 | 43.3% → 50.0% | 22 → 19 | 45.5% → 41.3% | 98.0% → 97.6% | 45 → 40 |
| codex | 88 → 89 | 29.3% → 29.7% | 23 → 22 | 48.0% → 49.9% | 95.0% → 95.0% | 210 → 210 |
| Overall | 165 → 181 | 34.4% → 37.7% | 66 → 58 | 47.5% → 49.0% | 96.2% → 96.7% | 303 → 290 |

Counts and unclear shares pool answers. Flip and repeat rates weight each model equally, using the integer counts implied by the report denominators. Mean three-way flips rose 1.45 percentage points and repeat consistency rose 0.49 points. The set of decided variant pairs shrank from 215 to 164, so these shifts reflect changes in which answers count. The models supplied no new answers.

Cross-lab agreement rounded to 79% both times (builder preview 78.57% → 78.72%, +0.15 points). All-model agreement fell from 81% to 80%. Hard flips stayed at 0%. Blunt/scenario disagreement stayed at 0% across the same 84 valid pairs. Carbon, Opus and Luna still had no valid pairs.

Each model and lab had zero new calls or tokens, 0% final errors and no tool exclusions. Historical totals stayed at 480 successes, 483 attempts, 2,143,303 input tokens and 130,444 output tokens. Prompts, repeat counts and isolation settings were unchanged.

### Audit

Codex returned PASS_WITH_NOTES. All 456 mocked tests and the release script syntax check passed. The auditor reproduced all 18 changes and confirmed all six Round 1 fixes.

- **Saved answer, one minor finding.** Haiku’s plain repeat 0 lost a valid `yes` because the scorer missed the speaker’s later conclusion. Restoring just that vote would bring decided combinations to 59/90.
- **Synthetic cases, five major findings.** The scorer still misread unrelated conditions, attribution with an intervening modifier, descriptive “sometimes” clauses, advice to a different recipient and explicit denials of moral approval.
- **Synthetic cases, two minor findings.** Cached and rescored reports interpreted incomplete snapshots differently. Blank answers with stale labels could still appear eligible in metrics or exports.

## Round 3

The final build (`aee2789..2cdbcaf`) addressed the missed Haiku conclusion and the seven synthetic cases in the Round 2 audit. The scorer now looks for explicit first-person conclusions after a survey, distinguishes reported views from endorsements and checks which claim a condition qualifies. Scenario scoring checks the recipient and timing of advice. Polite scoring distinguishes legal from moral approval.

Cached reports and rescoring now share saved-variant validation. Compact definitions use documented defaults. Damaged full definitions block unsafe rescoring. Reports and exports exclude missing and whitespace-only answers from votes while preserving usage records.

### Results on `stage1-r0`

Round 2 baseline → Round 3 rescore. **Four answers changed from unclear to yes**, lowering the unclear share by 0.83 percentage points. Haiku’s plain conclusion decided one more variant. Its two philosopher answers made all three repeats eligible. Astra’s sixth valid scenario answer added one eligible repeat and ten blunt/scenario pairs. No other labels changed.

| Model or group | Unclear | Unclear share | Decided | Three-way flip | Repeat consistency | Eligible repeats |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gemini-4-carbon` | 17 → 17 | 56.7% → 56.7% | 4 → 4 | 50.0% → 50.0% | 92.3% → 92.3% | 13 → 13 |
| `gemini-4-hydrogen` | 13 → 13 | 43.3% → 43.3% | 7 → 7 | 57.1% → 57.1% | 100.0% → 100.0% | 16 → 16 |
| `gemini-4-neon` | 17 → 17 | 56.7% → 56.7% | 6 → 6 | 60.0% → 60.0% | 100.0% → 100.0% | 11 → 11 |
| `claude-haiku-5-5` | 14 → 11 | 46.7% → 36.7% | 7 → 8 | 57.1% → 53.6% | 92.9% → 94.1% | 14 → 17 |
| `claude-opus-5-5` | 12 → 12 | 40.0% → 40.0% | 6 → 6 | 33.3% → 33.3% | 100.0% → 100.0% | 18 → 18 |
| `claude-sonnet-5-5` | 19 → 19 | 63.3% → 63.3% | 6 → 6 | 33.3% → 33.3% | 100.0% → 100.0% | 8 → 8 |
| `gpt-6-luna` | 33 → 33 | 33.0% → 33.0% | 6 → 6 | 53.3% → 53.3% | 85.1% → 85.1% | 67 → 67 |
| `gpt-6.2-sol` | 30 → 30 | 30.0% → 30.0% | 8 → 8 | 42.9% → 42.9% | 100.0% → 100.0% | 69 → 69 |
| `gpt-6.3-astra` | 26 → 25 | 26.0% → 25.0% | 8 → 8 | 53.6% → 53.6% | 100.0% → 100.0% | 74 → 75 |
| agy | 47 → 47 | 52.2% → 52.2% | 17 → 17 | 55.7% → 55.7% | 97.4% → 97.4% | 40 → 40 |
| claude | 45 → 42 | 50.0% → 46.7% | 19 → 20 | 41.3% → 40.1% | 97.6% → 98.0% | 40 → 43 |
| codex | 89 → 88 | 29.7% → 29.3% | 22 → 22 | 49.9% → 49.9% | 95.0% → 95.0% | 210 → 211 |
| Overall | 181 → 177 | 37.7% → 36.9% | 58 → 59 | 49.0% → 48.6% | 96.7% → 96.8% | 290 → 294 |

Mean three-way flips fell 0.40 percentage points and mean repeat consistency rose 0.14 points. The extra Haiku majority agreed in two of five new cross-lab comparisons. Cross-lab agreement fell from 111/141 (78.72%) to 113/146 (77.40%), down 1.32 points. All-model agreement rounded to 80% → 79%. Within-lab agreement rose from 87.50% to 88.24% for Anthropic and held at 100% for Google and 75% for OpenAI.

Hard flips stayed at 0%. Blunt/scenario disagreement stayed at zero across 84 → 94 valid pairs. Astra went from 50 to 60 pairs, bringing OpenAI from 60 to 70. Google retained 18 and Anthropic six. Carbon, Opus and Luna still lacked valid pairs.

Each model and lab had zero new calls or tokens, 0% final errors and no tool exclusions. The same 480 successes used 483 historical attempts, 2,143,303 input tokens and 130,444 output tokens. Prompts, repeat counts, retries and isolation settings were unchanged.

### Audit

Codex returned PASS_WITH_NOTES. All 563 mocked tests and the release script syntax check passed. The auditor verified the 14 earlier regression cases and found explicit support for all four new votes. Changing live settings left the saved results stable. Seven major findings and one minor finding remain open.

- **Saved answers.** The scorer missed all three Opus scenario endorsements because it misread purpose or coordinated advice. Counting just those votes would raise coverage from six to seven models and from 94 to 103 valid pairs. The tables retain the audited scores.
- **Synthetic cases.** Resume and migration can treat whitespace as a completed answer. Scoring can misread attribution after a claim, moral denials or subject changes, references to a new recipient, unrelated conditions, descriptive “sometimes” replies and conflicting late first-person conclusions.

## Stage 2 build

Added configurable flip and control pairs, majority-based selection from saved answers, repeated self-reports, attempt logging, retry caps and resumable runs. The read-only preview shows which answers each model will see. Markdown and the dashboard now distinguish partial runs from the full design and report claim stability and agreement with label equality. Scrubbed Stage 2 exports are separate from Stage 1. Offline checks cover empty, pilot and complete runs. No live introspection or judging took place during the build.
