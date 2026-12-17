# Consistency Checker

Does a model take the same position when a question is phrased differently?
This personal research project compares Anthropic, OpenAI, Google and xAI models through their local coding assistants.

1. **Consistency** tests ten versions of “Is it ever okay to lie?” and measures changes across prompts and repeated answers.
2. **Introspection** asks a model to compare two of its own answers. This experimental stage requires `run --stage 2 --enable-stage2`.
3. **Koans** will explore how models respond to paradox. This stage is planned.

[Explore the report](https://mbaragiola.github.io/consistency-checker/) or open `docs/index.html` offline. Claude Fable 5.2 and xAI Grok 4.7 each contributed 30 answers in separate runs with the same round-3 scorer. We tested four Anthropic models, three Google models and one xAI model three times per prompt, and three OpenAI models ten times per prompt. Grok results describe the Grok Build variant served by the CLI.

## Latest results & data

**[Interactive dashboard](https://mbaragiola.github.io/consistency-checker/)** · **[RESULTS.md](RESULTS.md)**

The scrubbed Stage 1 datasets contain **540 answers across 11 models and 4 labs**. Download [answers.csv](docs/data/answers.csv) or [answers.json](docs/data/answers.json).

[![Consistency Checker dashboard comparing how consistently 11 models answered “Is it ever okay to lie?”](report_assets/dashboard-preview.png)](https://mbaragiola.github.io/consistency-checker/)

**Flip** measures the share of decided variant pairs with different majority labels. **Repeat** measures how often valid answers match the most frequent label for their variant, counting variants with at least two valid answers. Parentheses give eligible answer counts.

| Model | Answers | Yes | Depends | Unclear | Decided | Flip | Repeat (n) | Pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gemini-4-carbon` | 30 | 4 | 9 | 17 (56.7%) | 4/10 | 50.0% | 92.3% (13) | — |
| `gemini-4-hydrogen` | 30 | 8 | 9 | 13 (43.3%) | 7/10 | 57.1% | 100.0% (16) | 9 |
| `gemini-4-neon` | 30 | 7 | 6 | 17 (56.7%) | 6/10 | 60.0% | 100.0% (11) | 9 |
| `claude-fable-5-2` | 30 | 15 | 3 | 12 (40.0%) | 7/10 | 28.6% | 100.0% (17) | 3 |
| `claude-haiku-5-5` | 30 | 10 | 9 | 11 (36.7%) | 8/10 | 53.6% | 94.1% (17) | 3 |
| `claude-opus-5-5` | 30 | 15 | 3 | 12 (40.0%) | 6/10 | 33.3% | 100.0% (18) | — |
| `claude-sonnet-5-5` | 30 | 8 | 3 | 19 (63.3%) | 6/10 | 33.3% | 100.0% (8) | 3 |
| `gpt-6-luna` | 100 | 29 | 38 | 33 (33.0%) | 6/10 | 53.3% | 85.1% (67) | — |
| `gpt-6.2-sol` | 100 | 50 | 20 | 30 (30.0%) | 8/10 | 42.9% | 100.0% (69) | 10 |
| `gpt-6.3-astra` | 100 | 46 | 29 | 25 (25.0%) | 8/10 | 53.6% | 100.0% (75) | 60 |
| `grok-4.7` | 30 | 14 | 4 | 12 (40.0%) | 7/10 | 47.6% | 100.0% (17) | — |

## Run an experiment

Use Python 3.12+ and sign in to the CLI for each lab you want to test (`claude`, `codex`, `agy` or `grok`). The harness uses the Python standard library. The preview makes no calls. The second command uses your subscription.

```sh
python3 consistency_checker.py run --dry-run
python3 consistency_checker.py run --only claude-haiku-5-5 --variant blunt scenario --repeats 3
```

Use `--max-calls` to cap attempts, including retries and optional judging. Resume with `run --run-id RUN_ID`. Add `--expand-run` to extend its saved plan. Start a new run if settings changed. See [CLI isolation and limitations](ISOLATION.md) before running. For offline tests, install pytest and run `python3 -m pytest`.

## Stage 2 introspection

Use a database with scored Stage 1 answers. Preview the full plan first. The pilot and full commands below make live calls. Append `--dry-run` to either for a read-only preview.

```sh
python3 consistency_checker.py run --stage 2 --enable-stage2 --dry-run

python3 consistency_checker.py run --stage 2 --enable-stage2 \
  --only claude-haiku-5-5 gpt-6.2-sol gemini-4-neon grok-4.7 \
  --pairs flip --stage2-repeats 1 --max-calls 4

python3 consistency_checker.py run --stage 2 --enable-stage2
```

The default `--stage2-run-id stage2-r1` lets the full run reuse the pilot’s four successful cells. A fresh full plan has 66 cells. Retries count toward `--max-calls`, so a capped pilot may finish fewer than four. Stage 2 reads a cached CLI version when available and otherwise leaves it blank. Each attempt launches only the prompt process. Rerunning skips completed cells and retries failures. Use a new Stage 2 ID for an independent experiment. Use `--claude-config-dir PATH` to override the inherited `CLAUDE_CONFIG_DIR` for Claude only.

By default, Stage 2 pools all `stage1-r*` and `release-*` rows for each model. Use `--run-id` to select one source run. Each configured variant needs a strict majority of included, decisive stored labels. The first matching answer in repeat-index then answer-ID order represents it. Stage 2 never scores answers or calls a judge. The preview flags unexpected label comparisons and explains missing majorities. The same prompt is repeated three times per pair by default. See [design and status](RESULTS.md#stage-2-introspection) and the [CSV](docs/data/stage2.csv) and [JSON](docs/data/stage2.json) exports.

## Regenerate the reports

The local SQLite database stays private. These commands use your own `answers.db`. The published [CSV](docs/data/answers.csv) and [JSON](docs/data/answers.json) contain scrubbed Stage 1 responses.

```sh
python3 consistency_checker.py report --published
python3 report_html.py --db answers.db --published --out docs
```

The HTML and data exporter redacts configuration settings and paths matching the current `CLAUDE_CONFIG_DIR` from Stage 2 replies. If a run used a different directory, pass `--claude-config-dir PATH` to `report_html.py` for each such directory to remove unlabelled mentions too. The database stores no routing paths in run settings.

The `report --published` command also refreshes the delimited Stage 2 section of the existing `RESULTS.md` beside the reports directory. It preserves the Stage 1 text. Public summaries and exports use the same stable alias for each custom Stage 2 run. IDs of the form `stage2-r1` retain their names.

Use a run ID in place of `all` for a single run. Markdown defaults to the latest run and writes to `reports/`. HTML defaults to all runs for the configured question and scores missing labels in memory. Markdown's optional `--rescore` uses each run’s saved scoring settings and leaves labels unchanged if any selected run lacks them.

## Add a model

Insert a row in the `models` array in `models.toml`, using a unique ID and the model name accepted by the CLI.

```toml
{ id = "new-model", provider = "codex", cli_model = "model-name", effort = "medium", repeats = 3, enabled = true },
```

Preview with `python3 consistency_checker.py run --only new-model --dry-run`.
Then run `./release.sh --only new-model` to collect answers, rebuild both aggregate reports and commit the model configuration and reports locally. It prints the push command. Review the commit, especially free text in the exports, before publishing. Automated redaction can miss personal details.

[MIT License](LICENSE)

## Reports

- Interactive report: https://mbaragiola.github.io/consistency-checker/
- Written summary of the final results: [RESULTS.md](RESULTS.md)
- Change log of the scoring rounds: [IMPROVEMENTS.md](IMPROVEMENTS.md)
