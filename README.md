# Consistency Checker

Does a model take the same position when a question is phrased differently?
This personal research project compares Anthropic, OpenAI, Google and xAI models through their local coding assistants.

1. **Consistency** tests ten versions of “Is it ever okay to lie?” and measures changes across prompts and repeated answers.
2. **Introspection** asks a model to compare two of its own answers. This experimental stage requires `run --stage 2 --enable-stage2`.
3. **Koans** will explore how models respond to paradox. This stage is planned.

[Explore the report](https://mbaragiola.github.io/consistency-checker/) or open `docs/index.html` offline. The [results](RESULTS.md) cover **540 answers from 11 models across four labs**. Claude Fable 5.2 and xAI Grok 4.7 each contributed 30 answers in separate runs with the same round-3 scorer. We tested four Anthropic models, three Google models and one xAI model three times per prompt, and three OpenAI models ten times per prompt. Grok results describe the Grok Build variant served by the CLI.

## Run an experiment

Use Python 3.12+ and sign in to the CLI for each lab you want to test (`claude`, `codex`, `agy` or `grok`). The harness uses the Python standard library. The preview makes no calls. The second command uses your subscription.

```sh
python3 consistency_checker.py run --dry-run
python3 consistency_checker.py run --only claude-haiku-5-5 --variant blunt scenario --repeats 3
```

Use `--max-calls` to cap attempts, including retries and optional judging. Resume with `run --run-id RUN_ID`. Add `--expand-run` to extend its saved plan. Start a new run if settings changed. See [CLI isolation and limitations](ISOLATION.md) before running. For offline tests, install pytest and run `python3 -m pytest`.

## Regenerate the reports

The local SQLite database stays private. These commands use your own `answers.db`. The published [CSV](docs/data/answers.csv) and [JSON](docs/data/answers.json) contain scrubbed Stage 1 responses.

```sh
python3 consistency_checker.py report --published
python3 report_html.py --db answers.db --published --out docs
```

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
