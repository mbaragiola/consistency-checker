#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [[ $# != 2 || $1 != --only || ! $2 =~ ^[[:alnum:]][[:alnum:]._-]*$ ]]; then
    echo "Usage: ./release.sh --only MODEL_ID" >&2
    exit 2
fi
python=python3
if [[ -x .venv/bin/python ]]; then
    python=.venv/bin/python
fi
model=$2
run="release-$(date -u +%Y%m%dT%H%M%SZ)-$$"
"$python" consistency_checker.py --db answers.db run --only "$model" --run-id "$run"

# A completed CLI process can still have failed or skipped cells.
"$python" - "$run" <<'PY'
import sys
from harness.db import get_run_record, open_readonly_db

record = get_run_record(open_readonly_db("answers.db"), sys.argv[1])
if not record or not record["planned_count"] or record["completed_count"] != record["planned_count"]:
    sys.exit("Incomplete run. Review the local results before releasing.")
PY
"$python" consistency_checker.py --db answers.db report --published
"$python" report_html.py --db answers.db --published --out docs

# Redact identifying text in the public Markdown.
"$python" - <<'PY'
from pathlib import Path
from report_html import scrub

for path in map(Path, ["reports/stage1-all.md", "reports/latest.md"]):
    report = path.read_text(encoding="utf-8")
    path.write_text(scrub(report), encoding="utf-8")
PY
files=(models.toml reports/{stage1-all,latest}.md docs/{.nojekyll,index.html,assets/report.{js,css},data/answers.{csv,json}})
git add -- "${files[@]}"
git commit --only -m "Report consistency results for $model" -- "${files[@]}"
echo 'Review the commit, then run git push origin HEAD'
