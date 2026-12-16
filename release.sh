#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [[ $# != 2 || $1 != --only || ! $2 =~ ^[[:alnum:]][[:alnum:]._-]*$ ]]; then
    echo "Usage: ./release.sh --only MODEL_ID" >&2
    exit 2
fi
model=$2
run="release-$(date -u +%Y%m%dT%H%M%SZ)-$$"
python3 consistency_checker.py --db answers.db run --only "$model" --run-id "$run"

# A completed CLI process can still have failed or skipped cells.
python3 - "$run" <<'PY'
import sys
from harness.db import get_run_record, open_readonly_db

record = get_run_record(open_readonly_db("answers.db"), sys.argv[1])
if not record or not record["planned_count"] or record["completed_count"] != record["planned_count"]:
    sys.exit("Incomplete run. Review the local results before releasing.")
PY
python3 consistency_checker.py --db answers.db report --published
python3 report_html.py --db answers.db --published --out docs

# Keep diagnostic text out of the public Markdown.
python3 - <<'PY'
from pathlib import Path
from report_html import scrub

for path in map(Path, ["reports/stage1-all.md", "reports/latest.md"]):
    report = path.read_text(encoding="utf-8")
    before, _, failures = report.partition("## Failures\n")
    if not failures:
        raise SystemExit("Unexpected Markdown report format")
    _, _, notes = failures.partition("## Isolation Notes\n")
    if not notes:
        raise SystemExit("Missing isolation notes")
    path.write_text(scrub(before + "## Isolation Notes\n" + notes), encoding="utf-8")
PY
files=(models.toml reports/{stage1-all,latest}.md docs/{.nojekyll,index.html,assets/report.{js,css},data/answers.{csv,json}})
git add -- "${files[@]}"
git commit --only -m "Report consistency results for $model" -- "${files[@]}"
echo 'Review the commit, then run git push origin HEAD'
