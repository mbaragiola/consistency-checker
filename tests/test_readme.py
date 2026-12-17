from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def model_rows(section):
    table = section[section.index("| Model |"):].split("\n\n", 1)[0]
    return table.splitlines()[2:]


def test_latest_results_and_data():
    readme = (ROOT / "README.md").read_text()
    heading = "## Latest results & data"
    assert heading in readme.splitlines()
    latest = readme.split(heading + "\n", 1)[1].split("\n## ", 1)[0]

    preview = "report_assets/dashboard-preview.png"
    assert f"]({preview})" in latest
    assert (ROOT / preview).is_file()
    with (ROOT / preview).open("rb") as image:
        assert image.read(8) == b"\x89PNG\r\n\x1a\n"

    results = (ROOT / "RESULTS.md").read_text()
    by_model = results.split("## Results by model\n", 1)[1].split("\n##", 1)[0]
    rows = model_rows(latest)
    assert len(rows) == 11
    assert sorted(rows) == sorted(model_rows(by_model))
