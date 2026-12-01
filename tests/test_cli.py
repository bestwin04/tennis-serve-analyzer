import json
from serve_analyzer.cli import main
from serve_analyzer.synthetic import make_serve


def test_demo_runs(capsys):
    assert main(["demo"]) == 0
    assert "overall_score" in json.loads(capsys.readouterr().out)

def test_analyze_file(tmp_path, capsys):
    p = tmp_path / "s.json"
    p.write_text(json.dumps({"frames": make_serve()}))
    assert main(["analyze", str(p)]) == 0
    assert json.loads(capsys.readouterr().out)["grade"]

def test_missing_file_returns_2(capsys):
    assert main(["analyze", "/no/such.json"]) == 2

def test_bad_json_returns_2(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text("{not json")
    assert main(["analyze", str(p)]) == 2
