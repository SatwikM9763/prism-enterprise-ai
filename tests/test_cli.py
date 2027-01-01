import json

from conftest import ROOT

from prism.cli import main

DATA = ["--data", str(ROOT / "data" / "policies")]


def test_ingest_writes_one_json_record_per_chunk(tmp_path, chunks):
    output = tmp_path / "out" / "chunks.jsonl"
    assert main(["ingest", *DATA, "--output", str(output)]) == 0
    records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert len(records) == len(chunks)
    assert [record["chunk_id"] for record in records] == [chunk.chunk_id for chunk in chunks]
    dates = {r["metadata"]["doc_id"]: r["metadata"]["effective_date"] for r in records}
    assert dates["TRV-001"] == "2026-04-01"


def test_search_prints_a_citation(capsys):
    assert main(["search", "hotel limit in metro cities", *DATA, "--top-k", "1"]) == 0
    assert "TRV-001 v3.2, section 3 (Hotels)" in capsys.readouterr().out


def test_evaluate_writes_a_report(tmp_path, questions_path):
    output = tmp_path / "report.json"
    args = ["evaluate", *DATA, "--questions", str(questions_path), "--output", str(output)]
    assert main(args) == 0
    assert json.loads(output.read_text())["retriever"] == "bm25"


def test_errors_are_short_and_set_the_exit_code(tmp_path, capsys):
    assert main(["search", "leave", "--data", str(tmp_path / "missing")]) == 1
    assert capsys.readouterr().err.startswith("error: ")
