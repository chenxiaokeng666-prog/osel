"""Exercise the leaderboard converter on synthetic Parquet records."""

import importlib.util
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "research/leaderboard-audit/convert_matharena.py"
spec = importlib.util.spec_from_file_location("convert_matharena", SCRIPT)
assert spec and spec.loader
converter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(converter)


def attempts() -> list[dict]:
    return [
        {"model_name": model, "problem_idx": key, "idx_answer": index, "correct": (key == "1") != bool(index)}
        for model in ("a", "b", "partial")
        for key in ("1", "2")
        for index in (1, 0)
        if (model, key, index) != ("partial", "2", 0)
    ]


def test_complete_first_attempts_only(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    source = tmp_path / "attempts.parquet"
    pq.write_table(pa.Table.from_pylist(attempts()), source)
    out = converter.convert(source, tmp_path / "data", "toy_2025", 2)
    assert out.name == "matharena_toy_2025.jsonl"
    assert "Excluded partial (1/2 first attempts)" in capsys.readouterr().out
    assert [json.loads(line) for line in out.read_text().splitlines()] == [
        {"model": model, "example_id": f"toy_2025/{key}", "pass1": score}
        for model in ("a", "b")
        for key, score in (("1", 1), ("2", 0))
    ]


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ({}, "Duplicate first attempt"),
        ({"problem_idx": "3", "idx_answer": 1}, "Expected 2 distinct problems"),
        ({"model_name": "c", "correct": None}, "Expected a boolean"),
    ],
)
def test_reject_bad_input(tmp_path: Path, extra: dict, message: str) -> None:
    rows = attempts()
    rows.append(rows[1] | extra)
    source = tmp_path / "attempts.parquet"
    pq.write_table(pa.Table.from_pylist(rows), source)
    with pytest.raises(ValueError, match=message):
        converter.convert(source, tmp_path, "toy", 2)
    assert not (tmp_path / "matharena_toy.jsonl").exists()
