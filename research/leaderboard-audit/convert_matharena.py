"""Convert MathArena Parquet to the binary first-attempt JSONL used by audit.py."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq


def convert(source: Path, out_dir: Path, contest: str, questions: int) -> Path:
    if not contest.replace("_", "").isalnum():
        raise ValueError("Expected a contest identifier such as aime_2025")

    columns = ["model_name", "problem_idx", "idx_answer", "correct"]
    scores: dict[str, dict[str, int]] = {}
    problems: set[str] = set()
    for row in pq.read_table(source, columns=columns).to_pylist():
        model, problem = row["model_name"], row["problem_idx"]
        if not isinstance(model, str) or not model.strip() or problem is None or not str(problem).strip():
            raise ValueError("Missing model name or problem index")
        # Count every problem and model, even if only later attempts were recorded.
        key = str(problem)
        problems.add(key)
        answers = scores.setdefault(model, {})
        if row["idx_answer"] != 0:
            continue
        if key in answers:
            raise ValueError(f"Duplicate first attempt for {model} / {key}")
        if not isinstance(row["correct"], bool):
            raise ValueError(f"Expected a boolean first attempt for {model} / {key}")
        answers[key] = int(row["correct"])

    if questions <= 0 or len(problems) != questions:
        raise ValueError(f"Expected {questions} distinct problems, found {len(problems)}")
    # A partial model would restrict the audit's intersection for every pair.
    complete = []
    for model, answers in sorted(scores.items()):
        if len(answers) == questions:
            complete.append(model)
        else:
            print(f"Excluded {model} ({len(answers)}/{questions} first attempts)")
    if len(complete) < 2:
        raise ValueError("Need at least two models with complete first attempts")

    out_dir.mkdir(parents=True, exist_ok=True)
    output = out_dir / f"matharena_{contest}.jsonl"
    with output.open("w", encoding="utf-8") as f:
        for model in complete:
            for key, passed in sorted(scores[model].items()):
                record = {"model": model, "example_id": f"{contest}/{key}", "pass1": passed}
                f.write(json.dumps(record) + "\n")
    print(f"{output.name} contains {len(complete)} models covering all {questions} problems")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="MathArena outputs Parquet file")
    parser.add_argument("out_dir", type=Path, help="Directory for MathArena JSONL files only")
    parser.add_argument("--contest", default="aime_2025", help="Contest name for the file and question IDs")
    parser.add_argument("--questions", type=int, default=30, help="Expected number of distinct problems")
    args = parser.parse_args()
    convert(args.source, args.out_dir, args.contest, args.questions)
