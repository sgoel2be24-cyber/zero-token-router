from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any


def normalized(text: str) -> str:
    return " ".join(text.lower().split())


def sentence_count(answer: str) -> int:
    return len(
        [
            part
            for part in re.split(
                r"(?<=[.!?])(?:[\"']?)(?:\s+|$)", answer.strip()
            )
            if part.strip()
        ]
    )


def bullet_lines(answer: str) -> list[str]:
    bullets: list[str] = []
    for line in answer.splitlines():
        match = re.match(r"^\s*(?:[-*•]|\d+[.)])\s+(.+?)\s*$", line)
        if match:
            bullets.append(match.group(1).strip())
    return bullets


def score_answer(answer: str, expected: dict[str, Any]) -> tuple[bool, list[str]]:
    text = normalized(answer)
    failures: list[str] = []

    for keyword in expected.get("all", []):
        if normalized(str(keyword)) not in text:
            failures.append(f"missing {keyword!r}")

    any_keywords = [normalized(str(item)) for item in expected.get("any", [])]
    if any_keywords and not any(keyword in text for keyword in any_keywords):
        failures.append(f"none of {any_keywords!r}")

    for group in expected.get("all_groups", []):
        choices = [normalized(str(item)) for item in group]
        if not any(choice in text for choice in choices):
            failures.append(f"missing one of {choices!r}")

    for forbidden in expected.get("forbidden", []):
        if normalized(str(forbidden)) in text:
            failures.append(f"contains forbidden {forbidden!r}")

    targets = (
        [float(expected["number"])]
        if "number" in expected
        else [float(value) for value in expected.get("numbers", [])]
    )
    tolerance = float(expected.get("number_tolerance", 1e-6))
    numbers = [
        float(value.replace(",", ""))
        for value in re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    ]
    for target in targets:
        if not any(abs(number - target) <= tolerance for number in numbers):
            failures.append(f"missing numeric answer {target:g}")

    max_sentences = expected.get("max_sentences")
    if max_sentences is not None:
        if sentence_count(answer) > int(max_sentences):
            failures.append(f"more than {max_sentences} sentence(s)")

    exact_sentences = expected.get("sentence_count")
    if exact_sentences is not None and sentence_count(answer) != int(exact_sentences):
        failures.append(
            f"expected {exact_sentences} sentence(s), got {sentence_count(answer)}"
        )

    bullets = bullet_lines(answer)
    exact_bullets = expected.get("bullet_count")
    if exact_bullets is not None and len(bullets) != int(exact_bullets):
        failures.append(f"expected {exact_bullets} bullet(s), got {len(bullets)}")

    max_words = expected.get("max_words_per_bullet")
    if max_words is not None:
        for index, bullet in enumerate(bullets, start=1):
            words = re.findall(r"\b[\w'-]+\b", bullet)
            if len(words) > int(max_words):
                failures.append(
                    f"bullet {index} has {len(words)} words; maximum is {max_words}"
                )

    return not failures, failures


def main() -> int:
    parser = argparse.ArgumentParser(description="Score a results.json against local checks")
    parser.add_argument("--tasks", type=Path, default=Path("data/simulated_eval.json"))
    parser.add_argument("--results", type=Path, default=Path("output/results.json"))
    parser.add_argument("--required", type=int, default=17)
    args = parser.parse_args()

    tasks = json.loads(args.tasks.read_text(encoding="utf-8"))
    results = json.loads(args.results.read_text(encoding="utf-8"))
    answers = {
        item.get("task_id"): item.get("answer", "")
        for item in results
        if isinstance(item, dict)
    }

    passed = 0
    for task in tasks:
        task_id = task["task_id"]
        answer = answers.get(task_id, "")
        ok, failures = score_answer(answer, task.get("expect", {}))
        passed += int(ok)
        marker = "PASS" if ok else "FAIL"
        details = "" if ok else f" - {', '.join(failures) or 'missing answer'}"
        print(f"{marker} {task_id}{details}")

    print(f"\nScore: {passed}/{len(tasks)}; required: {args.required}/{len(tasks)}")
    return 0 if passed >= args.required else 1


if __name__ == "__main__":
    raise SystemExit(main())
