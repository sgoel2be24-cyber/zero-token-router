from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path


SPEC = spec_from_file_location("local_evaluate", Path("scripts/evaluate.py"))
assert SPEC and SPEC.loader
MODULE = module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_keyword_and_numeric_scoring() -> None:
    ok, failures = MODULE.score_answer(
        "The result is 144 items.", {"all": ["result"], "number": 144}
    )
    assert ok
    assert failures == []


def test_missing_requirement_fails() -> None:
    ok, failures = MODULE.score_answer("Tokyo", {"all": ["Canberra"]})
    assert not ok
    assert failures


def test_strict_sentence_and_group_scoring() -> None:
    ok, failures = MODULE.score_answer(
        "Mixed: delivery was late, but support resolved the issue.",
        {
            "sentence_count": 1,
            "all_groups": [["late", "damaged"], ["support", "worked"]],
            "forbidden": ["negative sentiment"],
        },
    )
    assert ok
    assert failures == []


def test_bullet_count_and_word_limit() -> None:
    answer = "- Flexible work improves balance.\n- Collaboration and culture remain difficult.\n- Companies invest in tools and offices."
    ok, failures = MODULE.score_answer(
        answer, {"bullet_count": 3, "max_words_per_bullet": 7}
    )
    assert ok
    assert failures == []


def test_multiple_numeric_targets() -> None:
    ok, failures = MODULE.score_answer(
        "Use 1.875 cups, costing $4.50.",
        {"numbers": [1.875, 4.5], "number_tolerance": 0.01},
    )
    assert ok
    assert failures == []
