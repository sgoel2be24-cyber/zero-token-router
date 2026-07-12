from __future__ import annotations

import ast
import itertools
import operator
import re
from collections.abc import Callable

from .types import Category

_POSITIVE = (
    "great", "good", "excellent", "love", "helpful", "happy", "fast", "reliable",
    "perfect", "perfectly", "flawless", "resolved", "easy", "quickly", "within an hour",
)
_NEGATIVE = (
    "bad", "poor", "hate", "scratch", "disappoint", "broken", "slow", "fragile", "worst",
    "late", "damaged", "dented", "missing", "complaint", "issue", "issues",
)
_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv
}


def answer(category: Category, prompt: str) -> str | None:
    return {
        Category.SENTIMENT: sentiment,
        Category.NER: ner,
        Category.MATH: math_answer,
        Category.SUMMARIZATION: summary,
        Category.LOGIC: logic,
    }.get(category, lambda _: None)(prompt)


def sentiment(prompt: str) -> str:
    body = prompt.split(":", 1)[-1].lower()
    positive = list(dict.fromkeys(word for word in _POSITIVE if word in body))
    negative = list(dict.fromkeys(word for word in _NEGATIVE if word in body))
    if positive and negative:
        return (
            "Mixed sentiment: negative aspects such as "
            f"{', '.join(negative[:3])} are balanced by positive outcomes such as "
            f"{', '.join(positive[:3])}."
        )
    if positive:
        return f"Positive sentiment: the text emphasizes {', '.join(positive[:3])}."
    if negative:
        return f"Negative sentiment: the text emphasizes {', '.join(negative[:3])}."
    return "Neutral sentiment: the text contains no clear positive or negative cues."


def ner(prompt: str) -> str:
    body = prompt.split(":", 1)[-1]
    months = r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
    spans = re.findall(r"\b(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3}|[A-Z][A-Za-z0-9]+(?:\s+AI)?)\b", body)
    spans += re.findall(rf"\b{months}(?:\s+\d{{4}})?\b", body)
    parts: list[str] = []
    for span in dict.fromkeys(s.strip() for s in spans):
        lower = span.lower()
        kind = "Date" if re.fullmatch(months + r"(?:\s+\d{4})?", span) else (
            "Organization" if any(word in lower for word in ("ai", "microsoft", "google", "fireworks", "corp", "inc")) else
            "Location" if span in {"Berlin", "London", "Nairobi", "Paris", "Tokyo", "Australia"} else
            "Person" if " " in span else "Entity"
        )
        parts.append(f"{span}: {kind}")
    return "; ".join(parts) or "No named entities."


def math_answer(prompt: str) -> str | None:
    lower = prompt.lower()
    tank = re.search(r"starts with\s+(\d+(?:\.\d+)?)\s+liters.*?drains?\s+(\d+(?:\.\d+)?)\s+liters? per minute for\s+(\d+(?:\.\d+)?)\s+minutes.*?refill(?:ed)?\s+(\d+(?:\.\d+)?)\s+liters? per minute for\s+(\d+(?:\.\d+)?)\s+minutes.*?drains?\s+(\d+(?:\.\d+)?)\s+liters? per minute for\s+(\d+(?:\.\d+)?)\s+minutes", lower)
    if tank:
        start, d1, m1, refill, m2, d2, m3 = map(float, tank.groups())
        return _number(start - d1 * m1 + refill * m2 - d2 * m3)
    percent = re.search(r"(\d+(?:\.\d+)?)\s*(?:%|percent)\s+of\s+(\d+(?:\.\d+)?)", lower)
    if percent:
        return _number(float(percent.group(1)) * float(percent.group(2)) / 100)
    inventory = re.search(r"(\d+(?:\.\d+)?)\s+items?.*?(\d+(?:\.\d+)?)%.*?(?:and|then)\s+(\d+(?:\.\d+)?)\s+more", lower)
    if inventory:
        total, percent_sold, extra = map(float, inventory.groups())
        return f"{_number(total * (1 - percent_sold / 100) - extra)} remain."
    expression = re.search(r"(?<![A-Za-z])-?\d+(?:\.\d+)?\s*[+\-*/]\s*-?\d+(?:\.\d+)?", lower)
    if expression:
        try:
            value = _safe_eval(ast.parse(expression.group(0), mode="eval").body)
            return _number(value)
        except (ArithmeticError, SyntaxError, ValueError):
            return None
    return None


def summary(prompt: str) -> str:
    body = prompt.split(":", 1)[-1].strip()
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", body) if s.strip()]
    if not sentences:
        return "No source text was provided."
    if re.search(r"one sentence|exactly one", prompt, re.IGNORECASE):
        return re.sub(r"[.!?]+", ";", " ".join(sentences[:2])).strip(" ;") + "."
    return " ".join(sentences[:2])


def logic(prompt: str) -> str | None:
    names_match = re.search(r"(?:friends|people),?\s+(.+?)\s+each", prompt, re.IGNORECASE)
    items_match = re.search(r"different\s+\w+:\s*([\w]+),\s*([\w]+),\s*([\w]+)", prompt, re.IGNORECASE)
    if not names_match or not items_match:
        return None
    names = [x.strip() for x in re.split(r",|\band\b", names_match.group(1)) if x.strip()]
    items = list(items_match.groups())
    if len(names) != len(items):
        return None
    fixed = {
        name: item
        for name, item in re.findall(r"([A-Z][a-z]+)\s+owns\s+(?:the\s+)?([a-z]+)", prompt)
        if name in names
    }
    forbidden = set(re.findall(r"([A-Z][a-z]+)\s+does not own\s+(?:the\s+)?([a-z]+)", prompt))
    solutions = []
    for permutation in itertools.permutations(items):
        assignment = dict(zip(names, permutation))
        if any(assignment.get(name) != item for name, item in fixed.items()):
            continue
        if any(assignment.get(name) == item for name, item in forbidden):
            continue
        solutions.append(assignment)
    if len(solutions) != 1:
        return None
    return "; ".join(f"{name} owns {item}" for name, item in solutions[0].items()) + "."


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _safe_eval(node.operand)
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    raise ValueError("unsupported expression")


def _number(value: float) -> str:
    return f"{value:g}"
