"""Entity-level evaluation shared by all approaches.

A prediction counts as correct only if start, end and top-level class match
the gold entity exactly (strict span matching).
"""
from __future__ import annotations

import random
from collections import Counter

CLASSES = ["PhysicalObject", "Activity", "State", "Process", "Property"]


def top_level(entity_type: str) -> str:
    return entity_type.split("/")[0]


def gold_spans(record: dict) -> set[tuple[int, int, str]]:
    return {(e["start"], e["end"], top_level(e["type"])) for e in record["entities"]}


def counts(gold: list[set], pred: list[set]) -> dict[str, Counter]:
    """True positives, false positives and false negatives per class."""
    c = {k: Counter() for k in ("tp", "fp", "fn")}
    for g, p in zip(gold, pred):
        for _, _, t in g & p:
            c["tp"][t] += 1
        for _, _, t in p - g:
            c["fp"][t] += 1
        for _, _, t in g - p:
            c["fn"][t] += 1
    return c


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def scores(gold: list[set], pred: list[set]) -> dict[str, dict[str, float]]:
    """Precision, recall and F1 per class plus micro average."""
    c = counts(gold, pred)
    out = {}
    for cls in CLASSES:
        p, r, f = prf(c["tp"][cls], c["fp"][cls], c["fn"][cls])
        out[cls] = {"precision": p, "recall": r, "f1": f, "support": c["tp"][cls] + c["fn"][cls]}
    tp, fp, fn = (sum(c[k].values()) for k in ("tp", "fp", "fn"))
    p, r, f = prf(tp, fp, fn)
    out["micro"] = {"precision": p, "recall": r, "f1": f, "support": tp + fn}
    return out


def bootstrap_f1(gold: list[set], pred: list[set], n: int = 1000, seed: int = 42) -> tuple[float, float]:
    """95% confidence interval of micro F1, resampling notes with replacement."""
    rng = random.Random(seed)
    idx = range(len(gold))
    values = []
    for _ in range(n):
        sample = [rng.choice(idx) for _ in idx]
        values.append(scores([gold[i] for i in sample], [pred[i] for i in sample])["micro"]["f1"])
    values.sort()
    return values[int(0.025 * n)], values[int(0.975 * n) - 1]
