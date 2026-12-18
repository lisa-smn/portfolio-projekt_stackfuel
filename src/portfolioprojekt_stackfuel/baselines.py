"""Two classical approaches for entity extraction from maintenance notes.

- RuleExtractor: dictionary lookup learned from training data (longest match wins)
- CRFExtractor: conditional random field over hand-crafted token features (BIO tagging)

Both return entities as a set of (start, end, class) token spans, like evaluate.gold_spans.
"""
from __future__ import annotations

from collections import Counter, defaultdict

import sklearn_crfsuite

from .evaluate import top_level

MAX_ENTITY_LEN = 4


# ---------------------------------------------------------------- BIO helpers
def to_bio(record: dict) -> list[str]:
    tags = ["O"] * len(record["tokens"])
    for e in record["entities"]:
        cls = top_level(e["type"])
        tags[e["start"]] = f"B-{cls}"
        for i in range(e["start"] + 1, e["end"]):
            tags[i] = f"I-{cls}"
    return tags


def from_bio(tags: list[str]) -> set[tuple[int, int, str]]:
    spans, start, cls = set(), None, None
    for i, tag in enumerate(tags + ["O"]):
        if tag.startswith("I-") and cls == tag[2:]:
            continue
        if start is not None:
            spans.add((start, i, cls))
            start, cls = None, None
        if tag.startswith(("B-", "I-")):  # a stray I- starts a new entity
            start, cls = i, tag[2:]
    return spans


# ---------------------------------------------------------------- rule-based
class RuleExtractor:
    """Looks up word sequences seen as entities in the training data."""

    def __init__(self, min_count: int = 2):
        self.min_count = min_count
        self.lexicon: dict[tuple[str, ...], str] = {}

    def fit(self, records: list[dict]) -> "RuleExtractor":
        seen: dict[tuple[str, ...], Counter] = defaultdict(Counter)
        for r in records:
            for e in r["entities"]:
                phrase = tuple(t.lower() for t in r["tokens"][e["start"]:e["end"]])
                if len(phrase) <= MAX_ENTITY_LEN:
                    seen[phrase][top_level(e["type"])] += 1
        self.lexicon = {
            phrase: cls.most_common(1)[0][0]
            for phrase, cls in seen.items()
            if sum(cls.values()) >= self.min_count
        }
        return self

    def predict_one(self, tokens: list[str]) -> set[tuple[int, int, str]]:
        lower = [t.lower() for t in tokens]
        spans, i = set(), 0
        while i < len(lower):
            for length in range(MAX_ENTITY_LEN, 0, -1):
                phrase = tuple(lower[i:i + length])
                if len(phrase) == length and phrase in self.lexicon:
                    spans.add((i, i + length, self.lexicon[phrase]))
                    i += length
                    break
            else:
                i += 1
        return spans

    def predict(self, records: list[dict]) -> list[set]:
        return [self.predict_one(r["tokens"]) for r in records]


# ---------------------------------------------------------------- CRF
def _shape(word: str) -> str:
    out = []
    for ch in word:
        s = "X" if ch.isupper() else "x" if ch.islower() else "d" if ch.isdigit() else ch
        if not out or out[-1] != s:
            out.append(s)
    return "".join(out)


def token_features(tokens: list[str], i: int) -> dict:
    w = tokens[i]
    lw = w.lower()
    f = {
        "bias": 1.0,
        "lower": lw,
        "prefix3": lw[:3],
        "suffix3": lw[-3:],
        "suffix2": lw[-2:],
        "shape": _shape(w),
        "is_upper": w.isupper(),
        "is_placeholder": w.startswith("<"),
        "has_slash": "/" in w,
        "has_digit": any(c.isdigit() for c in w),
        "length": min(len(w), 10),
    }
    for offset in (-2, -1, 1, 2):
        j = i + offset
        if 0 <= j < len(tokens):
            f[f"{offset}:lower"] = tokens[j].lower()
            f[f"{offset}:suffix3"] = tokens[j].lower()[-3:]
        else:
            f[f"{offset}:edge"] = True
    return f


def sent_features(tokens: list[str]) -> list[dict]:
    return [token_features(tokens, i) for i in range(len(tokens))]


class CRFExtractor:
    def __init__(self, c1: float = 0.1, c2: float = 0.1, max_iterations: int = 100):
        self.model = sklearn_crfsuite.CRF(
            algorithm="lbfgs", c1=c1, c2=c2, max_iterations=max_iterations, all_possible_transitions=True
        )

    def fit(self, records: list[dict]) -> "CRFExtractor":
        X = [sent_features(r["tokens"]) for r in records]
        y = [to_bio(r) for r in records]
        self.model.fit(X, y)
        return self

    def predict(self, records: list[dict]) -> list[set]:
        X = [sent_features(r["tokens"]) for r in records]
        # list(): for a single note the CRF may return a numpy array instead of a list
        return [from_bio(list(tags)) for tags in self.model.predict(X)]
