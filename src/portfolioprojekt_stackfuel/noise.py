"""Noise model for maintenance notes.

Learns from MaintNorm how technicians actually write normalised words
(abbreviations, misspellings, casing) and applies that noise to clean,
gold-labelled MaintIE notes. Entity spans are remapped, so every noisy
note keeps correct gold labels.
"""
from __future__ import annotations

import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

MAX_PHRASE_LEN = 3  # longest normalised phrase (in words) the model learns, e.g. "right hand side"


def read_norm(path: str | Path) -> list[list[tuple[str, str]]]:
    """Read a MaintNorm .norm file: one `raw<TAB>normalised` token per line, blank line between notes."""
    notes, current = [], []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            if current:
                notes.append(current)
                current = []
            continue
        raw, norm = line.split("\t")
        current.append((raw, norm))
    if current:
        notes.append(current)
    return notes


def _is_learnable(norm: str) -> bool:
    """Only plain-word phrases: no placeholders like <num>, no punctuation-only or empty norms."""
    words = norm.split()
    return (
        0 < len(words) <= MAX_PHRASE_LEN
        and all(w.isalpha() for w in words)
    )


@dataclass
class NoiseModel:
    """For every normalised phrase: how often it is written differently, and in which variants."""

    p_change: dict[str, float] = field(default_factory=dict)
    variants: dict[str, Counter] = field(default_factory=dict)
    casing: Counter = field(default_factory=Counter)  # note-level style: lower / upper / mixed

    @classmethod
    def fit(cls, notes: list[list[tuple[str, str]]], min_count: int = 3) -> "NoiseModel":
        seen: Counter = Counter()
        changed: Counter = Counter()
        variants: dict[str, Counter] = defaultdict(Counter)
        casing: Counter = Counter()

        for note in notes:
            words = [r for r, n in note if not n.startswith("<") and r.isalpha()]
            if words:
                if all(w.isupper() for w in words):
                    casing["upper"] += 1
                elif all(w.islower() for w in words):
                    casing["lower"] += 1
                else:
                    casing["mixed"] += 1

            for raw, norm in note:
                norm = norm.lower()  # compare case-insensitively: "TBC" vs "tbc" is casing, not an abbreviation
                if not _is_learnable(norm):
                    continue
                seen[norm] += 1
                if raw.lower() != norm:
                    changed[norm] += 1
                    variants[norm][raw.lower()] += 1

        p_change = {n: changed[n] / seen[n] for n in seen if seen[n] >= min_count and changed[n] > 0}
        return cls(
            p_change=p_change,
            variants={n: variants[n] for n in p_change},
            casing=casing,
        )

    # ------------------------------------------------------------------ apply
    def _phrase_at(self, tokens: list[str], i: int) -> str | None:
        """Longest learnable phrase starting at token i (greedy, longest first)."""
        for length in range(MAX_PHRASE_LEN, 0, -1):
            if i + length > len(tokens):
                continue
            phrase = " ".join(tokens[i:i + length]).lower()
            if phrase in self.p_change:
                return phrase
        return None

    @staticmethod
    def _crosses_entity(i: int, j: int, entities: list[dict]) -> bool:
        """True if token range [i, j) cuts through an entity boundary.

        Allowed: fully outside every entity, or fully inside one entity.
        """
        for e in entities:
            s, t = e["start"], e["end"]
            outside = j <= s or i >= t
            inside = s <= i and j <= t
            if not (outside or inside):
                return True
        return False

    def apply(self, record: dict, level: float, rng: random.Random, casing: bool = True) -> dict:
        """Return a noisy copy of a MaintIE record.

        level scales the learned probabilities: 0 = clean, 1 = as often as in
        real notes, 2 = twice as often (capped at 1).
        """
        tokens, entities = record["tokens"], record["entities"]
        new_tokens: list[str] = []
        old_to_new: list[int] = []  # index of the new token each old token ends up in
        changed_tokens = 0

        i = 0
        while i < len(tokens):
            phrase = self._phrase_at(tokens, i)
            length = len(phrase.split()) if phrase else 1
            j = i + length
            if phrase and not self._crosses_entity(i, j, entities) and rng.random() < min(1.0, level * self.p_change[phrase]):
                variant_counter = self.variants[phrase]
                variant = rng.choices(list(variant_counter), weights=variant_counter.values())[0]
                old_to_new.extend([len(new_tokens)] * length)
                new_tokens.append(variant)
                changed_tokens += 1
            else:
                for k in range(i, j):
                    old_to_new.append(len(new_tokens))
                    new_tokens.append(tokens[k])
            i = j

        if casing and level > 0:
            style = rng.choices(list(self.casing), weights=self.casing.values())[0]
            if style == "upper" and rng.random() < min(1.0, level):
                new_tokens = [t if t.startswith("<") else t.upper() for t in new_tokens]

        new_entities = [
            {**e, "start": old_to_new[e["start"]], "end": old_to_new[e["end"] - 1] + 1}
            for e in entities
        ]
        eligible = sum(not t.startswith("<") for t in new_tokens)
        return {
            "text": " ".join(new_tokens),
            "tokens": new_tokens,
            "entities": new_entities,
            "level": level,
            "messiness": changed_tokens / eligible if eligible else 0.0,
            "source_text": record["text"],
        }


def note_messiness(note: list[tuple[str, str]]) -> float:
    """Share of words in a real MaintNorm note that differ lexically from their normalised form."""
    toks = [(r, n) for r, n in note if not n.startswith("<")]
    if not toks:
        return 0.0
    return sum(r.lower() != n.lower() for r, n in toks) / len(toks)
