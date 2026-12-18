"""Dictionary-based text normalisation for maintenance notes.

Learns from MaintNorm which raw spellings technicians use for which normalised
words (e.g. "a/c" -> "air conditioner", "repl" -> "replace") and rewrites noisy
notes word by word. Gold entity spans are remapped, so a normalised note can be
evaluated against exactly the same gold labels as the noisy one.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

MAX_NORM_WORDS = 3  # same limit as the noise model


def _usable(raw: str, norm: str) -> bool:
    words = norm.split()
    return (
        not raw.startswith("<")
        and 0 < len(words) <= MAX_NORM_WORDS
        and all(w.isalpha() for w in words)
    )


@dataclass
class Normaliser:
    """Maps every raw spelling to its most frequent normalised form."""

    lexicon: dict[str, str] = field(default_factory=dict)

    @classmethod
    def fit(cls, notes: list[list[tuple[str, str]]], min_count: int = 1) -> "Normaliser":
        pairs: dict[str, Counter] = defaultdict(Counter)
        for note in notes:
            for raw, norm in note:
                raw, norm = raw.lower(), norm.lower()
                if _usable(raw, norm):
                    pairs[raw][norm] += 1
        lexicon = {}
        for raw, counter in pairs.items():
            norm, n = counter.most_common(1)[0]
            # only rewrite if the raw form usually means something else and is seen often enough
            if norm != raw and n >= min_count:
                lexicon[raw] = norm
        return cls(lexicon=lexicon)

    def apply(self, record: dict) -> dict:
        """Lower-case the note, expand known variants and remap the gold entity spans."""
        new_tokens: list[str] = []
        start_of: list[int] = []  # first new token of each old token
        end_of: list[int] = []    # one past the last new token of each old token
        rewritten = 0
        for tok in record["tokens"]:
            start_of.append(len(new_tokens))
            if tok.startswith("<"):
                new_tokens.append(tok)
            else:
                low = tok.lower()
                norm = self.lexicon.get(low)
                if norm is not None:
                    rewritten += 1
                    new_tokens.extend(norm.split())
                else:
                    new_tokens.append(low)
            end_of.append(len(new_tokens))

        entities = [{**e, "start": start_of[e["start"]], "end": end_of[e["end"] - 1]}
                    for e in record["entities"]]
        return {**record, "text": " ".join(new_tokens), "tokens": new_tokens,
                "entities": entities, "rewritten": rewritten}
