"""AI agent for entity extraction from maintenance notes (Pydantic AI).

The agent returns typed output. Every entity must be quoted exactly as it
appears in the note (evidence gate): entities whose text cannot be found in
the note's tokens are discarded and counted as unsupported, instead of being
trusted.
"""
from __future__ import annotations

import asyncio
import json
import random
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_ai import Agent

from .evaluate import CLASSES, top_level

EntityClass = Literal["PhysicalObject", "Activity", "State", "Process", "Property"]


class Entity(BaseModel):
    text: str = Field(description="The entity exactly as written in the note, same spelling and abbreviation")
    type: EntityClass


class Extraction(BaseModel):
    entities: list[Entity] = Field(default_factory=list)


INSTRUCTIONS = """You extract entities from short maintenance notes written by technicians.
Notes are often abbreviated, misspelled or written in capitals (e.g. "repl", "u/s", "a/c", "n/w", "c/o").

Entity classes (examples are the most frequent ones in the training data):
- PhysicalObject: equipment, components, parts, materials (e.g. pulley, hose, engine, air conditioner, oil, bearing)
- Activity: maintenance actions performed (e.g. replace, repair, change out, inspect, service, check)
- State: the condition of something (e.g. unserviceable, broken, missing, not working, damaged, worn, loose)
- Process: something happening over time in or around equipment (e.g. leak, leaking, alarm, overheating, vibration, tripping)
- Property: an observable or measurable attribute (e.g. crack, noise, noisy, pressure, level, temperature)

Rules:
1. Copy each entity's text exactly as it appears in the note, including abbreviations and capitalisation. Never expand or correct it.
2. Only list words that occur in the note. If you are unsure whether something is an entity, leave it out.
3. If a longer entity contains a shorter one that is also an entity (e.g. "air filters" and "filters"), list both.
4. Ignore placeholders such as <id> or <num>."""


def format_example(record: dict) -> str:
    ents = [
        {"text": " ".join(record["tokens"][e["start"]:e["end"]]), "type": top_level(e["type"])}
        for e in record["entities"]
    ]
    return f"Note: {record['text']}\nOutput: {json.dumps({'entities': ents})}"


def build_agent(model: str, examples: list[dict]) -> Agent:
    """Agent with fixed few-shot examples taken from the training data (never from the test set)."""
    shots = "\n\n".join(format_example(r) for r in examples)
    return Agent(
        model,
        output_type=Extraction,
        instructions=f"{INSTRUCTIONS}\n\nExamples:\n\n{shots}",
        retries=2,
    )


def pick_examples(train: list[dict], n: int = 8, seed: int = 42) -> list[dict]:
    """Fixed few-shot examples that together cover all five classes."""
    rng = random.Random(seed)
    pool = [r for r in train if r["entities"]]
    rng.shuffle(pool)
    chosen, covered = [], set()
    for r in pool:  # first make sure every class appears at least once
        classes = {top_level(e["type"]) for e in r["entities"]}
        if classes - covered:
            chosen.append(r)
            covered |= classes
        if covered >= set(CLASSES):
            break
    for r in pool:  # then fill up to n with further random examples
        if len(chosen) >= n:
            break
        if r not in chosen:
            chosen.append(r)
    return chosen


# ---------------------------------------------------------------- evidence gate
def to_spans(tokens: list[str], extraction: Extraction) -> tuple[set[tuple[int, int, str]], int]:
    """Map quoted entity texts back to token spans. Unfindable quotes are counted, not used."""
    lower = [t.lower() for t in tokens]
    spans, unsupported = set(), 0
    for ent in extraction.entities:
        words = ent.text.lower().split()
        n = len(words)
        hits = [i for i in range(len(lower) - n + 1) if n and lower[i:i + n] == words]
        free = [i for i in hits if (i, i + n, ent.type) not in spans]
        if free:
            spans.add((free[0], free[0] + n, ent.type))
        else:
            unsupported += 1
    return spans, unsupported


# ---------------------------------------------------------------- batch runs with cache
async def _run_one(agent: Agent, record: dict, sem: asyncio.Semaphore) -> dict:
    async with sem:
        t0 = time.perf_counter()
        try:
            result = await agent.run(f"Note: {record['text']}")
            usage = result.usage
            return {
                "id": record["id"],
                "entities": [e.model_dump() for e in result.output.entities],
                "input_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens,
                "seconds": round(time.perf_counter() - t0, 2),
                "error": None,
            }
        except Exception as exc:  # recorded as an empty prediction, never silently dropped
            return {"id": record["id"], "entities": [], "input_tokens": 0, "output_tokens": 0,
                    "seconds": round(time.perf_counter() - t0, 2), "error": f"{type(exc).__name__}: {exc}"[:300]}


async def run_cached(agent: Agent, records: list[dict], cache: Path, concurrency: int = 8) -> list[dict]:
    """Run the agent on all records; results are appended to a JSONL cache so a rerun never pays twice."""
    done = {}
    if cache.exists():
        for line in cache.read_text().splitlines():
            row = json.loads(line)
            if row["error"] is None:
                done[row["id"]] = row
    todo = [r for r in records if r["id"] not in done]
    sem = asyncio.Semaphore(concurrency)
    cache.parent.mkdir(parents=True, exist_ok=True)
    with cache.open("a") as f:
        for coro in asyncio.as_completed([_run_one(agent, r, sem) for r in todo]):
            row = await coro
            f.write(json.dumps(row) + "\n")
            f.flush()
            if row["error"] is None:
                done[row["id"]] = row
    # failed rows stay in the cache for inspection but count as empty predictions
    return [done.get(r["id"], {"id": r["id"], "entities": [], "input_tokens": 0, "output_tokens": 0,
                               "seconds": 0, "error": "failed"}) for r in records]


def predictions(records: list[dict], rows: list[dict]) -> tuple[list[set], int]:
    """Spans per note plus the total number of quotes that failed the evidence gate."""
    preds, unsupported = [], 0
    for rec, row in zip(records, rows):
        spans, bad = to_spans(rec["tokens"], Extraction(entities=[Entity(**e) for e in row["entities"]]))
        preds.append(spans)
        unsupported += bad
    return preds, unsupported
