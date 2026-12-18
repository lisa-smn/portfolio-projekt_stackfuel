"""Small HTTP API around the two best extractors, used by the n8n demo workflow.

Start from the project root:
    uv run uvicorn portfolioprojekt_stackfuel.api:app --port 8000

POST /extract  {"text": "repl a/c u/s", "approach": "agent" | "crf"}
"""
from __future__ import annotations

import json
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .agent import build_agent, pick_examples, to_spans
from .baselines import CRFExtractor
from .noise import read_norm
from .normalise import Normaliser

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
MODEL = "anthropic:claude-haiku-5-5"
PRICE_INPUT, PRICE_OUTPUT = 0.10, 0.50  # USD per million tokens, assumption as in notebook 04

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Train the CRF and normaliser and build the agent once at startup (a few seconds)."""
    load_dotenv(ROOT / ".env")
    maintie = DATA / "maintie" / "data"
    gold = json.loads((maintie / "gold_release.json").read_text())
    silver = json.loads((maintie / "silver_release.json").read_text())
    gold_texts = {d["text"] for d in gold}
    train = [d for d in silver if d["text"] not in gold_texts]
    norm_dir = DATA / "maintnorm" / "data" / "combined"
    state["normaliser"] = Normaliser.fit(read_norm(norm_dir / "val.norm") + read_norm(norm_dir / "test.norm"))
    state["crf"] = CRFExtractor().fit(train)
    state["agent"] = build_agent(MODEL, pick_examples(train, n=8))
    yield
    state.clear()


app = FastAPI(title="MaintExtract API", version="1.0", lifespan=lifespan)


class ExtractRequest(BaseModel):
    text: str = Field(min_length=1, max_length=500, examples=["repl hyd pump u/s"])
    approach: Literal["agent", "crf"] = "agent"


class FoundEntity(BaseModel):
    text: str
    type: str


class ExtractResponse(BaseModel):
    approach: str
    input_text: str
    processed_text: str = Field(description="Text the extractor actually saw (normalised for the CRF)")
    entities: list[FoundEntity]
    unsupported: int = Field(description="Agent quotes not found in the note and discarded (evidence gate)")
    needs_review: bool = Field(description="True if nothing was found or the agent quoted text that is not in the note")
    cost_usd: float
    seconds: float


def tokenize(text: str) -> list[str]:
    """Split on whitespace and drop punctuation ("cabin," -> "cabin").

    Slashes and hyphens stay inside a token, so abbreviations like "a/c" or "u/s" survive.
    """
    return re.findall(r"[^\s,;:()!?]+(?<!\.)", text)


def _entities(tokens: list[str], spans: set) -> list[FoundEntity]:
    return [FoundEntity(text=" ".join(tokens[s:e]), type=t) for s, e, t in sorted(spans)]


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "ready": "crf" in state}


@app.post("/extract", response_model=ExtractResponse)
async def extract(req: ExtractRequest) -> ExtractResponse:
    t0 = time.perf_counter()
    tokens = tokenize(req.text)
    if req.approach == "crf":
        record = state["normaliser"].apply({"text": req.text, "tokens": tokens, "entities": []})
        spans = state["crf"].predict([record])[0]
        processed, found, unsupported, cost = record["tokens"], _entities(record["tokens"], spans), 0, 0.0
    else:
        try:
            result = await state["agent"].run(f"Note: {req.text}")
        except Exception as exc:  # e.g. missing API key or rate limit
            raise HTTPException(status_code=502, detail=f"Agent call failed: {type(exc).__name__}") from exc
        spans, unsupported = to_spans(tokens, result.output)
        usage = result.usage
        cost = (usage.input_tokens * PRICE_INPUT + usage.output_tokens * PRICE_OUTPUT) / 1e6
        processed, found = tokens, _entities(tokens, spans)
    return ExtractResponse(
        approach=req.approach,
        input_text=req.text,
        processed_text=" ".join(processed),
        entities=found,
        unsupported=unsupported,
        needs_review=not found or unsupported > 0,
        cost_usd=round(cost, 6),
        seconds=round(time.perf_counter() - t0, 3),
    )
