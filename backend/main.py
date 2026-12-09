"""
TRIM API — thin FastAPI layer over the existing pipeline code.

Run from the repo root (not from inside backend/) so the sibling packages
(token_analysis, prompt_compression, context_manager, pipeline) import
cleanly:

    uvicorn backend.main:app --reload --port 8000

No Groq/OpenAI key is required for these endpoints — tokenizing, compressing
and context management are all local operations. Only a future
/api/summarize-style endpoint that actually calls an LLM would need one.
"""
import os
import sys

# Make sure the repo root is importable regardless of the working directory
# uvicorn was launched from.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from token_analysis.counter import count_tokens
from token_analysis.pricing import estimate_cost
from prompt_compression.compressor import build_compressor
from context_manager.manager import ContextManager
from pipeline.config import model_for_backend
from pipeline.llm_clients import LLMClient, MissingAPIKeyError
from pipeline.prompts import build_prompt
from token_analysis.counter import TokenAnalyzer

app = FastAPI(title="TRIM API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------- /api/tokenize ----------
class TokenizeRequest(BaseModel):
    text: str
    model: str = "gpt-4o-mini"


@app.post("/api/tokenize")
def tokenize(req: TokenizeRequest):
    try:
        tokens = count_tokens(req.text, req.model)
        cost = estimate_cost(req.model, tokens, 0)
    except (ValueError, KeyError) as e:
        raise HTTPException(400, str(e))
    return {"tokens": tokens, "estimated_cost_usd": round(cost, 6), "model": req.model}


# ---------- /api/compress ----------
class CompressRequest(BaseModel):
    text: str
    query: str = ""
    method: str = "selective"      # extractive | selective | drop
    scorer: str = "cross_encoder"  # tfidf | bi_encoder | cross_encoder
    level: float = 0.5
    backend: str = "groq"


@app.post("/api/compress")
def compress(req: CompressRequest):
    if not req.text.strip():
        raise HTTPException(400, "text is empty")
    try:
        compressor = build_compressor(req.method, backend=req.backend, scorer=req.scorer)
        result = compressor.compress(req.text, req.query, req.level)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {
        "text": result.text,
        "original_tokens": result.original_tokens,
        "compressed_tokens": result.compressed_tokens,
        "token_reduction_pct": result.token_reduction_pct,
        "kept_indices": result.kept_indices,
        "method": result.method,
        "scorer": result.scorer,
        "segment_count": result.segment_count,
    }


# ---------- /api/context ----------
class Turn(BaseModel):
    speaker: str = ""
    text: str


class ContextRequest(BaseModel):
    turns: list[Turn]
    strategy: str = "sliding_window"   # sliding_window | relevance_aware | hybrid_scoring
    max_turns: int = 6
    max_tokens: int = 1000
    query: str = ""


@app.post("/api/context")
def context(req: ContextRequest):
    try:
        manager = ContextManager(
            strategy=req.strategy, max_turns=req.max_turns, max_tokens=req.max_tokens
        )
    except ValueError as e:
        raise HTTPException(400, str(e))

    all_turns = [t.model_dump() for t in req.turns]
    for t in all_turns:
        manager.add_turn(t, req.query)

    kept_texts = {id(t): t for t in manager.history}  # not reliable across calls, so compare by content
    kept_set = {t["text"] for t in manager.history}
    annotated = [{"speaker": t["speaker"], "text": t["text"], "kept": t["text"] in kept_set} for t in all_turns]

    return {
        "turns": annotated,
        "context": manager.get_context(),
        "total_tokens": manager.total_tokens(),
        "kept_count": len(manager.history),
        "dropped_count": len(all_turns) - len(manager.history),
    }


# ---------- /api/compare ----------
# Runs the same task twice against the real LLM: once with the full context
# (baseline) and once through TRIM, so both answers can be shown side by side.
# Uses TokenAnalyzer.analyze() directly (not log_run) so demo traffic does not
# get appended to evaluation/logs/token_log.csv.
class CompareRequest(BaseModel):
    task: str = "qa"                   # qa | summarization | conversation
    text: str = ""                     # qa / summarization input
    query: str = ""                    # qa question, or the final question in a conversation
    turns: list[Turn] = []             # conversation history
    scorer: str = "cross_encoder"      # tfidf | bi_encoder | cross_encoder
    level: float = 0.5
    strategy: str = "sliding_window"   # sliding_window | relevance_aware | hybrid_scoring
    max_turns: int = 4
    max_tokens: int = 200
    compress_conversation: bool = False
    backend: str = "groq"


_llm = None
_analyzer = TokenAnalyzer()


def _get_llm():
    global _llm
    if _llm is None:
        _llm = LLMClient()
    return _llm


def _ask_llm(prompt: str, backend: str) -> dict:
    llm = _get_llm()
    model = model_for_backend(backend)
    result = llm.generate(prompt, backend=backend)
    analysis = _analyzer.analyze(prompt, result.response, model)
    return {
        "answer": result.response,
        "latency_ms": round(result.latency_ms, 1),
        "input_tokens": analysis["input_tokens"],
        "output_tokens": analysis["output_tokens"],
        "total_tokens": analysis["total_tokens"],
        "cost_usd": round(analysis["cost_usd"], 6),
        "context": prompt,
    }


@app.post("/api/compare")
def compare(req: CompareRequest):
    if req.task not in {"qa", "summarization", "conversation"}:
        raise HTTPException(400, "task must be qa, summarization or conversation")
    if req.task != "summarization" and not req.query.strip():
        raise HTTPException(400, "a question is required for this task")

    try:
        model_for_backend(req.backend)

        if req.task == "conversation":
            if not req.turns:
                raise HTTPException(400, "turns are empty")
            all_turns = [t.model_dump() for t in req.turns]
            full_context = "\n".join(f"{t['speaker']}: {t['text']}" for t in all_turns)
            base_prompt = build_prompt(task_type="conversation", query=req.query, context=full_context)

            manager = ContextManager(
                strategy=req.strategy, max_turns=req.max_turns, max_tokens=req.max_tokens
            )
            for t in all_turns:
                manager.add_turn(t, req.query)
            trim_context = manager.get_context()
            if req.compress_conversation and trim_context.strip():
                comp = build_compressor("selective", backend=req.backend, scorer=req.scorer)
                trim_context = comp.compress(trim_context, req.query, req.level).text
            trim_prompt = build_prompt(task_type="conversation", query=req.query, context=trim_context)
            context_for_baseline, context_for_trim = full_context, trim_context
        else:
            if not req.text.strip():
                raise HTTPException(400, "text is empty")
            # Summarization has no question, but the scorers need something to
            # rank sentences against, so use a generic one.
            score_query = req.query.strip() or "main points and key facts of the text"
            base_prompt = build_prompt(task_type=req.task, query=req.query, context=req.text)
            comp = build_compressor("selective", backend=req.backend, scorer=req.scorer)
            comp_result = comp.compress(req.text, score_query, req.level)
            trim_prompt = build_prompt(task_type=req.task, query=req.query, context=comp_result.text)
            context_for_baseline, context_for_trim = req.text, comp_result.text

        baseline = _ask_llm(base_prompt, req.backend)
        trim = _ask_llm(trim_prompt, req.backend)
    except HTTPException:
        raise
    except MissingAPIKeyError as e:
        raise HTTPException(500, f"API key missing: {e}")
    except ValueError as e:
        raise HTTPException(400, str(e))
    except BaseException as e:  # the key pool's DailyLimitExhausted is a BaseException
        if isinstance(e, (KeyboardInterrupt, SystemExit)):
            raise
        raise HTTPException(502, f"LLM call failed: {type(e).__name__}: {e}")

    baseline["context"] = context_for_baseline
    trim["context"] = context_for_trim

    def pct(a, b):
        return round((a - b) / a * 100, 1) if a else 0.0

    return {
        "task": req.task,
        "baseline": baseline,
        "trim": trim,
        "savings": {
            "input_tokens_pct": pct(baseline["input_tokens"], trim["input_tokens"]),
            "total_tokens_pct": pct(baseline["total_tokens"], trim["total_tokens"]),
            "cost_pct": pct(baseline["cost_usd"], trim["cost_usd"]),
        },
    }


@app.get("/api/health")
def health():
    return {"status": "ok"}