"""FastAPI service: /health and /ask on top of the RAG core."""
import sys
import time
from pathlib import Path
from contextlib import asynccontextmanager

# Make the project root importable (rag.py, llm.py, logger.py live there)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi import FastAPI
from pydantic import BaseModel, Field

import rag
from llm import generate, model_name
from logger import log_qa


@asynccontextmanager
async def lifespan(app: FastAPI):
    rag._load()  # load embedding model + Chroma once at startup
    yield


app = FastAPI(title="RAG Chat API", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)


class Source(BaseModel):
    source: str
    page: int


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]
    best_distance: float | None
    llm_called: bool


@app.get("/health")
def health():
    return {"status": "ok", "model": model_name()}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    question = req.question.strip()
    start = time.perf_counter()
    result = rag.answer_question(question, generate)
    latency_ms = int((time.perf_counter() - start) * 1000)
    log_qa(question, result, latency_ms)
    return result