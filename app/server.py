"""FastAPI front-end for the model-serving benchmark.

Endpoints:
    GET  /health    -> {"status": "ok", "model": ..., "backend": ..., "device": ...}
    GET  /info      -> model id, backend, device, defaults
    POST /generate  -> {"text", "prompt_tokens", "completion_tokens",
                        "generate_seconds", "tokens_per_second"}

The model loads once at startup (lifespan), so /generate measures
inference only, not model loading.
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI
from pydantic import BaseModel, Field

from . import config
from .backends import Backend, load_backend

backend: Backend | None = None
started_at: float = time.time()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global backend
    backend = load_backend()
    yield
    backend = None


app = FastAPI(title="model-serving-benchmark", lifespan=lifespan)


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, description="User prompt")
    max_new_tokens: int = Field(
        config.DEFAULT_MAX_NEW_TOKENS, ge=1, le=512
    )
    temperature: float = Field(config.DEFAULT_TEMPERATURE, ge=0.0, le=2.0)


class GenerateResponse(BaseModel):
    text: str
    prompt_tokens: int
    completion_tokens: int
    generate_seconds: float
    tokens_per_second: float


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok" if backend is not None else "loading",
        "model": config.MODEL_ID,
        "backend": config.BACKEND,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "uptime_seconds": round(time.time() - started_at, 1),
    }


@app.get("/info")
def info() -> dict:
    return {
        "model": config.MODEL_ID,
        "backend": config.BACKEND,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "default_max_new_tokens": config.DEFAULT_MAX_NEW_TOKENS,
        "default_temperature": config.DEFAULT_TEMPERATURE,
    }


@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest) -> GenerateResponse:
    assert backend is not None, "model not loaded yet"
    text, prompt_tokens, completion_tokens, seconds = backend.generate(
        req.prompt, req.max_new_tokens, req.temperature
    )
    tps = completion_tokens / seconds if seconds > 0 else 0.0
    return GenerateResponse(
        text=text,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        generate_seconds=round(seconds, 3),
        tokens_per_second=round(tps, 2),
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.server:app", host=config.HOST, port=config.PORT, log_level="info"
    )
