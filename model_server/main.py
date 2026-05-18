"""FastAPI inference server.

Hosts the fine-tuned classifier, NER, and summarizer behind HTTP endpoints
so the main `app` service can scale independently from model serving.
"""
from fastapi import FastAPI

app = FastAPI(title="Maintainer's Copilot — Model Server", version="0.1.0")


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}
