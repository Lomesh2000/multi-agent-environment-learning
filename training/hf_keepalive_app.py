"""Minimal FastAPI app so a Hugging Face Space stays healthy after training."""

from fastapi import FastAPI

app = FastAPI(title="SalesPath training runner")


@app.get("/")
def root():
    return {
        "status": "ok",
        "message": "Training finished. Check your Hub model repo and local "
        "artifacts if the Space volume persisted.",
    }


@app.get("/health")
def health():
    return {"status": "healthy"}
