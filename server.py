"""
The website's backend.

Run it:
    uvicorn server:app --reload
Then open http://127.0.0.1:8000
"""
import time

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from datasets.load_tinystories import load_benchmark
from generate import generate_stream
from models.registry import ALL_MODELS, MODELS

# Safety limits so nobody can overload the server
MAX_PROMPT = 500
MAX_LENGTH = 500

app = FastAPI(title="Arya")

# Score every model once at start-up on the same benchmark as benchmark.py,
# so the website shows the same numbers as the reels.
BENCHMARK = load_benchmark()
SCORES = {model.name: round(float(model.confusion_on_numbers(BENCHMARK)), 2) for model in ALL_MODELS}


class GenerateRequest(BaseModel):
    """What the website sends us."""
    model: str
    prompt: str = Field(max_length=MAX_PROMPT)
    length: int = Field(default=200, ge=1, le=MAX_LENGTH)


@app.get("/")
def home():
    """Send the chat page."""
    return FileResponse("web/index.html")


@app.get("/api/models")
def list_models():
    """Every Arya brain, for the dropdown."""
    result = []
    for model in ALL_MODELS:
        result.append({
            "name": model.name,
            "stage": model.stage,
            "brain_type": model.brain_type,
            "description": model.description,
            "confusion": SCORES[model.name],
        })
    return result


@app.post("/api/generate")
def generate(request: GenerateRequest):
    """Run the chosen model and stream its reply, one symbol at a time."""
    if request.model not in MODELS:
        raise HTTPException(status_code=404, detail="unknown model")
    model = MODELS[request.model]

    def typing():
        for symbol in generate_stream(model, request.prompt, request.length):
            yield symbol
            time.sleep(0.02)   # small pause so you can see her type

    return StreamingResponse(typing(), media_type="text/plain")
