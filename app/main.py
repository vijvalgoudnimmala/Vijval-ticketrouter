"""TicketRouter API: GET /, GET /health, POST /predict, docs at /docs."""
import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src.predictor import Predictor

MODEL_DIR = os.getenv("MODEL_DIR", "models")
LOG_PATH = Path(os.getenv("PREDICTION_LOG", "logs/predictions.jsonl"))
logging.basicConfig(level=logging.INFO, format='{"level":"%(levelname)s","msg":%(message)s}')
log = logging.getLogger("ticketrouter")

app = FastAPI(
    title="TicketRouter",
    version="1.0.0",
    description="Routes support tickets to a queue. fastText (Joulin et al., 2016) in PyTorch.",
)
predictor = Predictor(MODEL_DIR)


class Ticket(BaseModel):
    subject: str = Field("", max_length=300, examples=["Charged twice this month"])
    body: str = Field(..., min_length=3, max_length=10_000, examples=["My card was charged twice for the same subscription."])


class Prediction(BaseModel):
    queue: str
    confidence: float
    top_k: list[dict]
    latency_ms: float
    model_run_id: str


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_run_id": predictor.config["mlflow_run_id"],
        "queues": len(predictor.labels),
    }


@app.post("/predict", response_model=Prediction)
def predict(ticket: Ticket):
    t0 = time.perf_counter()
    text = f"{ticket.subject} {ticket.body}".strip()
    out = predictor.predict(text)
    latency = round((time.perf_counter() - t0) * 1000, 2)
    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "text_length": len(text),
        "word_count": len(text.split()),
        "queue": out["queue"],
        "confidence": out["confidence"],
        "latency_ms": latency,
    }
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a") as f:
        f.write(json.dumps(record) + "\n")
    log.info(json.dumps(record))
    return {**out, "latency_ms": latency, "model_run_id": predictor.config["mlflow_run_id"]}


@app.get("/", response_class=HTMLResponse)
def home():
    return """<!doctype html><html><head><meta charset="utf-8">
<title>TicketRouter</title></head>
<body style="font-family:system-ui;max-width:640px;margin:40px auto">
<h1>TicketRouter</h1>
<p>Subject<br><input id="s" style="width:100%" value="Charged twice"></p>
<p>Body<br><textarea id="b" rows="6" style="width:100%">My card was charged twice this month.</textarea></p>
<button onclick="go()">Route ticket</button><pre id="out"></pre>
<script>async function go(){const r=await fetch('predict',{method:'POST',
headers:{'Content-Type':'application/json'},body:JSON.stringify({subject:document.getElementById('s').value,
body:document.getElementById('b').value})});
document.getElementById('out').textContent=JSON.stringify(await r.json(),null,2);}</script>
<p><a href="docs">API docs</a> · <a href="health">health</a></p></body>
</html>"""
