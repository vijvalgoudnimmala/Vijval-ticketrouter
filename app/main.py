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
    body: str = Field(
        ...,
        min_length=3,
        max_length=10_000,
        examples=["My card was charged twice for the same subscription."],
    )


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


HOME_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>TicketRouter — Automatic Support Triage</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
  <style>
    :root {
      --bg: #0c0c0b;
      --surface: #141412;
      --surface-2: #1c1b18;
      --border: #2a2925;
      --border-hover: #3d3b35;
      --text: #f3f0e8;
      --muted: #989388;
      --accent: #e07a47;
      --accent-soft: rgba(224, 122, 71, 0.14);
      --ok: #38c172;
      --mono: 'JetBrains Mono', ui-monospace, monospace;
      --sans: 'Inter', system-ui, -apple-system, sans-serif;
      --serif: 'Instrument Serif', Georgia, serif;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      background:
        radial-gradient(900px 500px at 15% -10%, rgba(224,122,71,0.10), transparent 60%),
        radial-gradient(700px 420px at 90% 0%, rgba(243,240,232,0.04), transparent 55%),
        var(--bg);
      color: var(--text);
      font-family: var(--sans);
      min-height: 100vh;
      line-height: 1.5;
      -webkit-font-smoothing: antialiased;
    }
    .wrap {
      max-width: 1020px;
      margin: 0 auto;
      padding: 40px 20px 64px;
    }
    header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 16px;
      flex-wrap: wrap;
      margin-bottom: 36px;
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 12px;
    }
    .logo {
      width: 34px;
      height: 34px;
      border-radius: 10px;
      background: var(--accent-soft);
      border: 1px solid rgba(224,122,71,0.35);
      display: grid;
      place-items: center;
      color: var(--accent);
    }
    .brand-name {
      font-family: var(--serif);
      font-size: 28px;
      letter-spacing: -0.01em;
      line-height: 1;
    }
    .brand-sub {
      font-size: 12px;
      color: var(--muted);
      font-family: var(--mono);
      margin-top: 2px;
    }
    .status-pill {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 7px 12px;
      border-radius: 999px;
      background: var(--surface);
      border: 1px solid var(--border);
      font-size: 12px;
      font-family: var(--mono);
      color: var(--muted);
    }
    .dot {
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background: var(--muted);
    }
    .dot.live {
      background: var(--ok);
      box-shadow: 0 0 0 4px rgba(56, 193, 114, 0.16);
    }
    .hero-copy {
      margin-bottom: 28px;
      max-width: 640px;
    }
    .hero-copy h1 {
      font-family: var(--serif);
      font-weight: 400;
      font-size: clamp(34px, 5vw, 48px);
      line-height: 1.08;
      letter-spacing: -0.02em;
      margin-bottom: 10px;
    }
    .hero-copy p {
      color: var(--muted);
      font-size: 15px;
    }
    .grid {
      display: grid;
      grid-template-columns: 1.12fr 0.88fr;
      gap: 18px;
      align-items: start;
    }
    @media (max-width: 820px) {
      .grid { grid-template-columns: 1fr; }
    }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 22px;
    }
    .card-title {
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.1em;
      color: var(--muted);
      font-family: var(--mono);
      margin-bottom: 14px;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }
    .samples {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 16px;
    }
    .chip {
      background: var(--surface-2);
      color: var(--muted);
      border: 1px solid var(--border);
      border-radius: 999px;
      padding: 5px 11px;
      font-size: 12px;
      cursor: pointer;
      transition: all 0.15s ease;
    }
    .chip:hover {
      color: var(--text);
      border-color: var(--border-hover);
      background: #23221e;
    }
    label {
      display: block;
      font-size: 12px;
      color: var(--muted);
      margin-bottom: 6px;
      font-weight: 500;
    }
    input, textarea {
      width: 100%;
      background: var(--bg);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 11px 13px;
      font-family: var(--sans);
      font-size: 14px;
      outline: none;
      transition: border-color 0.15s ease;
    }
    input:focus, textarea:focus {
      border-color: var(--accent);
    }
    textarea {
      resize: vertical;
      min-height: 140px;
      line-height: 1.55;
    }
    .field { margin-bottom: 14px; }
    .actions {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-top: 6px;
    }
    .btn {
      background: var(--accent);
      color: #140b06;
      border: none;
      border-radius: 10px;
      padding: 11px 20px;
      font-weight: 600;
      font-size: 14px;
      cursor: pointer;
      transition: transform 0.1s ease, filter 0.15s ease;
    }
    .btn:hover { filter: brightness(1.06); }
    .btn:active { transform: translateY(1px); }
    .btn:disabled { opacity: 0.6; cursor: wait; }
    .hint {
      font-size: 12px;
      color: var(--muted);
      font-family: var(--mono);
    }
    .empty {
      padding: 40px 10px;
      text-align: center;
      color: var(--muted);
      font-size: 14px;
    }
    .queue-name {
      font-family: var(--serif);
      font-size: 32px;
      line-height: 1.15;
      color: var(--text);
      margin-bottom: 16px;
    }
    .metrics {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 10px;
      margin-bottom: 20px;
    }
    .metric {
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px;
    }
    .metric-label {
      font-size: 11px;
      color: var(--muted);
      font-family: var(--mono);
      margin-bottom: 4px;
    }
    .metric-val {
      font-size: 20px;
      font-weight: 600;
      font-family: var(--mono);
    }
    .bar-row {
      margin-bottom: 12px;
    }
    .bar-head {
      display: flex;
      justify-content: space-between;
      font-size: 13px;
      margin-bottom: 5px;
    }
    .bar-head span:last-child {
      font-family: var(--mono);
      color: var(--muted);
      font-size: 12px;
    }
    .track {
      height: 7px;
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: 999px;
      overflow: hidden;
    }
    .fill {
      height: 100%;
      border-radius: 999px;
      background: #4e4b43;
      transition: width 0.35s ease;
    }
    .fill.top {
      background: var(--accent);
    }
    details {
      margin-top: 16px;
      border-top: 1px solid var(--border);
      padding-top: 12px;
    }
    summary {
      font-size: 12px;
      color: var(--muted);
      cursor: pointer;
      font-family: var(--mono);
    }
    pre {
      margin-top: 10px;
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px;
      font-family: var(--mono);
      font-size: 11.5px;
      color: #d6d2c8;
      overflow-x: auto;
    }
    .err {
      margin-top: 12px;
      padding: 10px 12px;
      border-radius: 10px;
      background: rgba(220, 68, 55, 0.12);
      border: 1px solid rgba(220, 68, 55, 0.35);
      color: #f6a6a0;
      font-size: 13px;
      display: none;
    }
    footer {
      margin-top: 28px;
      padding-top: 18px;
      border-top: 1px solid var(--border);
      display: flex;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 12px;
      font-size: 13px;
      color: var(--muted);
    }
    footer a {
      color: var(--text);
      text-decoration: none;
      margin-left: 16px;
      border-bottom: 1px solid var(--border-hover);
      padding-bottom: 1px;
    }
    footer a:hover {
      color: var(--accent);
      border-color: var(--accent);
    }
    footer a:first-child { margin-left: 0; }
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div class="brand">
        <div class="logo">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <path d="M4 12h10"/><path d="m10 8 4 4-4 4"/><path d="M18 6v12"/>
          </svg>
        </div>
        <div>
          <div class="brand-name">TicketRouter</div>
          <div class="brand-sub">fastText · CPU NumPy inference</div>
        </div>
      </div>
      <div class="status-pill" id="statusPill">
        <span class="dot" id="statusDot"></span>
        <span id="statusText">checking health…</span>
      </div>
    </header>

    <section class="hero-copy">
      <h1>Instant support triage, <em>without a GPU.</em></h1>
      <p>Paste a customer ticket to route it to the right queue with confidence scores and sub-50 ms latency.</p>
    </section>

    <div class="grid">
      <section class="card">
        <div class="card-title">
          <span>Incoming Ticket</span>
          <span>Try a sample</span>
        </div>
        <div class="samples">
          <button type="button" class="chip" data-s="Charged twice" data-b="My credit card was charged twice for the same subscription. Please issue a refund.">Billing</button>
          <button type="button" class="chip" data-s="VPN dropping" data-b="The company VPN keeps disconnecting every five minutes on my laptop and I cannot reach internal tools.">IT Support</button>
          <button type="button" class="chip" data-s="API 500 error" data-b="Our production integration started receiving 500 errors and timeouts on POST /v2/orders after yesterday's release.">Technical</button>
          <button type="button" class="chip" data-s="Enterprise quote" data-b="We would like pricing details and a demo for 200 seats on an annual contract.">Sales</button>
        </div>

        <div class="field">
          <label for="s">Subject</label>
          <input id="s" type="text" placeholder="Short summary of the issue" value="Charged twice">
        </div>
        <div class="field">
          <label for="b">Body</label>
          <textarea id="b" placeholder="Describe the customer's request…">My card was charged twice this month for the same subscription. Please refund the extra charge.</textarea>
        </div>

        <div class="actions">
          <button class="btn" id="goBtn" onclick="go()">Route ticket</button>
          <span class="hint">Ctrl + Enter</span>
        </div>
        <div class="err" id="errBox"></div>
      </section>

      <section class="card">
        <div class="card-title">
          <span>Routing Decision</span>
          <span id="runTag">ready</span>
        </div>

        <div class="empty" id="emptyState">
          Submit a ticket to see the predicted queue, confidence, latency, and top-3 probabilities.
        </div>

        <div id="resultBox" style="display:none">
          <div class="queue-name" id="queueName">—</div>
          <div class="metrics">
            <div class="metric">
              <div class="metric-label">Confidence</div>
              <div class="metric-val" id="confVal">—</div>
            </div>
            <div class="metric">
              <div class="metric-label">Latency</div>
              <div class="metric-val" id="latVal">—</div>
            </div>
          </div>

          <div class="card-title" style="margin-bottom:10px"><span>Top 3 Queues</span></div>
          <div id="bars"></div>

          <details>
            <summary>Raw JSON response</summary>
            <pre id="rawJson"></pre>
          </details>
        </div>
      </section>
    </div>

    <footer>
      <span>Model served from MLflow <code>@champion</code> · Privacy-safe metadata logging</span>
      <div>
        <a href="docs">API docs</a>
        <a href="health">Health check</a>
      </div>
    </footer>
  </div>

  <script>
    async function loadHealth() {
      try {
        const r = await fetch('health');
        const h = await r.json();
        document.getElementById('statusDot').classList.add('live');
        const shortRun = (h.model_run_id || '').slice(0, 7);
        document.getElementById('statusText').textContent = `live · ${h.queues} queues · run ${shortRun}`;
      } catch {
        document.getElementById('statusText').textContent = 'offline';
      }
    }

    document.querySelectorAll('.chip').forEach(btn => {
      btn.addEventListener('click', () => {
        document.getElementById('s').value = btn.dataset.s;
        document.getElementById('b').value = btn.dataset.b;
        go();
      });
    });

    document.getElementById('b').addEventListener('keydown', e => {
      if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') go();
    });

    async function go() {
      const btn = document.getElementById('goBtn');
      const err = document.getElementById('errBox');
      err.style.display = 'none';
      btn.disabled = true;
      btn.textContent = 'Routing…';
      try {
        const r = await fetch('predict', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({
            subject: document.getElementById('s').value,
            body: document.getElementById('b').value,
          }),
        });
        const data = await r.json();
        if (!r.ok) throw new Error(data.detail ? JSON.stringify(data.detail) : 'Request failed');

        document.getElementById('emptyState').style.display = 'none';
        document.getElementById('resultBox').style.display = 'block';
        document.getElementById('queueName').textContent = data.queue;
        document.getElementById('confVal').textContent = (data.confidence * 100).toFixed(1) + '%';
        document.getElementById('latVal').textContent = data.latency_ms.toFixed(2) + ' ms';
        document.getElementById('runTag').textContent = 'run ' + (data.model_run_id || '').slice(0, 7);
        document.getElementById('rawJson').textContent = JSON.stringify(data, null, 2);

        const bars = document.getElementById('bars');
        bars.innerHTML = '';
        data.top_k.forEach((item, i) => {
          const pct = Math.max(2, Math.round(item.score * 100));
          const row = document.createElement('div');
          row.className = 'bar-row';
          row.innerHTML = `
            <div class="bar-head"><span>${item.queue}</span><span>${(item.score * 100).toFixed(1)}%</span></div>
            <div class="track"><div class="fill ${i === 0 ? 'top' : ''}" style="width:${pct}%"></div></div>
          `;
          bars.appendChild(row);
        });
      } catch (e) {
        err.textContent = 'Error: ' + e.message;
        err.style.display = 'block';
      } finally {
        btn.disabled = false;
        btn.textContent = 'Route ticket';
      }
    }

    loadHealth();
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def home():
    return HOME_HTML
