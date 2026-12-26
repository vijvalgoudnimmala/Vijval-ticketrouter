# TicketRouter

End-to-end MLOps support ticket classification service built from **Bag of Tricks for Efficient Text Classification** (Joulin et al., 2016 — fastText) and deployed as a monitored CPU-only API.

- **Live Demo:** https://vijval-ticketrouter.onrender.com
- **API Docs:** https://vijval-ticketrouter.onrender.com/docs
- **Health Check:** https://vijval-ticketrouter.onrender.com/health

## Architecture
`paper → reproduce on AG News → adapt to tickets → release gate → MLflow registry → FastAPI + tests → Docker + CI → Render deploy → Evidently drift monitoring`

## Key Results
- **Customer Tickets (`n_test = 4,257`, initial `h=10` bigrams run):**
  - fastText: **51.0% accuracy**, **0.456 macro-F1**, **0.14 ms/ticket**
  - TF-IDF + Logistic Regression baseline: **55.9% accuracy**, **0.498 macro-F1**

## Quickstart
```bash
pip install -r requirements.txt
dvc repro                       # runs prepare -> baseline -> train -> evaluate -> gate
pytest -q && ruff check src app tests
uvicorn app.main:app --port 8000
