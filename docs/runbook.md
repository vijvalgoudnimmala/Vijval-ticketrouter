# TicketRouter — Operations Runbook

## What it is
FastAPI web service serving the MLflow-registered `ticket-router@champion` fastText model using NumPy-only CPU inference (no PyTorch in the production container).

## URL and health check
- **Live URL:** https://vijval-ticketrouter.onrender.com
- **API Docs (Swagger):** https://vijval-ticketrouter.onrender.com/docs
- **Health Check:** `curl https://vijval-ticketrouter.onrender.com/health` (returns `status`, `model_run_id`, and `queues`).

## How to deploy
1. Confirm the new model passed the release gate (`metrics/gate.json`) and is aliased as `@champion` in MLflow.
2. Run `python -m deploy.push_to_render --dry-run` and inspect `build/render/`.
3. Run `python -m deploy.push_to_render` to force-push the staged bundle to the `deploy` branch. Render rebuilds and redeploys automatically.

## How to roll back
1. Open MLflow UI (`mlflow ui`) → **Models → ticket-router** (or use `MlflowClient`).
2. Move the `champion` alias back to the previous approved version:
   `MlflowClient().set_registered_model_alias("ticket-router", "champion", "<old_version>")`
3. Re-run `python -m deploy.push_to_render` and verify `model_run_id` changes on `/health`.

## How to check for drift (and how often)
Run weekly (or after a product launch) against a local prediction log copy:
- `python -m monitoring.drift_report --log logs/predictions.jsonl`
- Open `reports/drift.html`. Any column with `p-value < 0.05` signals distribution drift (`confidence`, `queue`, `text_length`, `word_count`).

## When to retrain
Trigger retraining if drift reports show falling confidence or multiple drifted columns, when a new support queue is added, or when misrouted tickets rise. Follow the retrain steps in `docs/model_card.md`.

## Who to call
Repo owner: `vijvalgoudnimmala` (`vijvalme@gmail.com`) — GitHub: `https://github.com/vijvalgoudnimmala/Vijval-ticketrouter`
