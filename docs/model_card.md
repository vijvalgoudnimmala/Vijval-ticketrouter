# Model Card — TicketRouter (`ticket-router@champion`)

## Intended use
Automatically routes incoming English customer support tickets into one of 6 SupportDesk queues and returns a confidence score plus top-3 candidates. Designed for CPU-only, low-latency (< 50 ms) production serving.

## Data
- **Source:** `Tobi-Bueck/customer-support-tickets` (English subset, top 6 queues by frequency)
- **Split:** Deduplicated on text, then stratified 80/20 train/test split (`n_test = 4,257`, `seed = 42`)
- **Licence:** CC BY-NC 4.0 (non-commercial use only)

## Results (fastText vs TF-IDF baseline)
| Model | Accuracy | Macro-F1 | Latency / ticket | Notes |
|---|---|---|---|---|
| fastText (`h=10`, bigrams, 5 epochs) | 0.510 | 0.456 | 0.14 ms | NumPy-only serving (~90 MB RAM) |
| TF-IDF (1–2 grams) + Logistic Regression | 0.559 | 0.498 | — | Trained in ~30.9 s |

**Trade-off:** TF-IDF is ~5.0 points more accurate on the initial `h=10` run, while fastText delivers ultra-fast sub-millisecond CPU inference (`0.14 ms/ticket`) with a tiny memory footprint suitable for Render's free tier.

## Weakest queue and why
Check `metrics/per_queue.txt` for the lowest-F1 queue in your latest run. Closely related support queues (e.g., Technical Support vs Product Support vs IT Support) share overlapping vocabulary, which makes them hardest to separate with bag-of-words features.

## Known limits
- English tickets only.
- Fixed to the top 6 queues; tickets belonging to new products or unrepresented queues will still be forced into one of those 6 classes (check falling confidence in drift reports).
- Free-tier hosting sleeps after 15 minutes idle and discards local disk logs on restart.

## How to retrain
1. Update data or hyperparameters in `params.yaml`.
2. Run `dvc repro` to execute `prepare → baseline → train → evaluate → gate`.
3. Only a run that passes `src/gate.py` is registered and promoted to `@champion` in MLflow.
4. Redeploy with `python -m deploy.push_to_render`.
