# Customer Brief — SupportDesk TicketRouter

## 1. Who uses the router, and what goes wrong today?
SupportDesk's operations team and support agents rely on ticket triage to send incoming requests to the right department (Billing, IT Support, Sales, Technical Support, etc.). Today, a human reads every ticket manually out of thousands received each day, creating bottlenecks and wait times of up to **4 hours** before a ticket even reaches the right queue.

## 2. What does "good" mean?
- **Accurate routing with confidence:** Every incoming ticket is assigned to the right queue along with a confidence score so the ops team knows when to trust the automation and when to review manually.
- **Fair performance across all queues (macro-F1):** Overall accuracy alone can hide bad routing on smaller or rarer queues. We track **macro-F1**, which weights every queue equally, alongside standard accuracy and a TF-IDF + Logistic Regression baseline.
- **Speed:** Each prediction must return in well under **50 ms** so tickets can be routed in real time.

## 3. What are the limits?
- **CPU only:** Must train and serve on standard CPU hardware with no GPU budget.
- **Lightweight & fast:** Low inference latency and a small serving footprint (NumPy-only serving without PyTorch in production).
- **Explainable & auditable:** Every model decision, metric, and data split is tracked in Git, DVC, and MLflow, with clear documentation (`paper_card.md`, `model_card.md`, `runbook.md`).
- **Safe to operate:** Automated release gating blocks weak models, MLflow aliases enable quick rollback, and prediction logs (storing only lengths/outputs, not raw ticket text) power drift monitoring after handover.

## Observations from real data (Step 1.8)
1. (Add after running Step 1.8 on AG News)
2.
3.
