"""Generate data/sample_tickets.csv with 1,200 synthetic support tickets."""
import random
from pathlib import Path

import pandas as pd

TEMPLATES = {
    "Billing and Payments": [
        "My credit card was charged twice, please refund the payment.",
        "I need a copy of last month's invoice for my subscription.",
        "Payment failed when upgrading my plan to annual billing.",
        "Please cancel my subscription and reverse the latest charge.",
    ],
    "IT Support": [
        "The VPN keeps disconnecting every few minutes on my laptop.",
        "I cannot reset my password or access single sign-on today.",
        "My corporate email is not syncing on the mobile app.",
        "Getting a permission denied error when connecting to the server.",
    ],
    "Technical Support": [
        "The API returns a 500 error on POST /v2/orders requests.",
        "Application crashes immediately after installing the latest update.",
        "Webhook retries are failing with a timeout exception.",
        "Data export CSV is missing rows since yesterday's release.",
    ],
    "Product Support": [
        "How do I configure role-based access control for my workspace?",
        "Is there a way to bulk import contacts from a spreadsheet?",
        "Where can I find the documentation for custom dashboard filters?",
        "Feature request: please add scheduled PDF report exports.",
    ],
    "Customer Service": [
        "I would like to update the shipping address on my recent order.",
        "When will my replacement item arrive? Tracking has not moved.",
        "I want to change the primary email address on my account.",
        "Thank you, please confirm my account deletion request.",
    ],
    "Sales and Pre-Sales": [
        "We would like pricing and a quote for 200 enterprise seats.",
        "Can we schedule a product demo for our operations team?",
        "Do you offer volume discounts for annual nonprofit contracts?",
        "We need a security questionnaire completed before purchasing.",
    ],
}


def main():
    rng = random.Random(42)
    rows = []
    for queue, texts in TEMPLATES.items():
        for i in range(200):
            base = rng.choice(texts)
            rows.append({"text": f"[ref-{i}] {base}", "label": queue})
    rng.shuffle(rows)
    out = Path("data/sample_tickets.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
