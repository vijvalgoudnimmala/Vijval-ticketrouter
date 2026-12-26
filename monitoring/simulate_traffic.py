"""Send tickets to a running API. --drift sends shifted traffic."""
import argparse
import random

import httpx
import pandas as pd

OFF_TOPIC = [
    "Our warehouse scanners stopped reading barcodes after the firmware update.",
    "Die Rechnung für den letzten Monat ist doppelt abgebucht worden, bitte prüfen.",
    "We need a compliance certificate for the audit before the end of the quarter.",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--drift", action="store_true")
    args = ap.parse_args()
    rng = random.Random(0)
    texts = pd.read_csv("data/prepared/test.csv")["text"].tolist()
    with httpx.Client(base_url=args.url, timeout=10) as c:
        for _ in range(args.n):
            body = rng.choice(texts)
            if args.drift:
                body = " ".join(rng.choice(OFF_TOPIC) for _ in range(rng.randint(3, 6))) + " " + body
            c.post("/predict", json={"subject": "", "body": body}).raise_for_status()
    print(f"sent {args.n} {'drifted ' if args.drift else ''}tickets to {args.url}")


if __name__ == "__main__":
    main()
