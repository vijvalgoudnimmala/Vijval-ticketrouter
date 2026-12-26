"""Stage 1: write data/prepared/{train,test}.csv with columns text,label."""
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

OUT = Path("data/prepared")


def load_ag_news():
    from datasets import load_dataset

    ds = load_dataset("fancyzhx/ag_news")
    names = ds["train"].features["label"].names  # World, Sports, Business, Sci/Tech
    out = []
    for split in ("train", "test"):
        df = ds[split].to_pandas()
        out.append(pd.DataFrame({"text": df["text"], "label": [names[i] for i in df["label"]]}))
    return out[0], out[1]  # keep the paper's official train/test split


def load_tickets(p):
    from datasets import load_dataset

    df = load_dataset("Tobi-Bueck/customer-support-tickets", split="train").to_pandas()
    df = df[df["language"] == p["language"]].dropna(subset=["body", "queue"])
    top = df["queue"].value_counts().head(p["top_queues"]).index
    df = df[df["queue"].isin(top)]
    text = df["subject"].fillna("") + " " + df["body"]
    return pd.DataFrame({"text": text, "label": df["queue"]})


def main():
    p = yaml.safe_load(open("params.yaml"))["data"]
    if p["source"] == "ag_news":
        train, test = load_ag_news()
    else:
        df = load_tickets(p) if p["source"] == "tickets" else pd.read_csv("data/sample_tickets.csv")
        df = df.drop_duplicates(subset="text")
        train, test = train_test_split(
            df, test_size=p["test_size"], random_state=p["seed"], stratify=df["label"]
        )
    OUT.mkdir(parents=True, exist_ok=True)
    train.to_csv(OUT / "train.csv", index=False)
    test.to_csv(OUT / "test.csv", index=False)
    print(f"source={p['source']} train={len(train)} test={len(test)}")
    print(train["label"].value_counts().to_string())


if __name__ == "__main__":
    main()
