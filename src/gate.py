"""Stage 5: release gate + model registry."""
import json
import sys

import mlflow
import yaml
from mlflow import MlflowClient

from src.tracking import setup_mlflow

MODEL_NAME = "ticket-router"


def main():
    gate = yaml.safe_load(open("params.yaml"))["gate"]
    ev = json.load(open("metrics/eval.json"))
    base = json.load(open("metrics/baseline.json"))
    cfg = json.load(open("models/config.json"))

    checks = {
        f"accuracy {ev['accuracy']:.3f} >= floor {gate['min_accuracy']}":
            ev["accuracy"] >= gate["min_accuracy"],
        f"accuracy {ev['accuracy']:.3f} >= baseline {base['accuracy']:.3f} - {gate['max_gap_to_baseline']}":
            ev["accuracy"] >= base["accuracy"] - gate["max_gap_to_baseline"],
    }
    for name, ok in checks.items():
        print(("PASS " if ok else "FAIL ") + name)
    passed = all(checks.values())
    json.dump({"passed": passed, "checks": checks}, open("metrics/gate.json", "w"), indent=2)
    if not passed:
        sys.exit(1)

    if gate.get("register", True):
        setup_mlflow()
        run_id = cfg["mlflow_run_id"]
        with mlflow.start_run(run_id=run_id):
            mlflow.log_metrics({f"eval_{k}": v for k, v in ev.items()})
        mv = mlflow.register_model(cfg["mlflow_model_uri"], MODEL_NAME)
        MlflowClient().set_registered_model_alias(MODEL_NAME, "champion", mv.version)
        print(f"registered {MODEL_NAME} v{mv.version} as @champion")


if __name__ == "__main__":
    main()
