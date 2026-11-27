"""Optional MLflow logging: one run per system, flat metrics, full result JSON as an artifact."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path


def flat_metrics(result: dict) -> dict:
    m = {
        "test_macro_f1": result["test"]["macro_f1"],
        "test_micro_f1": result["test"]["micro_f1"],
        "dev_macro_f1": result["dev"]["macro_f1"],
        "test_macro_f1_at_0.5": result["test_at_0.5"]["macro_f1"],
        "negation_persistence": result["negation"]["all"]["persistence"],
    }
    for src in ("template", "test"):
        if src in result["negation"]:
            m[f"negation_persistence_{src}"] = result["negation"][src]["persistence"]
    for k in ("train_seconds", "trainable_params"):
        if k in result:
            m[k] = float(result[k])
    for rec in result.get("history", []):
        m.setdefault("_hist", []).append(rec)
    return m


def log_result(result: dict, experiment: str = "goemotions-finetuning"):
    import mlflow

    mlflow.set_experiment(experiment)
    metrics = flat_metrics(result)
    history = metrics.pop("_hist", [])
    with mlflow.start_run(run_name=result["name"]):
        mlflow.log_params({k: v for k, v in result.get("config", {}).items() if v is not None})
        mlflow.set_tag("system", result.get("system", ""))
        mlflow.log_metrics(metrics)
        for rec in history:
            mlflow.log_metrics({"train_loss": rec["train_loss"], "dev_loss": rec["dev_loss"]},
                               step=rec["epoch"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / f"{result['name']}.json"
            path.write_text(json.dumps(result, indent=2))
            mlflow.log_artifact(str(path))
