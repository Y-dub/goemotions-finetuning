"""Shared evaluation so every system is scored the same way.

A system is anything with ``predict_proba(texts) -> (n, 28) probabilities``.
Thresholds are tuned on dev and frozen before test and probe scoring.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import metrics
from .data import LABELS
from .negation import persistence


def evaluate_system(name: str, predict_proba, data: dict, probe, extra: dict | None = None,
                    out_dir: str | Path = "results") -> dict:
    dev_texts, y_dev = data["dev"]
    test_texts, y_test = data["test"]

    dev_probs = predict_proba(dev_texts)
    test_probs = predict_proba(test_texts)
    probe_orig = predict_proba(probe["original"].tolist())
    probe_neg = predict_proba(probe["negated"].tolist())

    thr = metrics.tune_thresholds(y_dev, dev_probs)
    test_preds = metrics.predict_labels(test_probs, thr)
    fixed_preds = metrics.predict_labels(test_probs, np.full(len(LABELS), 0.5))

    result = {
        "name": name,
        "dev": metrics.scores(y_dev, metrics.predict_labels(dev_probs, thr)),
        "test": metrics.scores(y_test, test_preds, labels=LABELS),
        "test_at_0.5": metrics.scores(y_test, fixed_preds),
        "thresholds": dict(zip(LABELS, map(float, thr), strict=False)),
        "negation": persistence(probe, probe_orig, probe_neg, thr),
        **(extra or {}),
    }

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(result, indent=2))
    np.savez_compressed(out / f"{name}_probs.npz", test=test_probs.astype(np.float32),
                        probe_orig=probe_orig.astype(np.float32),
                        probe_neg=probe_neg.astype(np.float32))
    return result


def headline(result: dict) -> str:
    t, n = result["test"], result["negation"]
    tmpl = n.get("template", n["all"])["persistence"]
    return (f"{result['name']}: test macro-F1 {t['macro_f1']:.3f}, micro-F1 {t['micro_f1']:.3f}, "
            f"negation persistence {n['all']['persistence']:.1%} (templates {tmpl:.1%})")
