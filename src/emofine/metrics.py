"""Multi-label metrics: per-label thresholds, F1 and a paired bootstrap."""

from __future__ import annotations

import numpy as np

GRID = np.round(np.arange(0.05, 0.96, 0.05), 2)


def _f1(tp, fp, fn):
    denom = 2 * tp + fp + fn
    return np.where(denom > 0, 2 * tp / np.maximum(denom, 1e-12), 0.0)


def tune_thresholds(y_true: np.ndarray, probs: np.ndarray, grid=GRID) -> np.ndarray:
    """Pick, for each label, the threshold that maximises that label's F1.

    Tuned on the dev split only, then frozen for test. Rare labels (grief,
    pride, relief) need thresholds far below 0.5, which is why a single global
    cut-off understates macro F1.
    """
    y = y_true.astype(bool)
    thresholds = np.empty(y.shape[1])
    for j in range(y.shape[1]):
        preds = probs[:, j][:, None] >= grid[None, :]          # (n, g)
        tp = (preds & y[:, j][:, None]).sum(0)
        fp = (preds & ~y[:, j][:, None]).sum(0)
        fn = (~preds & y[:, j][:, None]).sum(0)
        thresholds[j] = grid[int(np.argmax(_f1(tp, fp, fn)))]
    return thresholds


def predict_labels(probs: np.ndarray, thresholds, force_one: bool = True) -> np.ndarray:
    """Apply thresholds; every GoEmotions example has >=1 label, so fall back to argmax."""
    preds = probs >= np.asarray(thresholds)[None, :]
    if force_one:
        empty = ~preds.any(1)
        preds[empty, probs[empty].argmax(1)] = True
    return preds


def counts(y_true: np.ndarray, preds: np.ndarray):
    y = y_true.astype(bool)
    return (preds & y), (preds & ~y), (~preds & y)


def scores(y_true: np.ndarray, preds: np.ndarray, labels=None) -> dict:
    tp, fp, fn = (a.sum(0) for a in counts(y_true, preds))
    per_label = _f1(tp, fp, fn)
    micro = float(_f1(tp.sum(), fp.sum(), fn.sum()))
    out = {
        "macro_f1": float(per_label.mean()),
        "micro_f1": micro,
        "exact_match": float((preds == y_true.astype(bool)).all(1).mean()),
    }
    if labels is not None:
        out["per_label_f1"] = {name: float(v) for name, v in zip(labels, per_label, strict=False)}
    return out


def paired_bootstrap(y_true, preds_a, preds_b, n_boot: int = 2000, seed: int = 0) -> dict:
    """Macro-F1(B) - macro-F1(A) with a 95% CI from resampling test examples.

    Both systems are scored on the same resampled examples each time, so the
    interval reflects the paired difference, not two independent intervals.
    """
    n = len(y_true)
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(n, np.full(n, 1.0 / n), size=n_boot).astype(np.float64)

    def boot_macro(preds):
        tp, fp, fn = (weights @ a.astype(np.float64) for a in counts(y_true, preds))
        return _f1(tp, fp, fn).mean(1)

    diff = boot_macro(preds_b) - boot_macro(preds_a)
    point = scores(y_true, preds_b)["macro_f1"] - scores(y_true, preds_a)["macro_f1"]
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return {
        "diff": float(point),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "p_b_not_better": float((diff <= 0).mean()),
    }
