"""Compare every system in results/: table, paired bootstrap vs baseline, chart.

Writes results/summary.md and docs/comparison.png.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from emofine import data, metrics  # noqa: E402
from emofine.data import LABELS  # noqa: E402

BASELINE = "tfidf_logreg"


def load_results(res_dir: Path):
    out = {}
    for path in sorted(res_dir.glob("*.json")):
        r = json.loads(path.read_text())
        # Only per-system result files; skip bootstrap.json and smoke-test runs
        if "test" not in r or "name" not in r or r["name"].startswith("smoke"):
            continue
        r["_probs"] = np.load(res_dir / f"{r['name']}_probs.npz")["test"]
        out[r["name"]] = r
    return out


def fmt_params(r):
    if "trainable_params" not in r:
        return "–"
    n = r["trainable_params"]
    return f"{n / 1e6:.1f}M" if n >= 1e6 else f"{n / 1e3:.0f}k"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--docs", default="docs")
    args = ap.parse_args()

    res_dir = Path(args.results)
    results = load_results(res_dir)
    _, y_test = data.load(args.data_dir)["test"]
    preds = {n: metrics.predict_labels(r["_probs"], [r["thresholds"][lab] for lab in LABELS])
             for n, r in results.items()}

    lines = [
        "| System | Test macro-F1 | Micro-F1 | Macro-F1 @0.5 | Δ macro-F1 vs baseline (95% CI) "
        "| Negation persistence: templates / real | Trainable params | Train time |",
        "|---|---|---|---|---|---|---|---|",
    ]
    order = sorted(results, key=lambda n: results[n]["test"]["macro_f1"])
    for name in order:
        r = results[name]
        if name != BASELINE and BASELINE in results:
            b = metrics.paired_bootstrap(y_test, preds[BASELINE], preds[name])
            r["vs_baseline"] = b
            delta = f"{b['diff']:+.3f} ({b['ci_low']:+.3f} to {b['ci_high']:+.3f})"
        else:
            delta = "–"
        neg = r["negation"]
        lines.append(
            f"| {name} | {r['test']['macro_f1']:.3f} | {r['test']['micro_f1']:.3f} "
            f"| {r['test_at_0.5']['macro_f1']:.3f} | {delta} "
            f"| {neg['template']['persistence']:.0%} / {neg['test']['persistence']:.0%} "
            f"| {fmt_params(r)} | {r.get('train_seconds', 0) / 60:.1f} min |"
        )
    table = "\n".join(lines)
    n_probe = results[order[-1]]["negation"]
    note = (f"\nProbes: {n_probe['template']['n_probes']} template pairs, "
            f"{n_probe['test']['n_probes']} rewritten test comments. "
            "Persistence = share of probes where the emotion detected on the original sentence "
            "is still predicted after negation (lower is better).\n")
    (res_dir / "summary.md").write_text(table + "\n" + note)
    print(table + "\n" + note)

    # Per-label F1: best system vs baseline
    best = order[-1]
    Path(args.docs).mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.5), gridspec_kw={"width_ratios": [2.2, 1]})
    ax = axes[0]
    base_f1 = np.array([results[BASELINE]["test"]["per_label_f1"][lab] for lab in LABELS]) \
        if BASELINE in results else None
    best_f1 = np.array([results[best]["test"]["per_label_f1"][lab] for lab in LABELS])
    idx = np.argsort(best_f1)
    y = np.arange(len(LABELS))
    if base_f1 is not None and best != BASELINE:
        ax.barh(y - 0.2, base_f1[idx], 0.4, label=BASELINE, color="#9aa5b1")
    ax.barh(y + 0.2, best_f1[idx], 0.4, label=best, color="#2f6fb0")
    ax.set_yticks(y, [LABELS[i] for i in idx], fontsize=9)
    ax.set_xlabel("Test F1")
    ax.set_title("Per-emotion F1 (dev-tuned thresholds)")
    ax.legend(loc="lower right", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    names = order
    vals = [results[n]["negation"]["template"]["persistence"] for n in names]
    ax.barh(names, vals, color=["#2f6fb0" if n == best else "#9aa5b1" for n in names])
    for i, v in enumerate(vals):
        ax.text(v + 0.01, i, f"{v:.0%}", va="center", fontsize=9)
    ax.set_xlim(0, 1.1)
    ax.set_xlabel("Label persistence after negation (lower is better)")
    ax.set_title("'I am happy' → 'I am not happy'")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(Path(args.docs) / "comparison.png", dpi=150)

    for r in results.values():
        r.pop("_probs", None)
    (res_dir / "bootstrap.json").write_text(json.dumps(
        {n: r.get("vs_baseline") for n, r in results.items() if "vs_baseline" in r}, indent=2))


if __name__ == "__main__":
    main()
