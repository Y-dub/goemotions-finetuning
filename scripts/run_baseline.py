"""Train and evaluate the TF-IDF + logistic regression baseline."""

import argparse
import time

from emofine import baseline, data, negation
from emofine.evaluate import evaluate_system, headline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    d = data.load(args.data_dir)
    probe = negation.build_probe_set(*d["test"])
    t0 = time.time()
    pipe, log = baseline.fit_best(*d["train"], *d["dev"])
    extra = {"system": "tfidf_logreg", "C_search": log, "train_seconds": time.time() - t0,
             "n_probes": len(probe)}
    res = evaluate_system("tfidf_logreg", baseline.predictor(pipe), d, probe, extra, args.out_dir)
    print(headline(res))


if __name__ == "__main__":
    main()
