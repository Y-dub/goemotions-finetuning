"""Fine-tune a transformer on GoEmotions and evaluate it like the baseline.

Examples (GPU, e.g. Colab T4):
    python scripts/run_finetune.py --model distilbert-base-uncased --name distilbert_full
    python scripts/run_finetune.py --model distilbert-base-uncased --lora --lr 5e-4 --name distilbert_lora
    python scripts/run_finetune.py --model roberta-base --lr 3e-5 --name roberta_full

Offline plumbing check (CPU, tiny random model, scores are meaningless):
    python scripts/run_finetune.py --smoke --max-train 2000 --epochs 1 --name smoke
"""

import argparse
import json

from emofine import data, finetune, negation
from emofine.evaluate import evaluate_system, headline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="distilbert-base-uncased")
    ap.add_argument("--name", required=True)
    ap.add_argument("--lora", action="store_true")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-train", type=int, default=None, help="subsample training set")
    ap.add_argument("--smoke", action="store_true", help="tiny random BERT, no download")
    ap.add_argument("--mlflow", action="store_true", help="log params/metrics to MLflow")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    cfg = finetune.FTConfig(model_name="tiny-random-bert" if args.smoke else args.model,
                            lora=args.lora, lr=args.lr, epochs=args.epochs,
                            batch_size=args.batch_size, max_len=args.max_len, seed=args.seed)

    d = data.load(args.data_dir)
    train_texts, y_train = d["train"]
    if args.max_train:
        train_texts, y_train = train_texts[: args.max_train], y_train[: args.max_train]
    probe = negation.build_probe_set(*d["test"])

    if args.smoke:
        from emofine.tiny import tiny_model_and_tokenizer

        model, tok = tiny_model_and_tokenizer(train_texts)
        model = finetune.maybe_lora(model, cfg)
    else:
        model, tok = finetune.load_pretrained(cfg)

    train_info = finetune.train(model, tok, train_texts, y_train, *d["dev"], cfg)
    extra = {"system": "finetune", "config": cfg.to_dict(), "n_train": len(train_texts),
             "n_probes": len(probe), **train_info}
    res = evaluate_system(args.name, lambda t: finetune.predict_proba(model, tok, t, cfg),
                          d, probe, extra, args.out_dir)
    print(headline(res))

    if args.mlflow:
        from emofine.tracking import log_result

        log_result(res)
    print(json.dumps({k: res[k] for k in ("train_seconds", "trainable_params", "trainable_share")}))


if __name__ == "__main__":
    main()
