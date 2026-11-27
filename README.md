# Fine-tuning transformers for multi-label emotion classification (GoEmotions)

[![CI](https://github.com/Y-dub/goemotions-finetuning/actions/workflows/ci.yml/badge.svg)](https://github.com/Y-dub/goemotions-finetuning/actions/workflows/ci.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Y-dub/goemotions-finetuning/blob/main/notebooks/colab_finetune.ipynb)

**The question:** when does fine-tuning a transformer beat a strong bag-of-words model on short, messy
consumer text, and does it actually understand negation, or only learn more keywords?

The dataset is [GoEmotions](https://github.com/google-research/google-research/tree/master/goemotions):
58k Reddit comments labelled with 27 emotions plus neutral. About 18% of comments carry more than one
label, so this is **multi-label** classification (28 sigmoid outputs, not a softmax).

## What's in it

| Part | What it does |
|---|---|
| `baseline.py` | TF-IDF (word 1–2-grams + char 2–5-grams) → one-vs-rest logistic regression. C chosen on dev. |
| `finetune.py` | Plain PyTorch fine-tuning loop: dynamic padding, BCE-with-logits, AdamW with warm-up and linear decay, gradient clipping, fp16 on GPU, best checkpoint chosen by dev loss. `--lora` switches to LoRA adapters (PEFT) through the same code. |
| `metrics.py` | **Per-label thresholds tuned on dev** and frozen for test; macro/micro F1; a **paired bootstrap** CI for the macro-F1 difference between two systems. |
| `negation.py` | **Negation stress test**: 127 controlled minimal pairs ("I am grateful." / "I am not grateful.") plus 200 real test comments rewritten by one rule each ("I love it" → "I don't love it"). |
| `evaluate.py` | Scores every system identically and writes `results/<name>.json`. |
| `tracking.py` | Optional MLflow logging (`--mlflow`). |
| `notebooks/colab_finetune.ipynb` | The full GPU run: baseline, DistilBERT full fine-tune, DistilBERT + LoRA, RoBERTa-base. |

### Why these choices

- **Macro F1, not accuracy.** Labels are very imbalanced (gratitude is common, grief has 6 test
  examples). Macro F1 weights every emotion equally, so it shows whether the model handles the rare ones.
- **Per-label thresholds.** A single 0.5 cut-off drops the baseline's macro F1 from 0.466 to 0.422 because
  rare labels never reach 0.5. Thresholds are tuned on dev only, so the test score stays honest.
- **Negation as a stress test.** In review analytics, "not worth the money" and "worth the money" share
  almost all their words. **Persistence** measures how often the model still predicts the original
  emotion after negation. Lower is better. A negated sentence has no single correct label ("not happy"
  might be sadness, disappointment or neutral), so the test only asks the model to stop asserting the
  original emotion.
- **Paired bootstrap.** A 0.01 macro-F1 gain on 5,427 comments can be noise. Both systems are
  resampled together, so the interval is for the *difference*.

## Results

### Baseline (run locally, CPU, 4 minutes)

| System | Test macro-F1 | Micro-F1 | Macro-F1 at 0.5 | Negation persistence: templates / real comments |
|---|---|---|---|---|
| TF-IDF + logistic regression | **0.466** | 0.540 | 0.422 | **92% / 87%** |

- **The baseline is strong on F1.** For comparison, the GoEmotions paper reported 0.46 macro F1 for
  fine-tuned BERT-base. Gratitude (F1 0.92), amusement (0.79) and love (0.77) are carried by obvious
  keywords ("thanks", "lol", "love").
- **It fails the negation test.** When the baseline detects an emotion in "I am grateful.", it still
  predicts it for "I am not grateful." 92% of the time. On average, negation lowers the probability by
  only 0.10.
- **The weakest labels are subtle ones:** relief (0.08), disappointment (0.25), grief (0.25) and
  nervousness (0.28). These are emotions people express indirectly rather than name.

### Fine-tuned transformers (GPU, Colab notebook)

<!-- Filled in from results/summary.md after running notebooks/colab_finetune.ipynb -->
_Run the notebook (about 30 minutes on a free T4), then paste `results/summary.md` here and commit
`docs/comparison.png`._

![comparison](docs/comparison.png)

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q                                   # 17 tests, about 1 minute on CPU
python scripts/run_baseline.py              # downloads data and trains the baseline (about 4 minutes)

# A GPU is strongly recommended for the next two (on Apple Silicon, MPS is used automatically)
python scripts/run_finetune.py --model distilbert-base-uncased --name distilbert_full
python scripts/run_finetune.py --model distilbert-base-uncased --lora --lr 5e-4 --name distilbert_lora
python scripts/compare.py                   # table, bootstrap vs baseline, docs/comparison.png

# Offline plumbing check: a tiny random BERT, no download, about 15 seconds
python scripts/run_finetune.py --smoke --max-train 3000 --epochs 2 --name smoke --out-dir /tmp/smoke
```

## Tests

The tests cover:
- TSV parsing with embedded quotes
- every negation rule, plus the cases it must skip: text that is already negated (including "dont"
  without an apostrophe) and text with two rule sites
- the persistence metric
- that tuned thresholds beat 0.5 on a rare label
- that the paired bootstrap detects a real difference and returns zero for identical systems
- that a tiny BERT (full fine-tune and LoRA) lowers its loss and produces valid probabilities
- that `train()` restores the best dev-loss checkpoint rather than the last one

The tiny model is built offline, so CI never downloads weights.

## Limitations

- **The rewritten comments are noisy probes.** Some keep other emotion cues ("Awesome, that is not
  super good news :D"), and some are sarcastic. The template pairs are the clean measure, so both are
  reported separately.
- **GoEmotions labels are subjective.** The paper reports moderate inter-rater agreement, which puts a
  ceiling on any model's F1.
- **Reddit text is not product reviews.** The method transfers; the numbers may not.
