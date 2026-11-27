import numpy as np
import pandas as pd
import pytest
import torch

from emofine import data, finetune, metrics, negation
from emofine.tiny import tiny_model_and_tokenizer

TEXTS = [
    "I love this so much", "this is awful", "thank you so much", "I'm so happy for you",
    "why would you do that", "that is hilarious", "I am scared of spiders", "ok sure",
] * 8


def _labels():
    lab = [[18], [9], [15], [17], [7], [1], [14], [27]] * 8
    return data.to_multi_hot(lab)


def test_parse_and_multi_hot(tmp_path):
    p = tmp_path / "x.tsv"
    p.write_text('He said "hi" to me\t0,27\tid1\nPlain text\t5\tid2\n')
    df = data.read_split(p)
    assert df["text"][0] == 'He said "hi" to me'          # quotes kept verbatim
    y = data.to_multi_hot(df["labels"])
    assert y.shape == (2, 28) and y[0, 0] == y[0, 27] == 1 and y.sum() == 3


@pytest.mark.parametrize("src,expected", [
    ("I love this song", "I don't love this song"),
    ("i'm so happy right now", "i'm not so happy right now"),
    ("That's amazing!", "That is not amazing!"),
    ("the ending was really bad", "the ending was not really bad"),
])
def test_negate_rules(src, expected):
    assert negation.negate(src) == expected


@pytest.mark.parametrize("src", [
    "I don't love it",            # already negated
    "I dont like it",             # negated without apostrophe
    "I love it and it's great",   # two rule sites -> ambiguous
    "Thanks!",                    # no rule applies
])
def test_negate_skips(src):
    assert negation.negate(src) is None


def test_templates_are_minimal_pairs():
    t = negation.build_templates()
    assert len(t) > 100 and set(t["label"]) <= set(data.LABELS)
    assert all(("not" in n) or ("don't" in n) for n in t["negated"])


def test_persistence_metric():
    probe = pd.DataFrame({"original": ["a", "b", "c"], "negated": ["x", "y", "z"],
                          "label": ["joy", "joy", "anger"], "source": ["template"] * 3})
    p_orig = np.zeros((3, 28))
    p_neg = np.zeros((3, 28))
    j, a = data.LABEL2ID["joy"], data.LABEL2ID["anger"]
    p_orig[0, j], p_neg[0, j] = 0.9, 0.8   # detected, persists
    p_orig[1, j], p_neg[1, j] = 0.9, 0.1   # detected, flipped
    p_orig[2, a] = 0.1                     # not detected -> excluded
    out = negation.persistence(probe, p_orig, p_neg, np.full(28, 0.5))
    assert out["all"]["n_detected"] == 2 and out["all"]["persistence"] == 0.5


def test_thresholds_beat_fixed_cutoff_on_rare_label():
    rng = np.random.default_rng(0)
    y = (rng.random((2000, 2)) < [0.3, 0.03]).astype(np.float32)
    probs = np.clip(y * 0.35 + rng.random((2000, 2)) * 0.3, 0, 1)   # positives ~0.35-0.65
    thr = metrics.tune_thresholds(y, probs)
    assert thr[1] < 0.5
    tuned = metrics.scores(y, metrics.predict_labels(probs, thr, force_one=False))["macro_f1"]
    fixed = metrics.scores(y, metrics.predict_labels(probs, [0.5, 0.5], force_one=False))["macro_f1"]
    assert tuned > fixed


def test_force_one_label():
    preds = metrics.predict_labels(np.array([[0.1, 0.2], [0.9, 0.1]]), [0.5, 0.5])
    assert preds.tolist() == [[False, True], [True, False]]


def test_paired_bootstrap_detects_better_system():
    rng = np.random.default_rng(1)
    y = (rng.random((800, 5)) < 0.2)
    good = y ^ (rng.random(y.shape) < 0.05)
    bad = y ^ (rng.random(y.shape) < 0.25)
    b = metrics.paired_bootstrap(y.astype(float), bad, good, n_boot=500)
    assert b["diff"] > 0 and b["ci_low"] > 0 and b["p_b_not_better"] < 0.01
    same = metrics.paired_bootstrap(y.astype(float), good, good, n_boot=200)
    assert same["diff"] == 0 and same["ci_low"] == same["ci_high"] == 0


@pytest.mark.parametrize("lora", [False, True])
def test_tiny_finetune_learns_and_predicts(lora):
    y = _labels()
    model, tok = tiny_model_and_tokenizer(TEXTS, vocab_size=200)
    cfg = finetune.FTConfig(model_name="tiny", lora=lora, lr=5e-3 if lora else 2e-3,
                            epochs=15, batch_size=16, warmup_ratio=0.0, fp16=False)
    model = finetune.maybe_lora(model, cfg)
    params = finetune.count_params(model)
    if lora:
        assert params["trainable_share"] < 1.0
    before = finetune.eval_loss(model, tok, TEXTS, y, cfg, torch.device("cpu"))
    info = finetune.train(model, tok, TEXTS, y, TEXTS, y, cfg, device=torch.device("cpu"), log_fn=None)
    assert info["best_dev_loss"] < before
    assert info["history"][-1]["train_loss"] < info["history"][0]["train_loss"]
    probs = finetune.predict_proba(model, tok, TEXTS[:8], cfg)
    assert probs.shape == (8, 28) and np.all((probs >= 0) & (probs <= 1))


def test_best_checkpoint_is_restored():
    """train() must return the weights of the lowest dev-loss epoch, not the last one."""
    y = _labels()
    model, tok = tiny_model_and_tokenizer(TEXTS, vocab_size=200)
    cfg = finetune.FTConfig(model_name="tiny", lr=2e-3, epochs=6, batch_size=16,
                            warmup_ratio=0.0, fp16=False)
    rng = np.random.default_rng(0)
    y_dev = rng.permutation(y)  # mismatched dev labels -> dev loss bottoms out early
    info = finetune.train(model, tok, TEXTS, y, TEXTS, y_dev, cfg, device=torch.device("cpu"), log_fn=None)
    final = finetune.eval_loss(model, tok, TEXTS, y_dev, cfg, torch.device("cpu"))
    assert final == pytest.approx(info["best_dev_loss"], rel=1e-4)
    assert info["best_dev_loss"] == pytest.approx(min(h["dev_loss"] for h in info["history"]))
