"""Negation stress test.

Bag-of-words models score "I'm not happy" almost the same as "I'm happy"
because "happy" dominates the features. This module builds two probe sets:

1. *Rewritten test comments*: real test-set comments whose gold label is a
   single clear emotion and which match exactly one simple negation rule
   ("I love" -> "I don't love", "is great" -> "is not great").
2. *Templates*: controlled minimal pairs ("I am grateful." / "I am not grateful.").

The metric is **label persistence**: of the probes where the model predicts the
target emotion on the original sentence, the share where it still predicts it
after negation. Lower is better. A negated sentence has no single correct
label ("not happy" may be sadness, disappointment or neutral), so we only ask
the model to stop asserting the original emotion.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .data import LABEL2ID, LABELS

TARGETS = {
    "admiration", "amusement", "anger", "annoyance", "approval", "caring",
    "disappointment", "disapproval", "disgust", "excitement", "fear",
    "gratitude", "joy", "love", "nervousness", "optimism", "pride",
    "remorse", "sadness",
}

_ADV = r"(so\s+|really\s+|very\s+|pretty\s+|super\s+)?"
_FEEL = (
    "happy|glad|excited|proud|sad|angry|upset|sorry|scared|afraid|worried|"
    "thankful|grateful|disappointed|annoyed|impressed|pissed|mad|nervous|"
    "jealous|hopeful|relieved|amazed|confused"
)
_QUAL = (
    "good|great|amazing|awesome|beautiful|cool|funny|hilarious|nice|wonderful|"
    "fantastic|perfect|brilliant|bad|terrible|awful|horrible|sad|disgusting|"
    "annoying|stupid|gross|scary|cute|adorable|sweet|lovely|right|wrong"
)

RULES = [
    # I love it -> I don't love it
    (re.compile(r"\b(I|i|we|We)\s+(love|like|enjoy|appreciate|adore|hate|miss)\b"),
     r"\1 don't \2"),
    # I'm so happy -> I'm not so happy
    (re.compile(rf"\b(I|i)(?:'m|’m| am)\s+{_ADV}({_FEEL})\b"), r"\1'm not \2\3"),
    # it's great / that is amazing -> it is not great
    (re.compile(rf"\b(it|It|that|That|this|This)(?:'s|’s| is)\s+{_ADV}({_QUAL})\b"),
     r"\1 is not \2\3"),
    # was/were/are awesome -> was not awesome
    (re.compile(rf"\b(was|were|are)\s+{_ADV}({_QUAL})\b"), r"\1 not \2\3"),
]

_ALREADY_NEGATED = re.compile(
    r"\b(not|no|nah|never|nothing|nobody|none|neither|nor|without|"
    r"dont|cant|wont|didnt|doesnt|isnt|wasnt|arent|aint|shouldnt|wouldnt|couldnt)\b|n't|n’t",
    re.I,
)


def negate(text: str) -> str | None:
    """Return the text with exactly one negation inserted, else None.

    Skips texts that already contain a negator (double negatives are
    ambiguous) and texts matching more than one rule site.
    """
    if _ALREADY_NEGATED.search(text):
        return None
    hits = [(rule, repl) for rule, repl in RULES for _ in rule.finditer(text)]
    if len(hits) != 1:
        return None
    rule, repl = hits[0]
    return rule.sub(repl, text, count=1)


def build_rewritten(texts, y: np.ndarray) -> pd.DataFrame:
    """Probe pairs from real comments with a single gold label in TARGETS."""
    rows = []
    for text, labels in zip(texts, y, strict=False):
        idx = np.flatnonzero(labels)
        if len(idx) != 1 or LABELS[idx[0]] not in TARGETS:
            continue
        neg = negate(text)
        if neg is not None:
            rows.append({"original": text, "negated": neg, "label": LABELS[idx[0]], "source": "test"})
    return pd.DataFrame(rows, columns=["original", "negated", "label", "source"])


TEMPLATE_WORDS = {
    "joy": ["happy", "delighted", "thrilled"],
    "sadness": ["sad", "heartbroken", "miserable"],
    "anger": ["angry", "furious", "livid"],
    "annoyance": ["annoyed", "irritated"],
    "gratitude": ["grateful", "thankful"],
    "fear": ["scared", "terrified", "afraid"],
    "nervousness": ["nervous", "anxious"],
    "excitement": ["excited", "pumped"],
    "disappointment": ["disappointed", "let down"],
    "pride": ["proud"],
    "optimism": ["hopeful", "optimistic"],
    "admiration": ["impressed", "in awe"],
    "remorse": ["sorry", "regretful"],
    "disgust": ["disgusted", "grossed out"],
}
TEMPLATE_FRAMES = [
    ("I am {w}.", "I am not {w}."),
    ("I'm {w} about this.", "I'm not {w} about this."),
    ("Honestly, I feel {w}.", "Honestly, I don't feel {w}."),
    ("We were {w} with the result.", "We were not {w} with the result."),
]
LOVE_PAIRS = [
    ("I love this.", "I don't love this."),
    ("I love how it turned out.", "I don't love how it turned out."),
    ("We love this place.", "We don't love this place."),
]


def build_templates() -> pd.DataFrame:
    rows = []
    for label, words in TEMPLATE_WORDS.items():
        for w in words:
            for pos, neg in TEMPLATE_FRAMES:
                rows.append({"original": pos.format(w=w), "negated": neg.format(w=w),
                             "label": label, "source": "template"})
    for pos, neg in LOVE_PAIRS:
        rows.append({"original": pos, "negated": neg, "label": "love", "source": "template"})
    return pd.DataFrame(rows)


def build_probe_set(test_texts, test_y) -> pd.DataFrame:
    return pd.concat([build_rewritten(test_texts, test_y), build_templates()], ignore_index=True)


def persistence(probe: pd.DataFrame, probs_orig: np.ndarray, probs_neg: np.ndarray,
                thresholds) -> dict:
    """Label persistence and mean probability drop, overall and per source."""
    idx = probe["label"].map(LABEL2ID).to_numpy()
    thr = np.asarray(thresholds)[idx]
    rows = np.arange(len(probe))
    p_orig = probs_orig[rows, idx]
    p_neg = probs_neg[rows, idx]
    detected = p_orig >= thr
    persists = detected & (p_neg >= thr)

    def summarise(mask):
        d = detected & mask
        return {
            "n_probes": int(mask.sum()),
            "n_detected": int(d.sum()),
            "persistence": float(persists[mask].sum() / max(d.sum(), 1)),
            "mean_prob_drop": float((p_orig[d] - p_neg[d]).mean()) if d.any() else 0.0,
        }

    out = {"all": summarise(np.ones(len(probe), bool))}
    for src in sorted(probe["source"].unique()):
        out[src] = summarise((probe["source"] == src).to_numpy())
    return out
