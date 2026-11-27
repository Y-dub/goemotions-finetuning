"""Load the GoEmotions dataset (Demszky et al., 2020) as multi-label targets.

58k Reddit comments, 27 emotions + neutral, ~18% of comments carry more than
one label. Files are fetched from the official google-research GitHub repo.
"""

from __future__ import annotations

import csv
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

LABELS = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring",
    "confusion", "curiosity", "desire", "disappointment", "disapproval",
    "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief",
    "joy", "love", "nervousness", "optimism", "pride", "realization",
    "relief", "remorse", "sadness", "surprise", "neutral",
]
NUM_LABELS = len(LABELS)
LABEL2ID = {name: i for i, name in enumerate(LABELS)}
ID2LABEL_MAP = dict(enumerate(LABELS))

URL = (
    "https://raw.githubusercontent.com/google-research/google-research/"
    "master/goemotions/data/{split}.tsv"
)
SPLITS = ("train", "dev", "test")


def download(data_dir: str | Path = "data") -> Path:
    """Download the three splits if they are not already present."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        path = data_dir / f"{split}.tsv"
        if not path.exists():
            urllib.request.urlretrieve(URL.format(split=split), path)
    return data_dir


def parse_labels(field: str) -> list[int]:
    return [int(x) for x in str(field).split(",") if x != ""]


def read_split(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(
        path, sep="\t", header=None, names=["text", "labels", "id"],
        quoting=csv.QUOTE_NONE, dtype=str, keep_default_na=False,
    )
    df["labels"] = df["labels"].map(parse_labels)
    return df


def to_multi_hot(label_lists, num_labels: int = NUM_LABELS) -> np.ndarray:
    y = np.zeros((len(label_lists), num_labels), dtype=np.float32)
    for row, labels in enumerate(label_lists):
        y[row, labels] = 1.0
    return y


def load(data_dir: str | Path = "data", download_missing: bool = True):
    """Return {split: (texts, Y)} with Y an (n, 28) float32 multi-hot matrix."""
    data_dir = Path(data_dir)
    if download_missing:
        download(data_dir)
    out = {}
    for split in SPLITS:
        df = read_split(data_dir / f"{split}.tsv")
        out[split] = (df["text"].tolist(), to_multi_hot(df["labels"]))
    return out
