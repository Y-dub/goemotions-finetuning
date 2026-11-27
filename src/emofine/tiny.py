"""A tiny randomly initialised BERT + word-level tokenizer built offline.

Used by tests and the ``--smoke`` flag to exercise the full fine-tuning path
(tokenise -> train -> checkpoint -> predict -> evaluate) without downloading
pretrained weights. Its scores are meaningless; only the plumbing is tested.
"""

from __future__ import annotations

from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, trainers
from transformers import BertConfig, BertForSequenceClassification, PreTrainedTokenizerFast

from .data import ID2LABEL_MAP, LABEL2ID, NUM_LABELS

SPECIAL = ["[PAD]", "[UNK]", "[CLS]", "[SEP]"]


def build_tokenizer(texts, vocab_size: int = 5000) -> PreTrainedTokenizerFast:
    tok = Tokenizer(models.WordLevel(unk_token="[UNK]"))
    tok.normalizer = normalizers.Lowercase()
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tok.train_from_iterator(texts, trainers.WordLevelTrainer(vocab_size=vocab_size,
                                                             special_tokens=SPECIAL))
    return PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]",
                                   cls_token="[CLS]", sep_token="[SEP]")


def build_model(vocab_size: int, hidden: int = 64, layers: int = 2, heads: int = 2):
    cfg = BertConfig(vocab_size=vocab_size, hidden_size=hidden, num_hidden_layers=layers,
                     num_attention_heads=heads, intermediate_size=hidden * 2,
                     max_position_embeddings=128, num_labels=NUM_LABELS,
                     problem_type="multi_label_classification",
                     id2label=ID2LABEL_MAP, label2id=LABEL2ID)
    return BertForSequenceClassification(cfg)


def tiny_model_and_tokenizer(texts, vocab_size: int = 5000):
    tok = build_tokenizer(texts, vocab_size)
    return build_model(len(tok)), tok
