"""Fine-tune a pretrained transformer for multi-label emotion classification.

Plain PyTorch loop (no Trainer) so every step is visible: dynamic padding,
BCE-with-logits over 28 sigmoid outputs, AdamW with linear warm-up/decay,
gradient clipping, mixed precision on GPU, and checkpoint selection on dev loss.
LoRA (via PEFT) is a flag, so full fine-tuning and adapters run through the
same code and can be compared like for like.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import ID2LABEL_MAP, LABEL2ID, NUM_LABELS


@dataclass
class FTConfig:
    model_name: str = "distilbert-base-uncased"
    max_len: int = 64
    batch_size: int = 32
    eval_batch_size: int = 128
    lr: float = 5e-5
    epochs: int = 3
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    lora: bool = False
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.1
    seed: int = 42
    fp16: bool = True
    max_steps: int | None = None  # for smoke tests

    def to_dict(self):
        return asdict(self)


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def default_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_pretrained(cfg: FTConfig):
    """Tokenizer + classification head on a pretrained encoder (downloads from the HF hub)."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(cfg.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model_name, num_labels=NUM_LABELS, problem_type="multi_label_classification",
        id2label=ID2LABEL_MAP, label2id=LABEL2ID,
    )
    return maybe_lora(model, cfg), tok


def maybe_lora(model, cfg: FTConfig):
    if not cfg.lora:
        return model
    from peft import LoraConfig, TaskType, get_peft_model

    lcfg = LoraConfig(task_type=TaskType.SEQ_CLS, r=cfg.lora_r, lora_alpha=cfg.lora_alpha,
                      lora_dropout=cfg.lora_dropout, target_modules=_lora_targets(model))
    return get_peft_model(model, lcfg)


def _lora_targets(model) -> list[str]:
    names = {n.rsplit(".", 1)[-1] for n, _ in model.named_modules()}
    for pair in (["q_lin", "v_lin"], ["query", "value"], ["q_proj", "v_proj"]):
        if set(pair) <= names:
            return pair
    raise ValueError("Could not find attention projections for LoRA")


def count_params(model) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_params": total, "trainable_params": trainable,
            "trainable_share": trainable / total}


def _loader(tok, texts, y, batch_size, max_len, shuffle, seed=0):
    idx = list(range(len(texts)))

    def collate(batch_idx):
        enc = tok([texts[i] for i in batch_idx], padding=True, truncation=True,
                  max_length=max_len, return_tensors="pt")
        enc.pop("token_type_ids", None)
        if y is not None:
            enc["labels"] = torch.from_numpy(y[batch_idx])
        return enc

    gen = torch.Generator().manual_seed(seed)
    return DataLoader(idx, batch_size=batch_size, shuffle=shuffle, collate_fn=collate, generator=gen)


@torch.no_grad()
def predict_proba(model, tok, texts, cfg: FTConfig, device=None) -> np.ndarray:
    device = device or next(model.parameters()).device
    model.eval()
    out = []
    for batch in _loader(tok, list(texts), None, cfg.eval_batch_size, cfg.max_len, False):
        batch = {k: v.to(device) for k, v in batch.items()}
        with _autocast(device, cfg):
            logits = model(**batch).logits
        out.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, NUM_LABELS), np.float32)


@torch.no_grad()
def eval_loss(model, tok, texts, y, cfg, device) -> float:
    model.eval()
    total, n = 0.0, 0
    for batch in _loader(tok, texts, y, cfg.eval_batch_size, cfg.max_len, False):
        batch = {k: v.to(device) for k, v in batch.items()}
        with _autocast(device, cfg):
            logits = model(**{k: v for k, v in batch.items() if k != "labels"}).logits
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits.float(), batch["labels"], reduction="sum")
        total += loss.item()
        n += batch["labels"].numel()
    return total / max(n, 1)


def _autocast(device, cfg):
    enabled = cfg.fp16 and device.type == "cuda"
    return torch.autocast(device_type=device.type, dtype=torch.float16, enabled=enabled)


def train(model, tok, train_texts, y_train, dev_texts, y_dev, cfg: FTConfig,
          device=None, log_fn=print) -> dict:
    """Train in place, restore the best-dev-loss weights, return the history."""
    set_seed(cfg.seed)
    device = device or default_device()
    model.to(device)

    loader = _loader(tok, train_texts, y_train, cfg.batch_size, cfg.max_len, True, cfg.seed)
    steps_per_epoch = len(loader)
    total_steps = cfg.max_steps or cfg.epochs * steps_per_epoch
    warmup = int(cfg.warmup_ratio * total_steps)

    decay, no_decay = [], []
    for _n, p in model.named_parameters():
        if p.requires_grad:
            (no_decay if p.ndim < 2 else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=cfg.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(warmup, 1) if s < warmup
        else max(0.0, (total_steps - s) / max(total_steps - warmup, 1)))
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.fp16 and device.type == "cuda")

    history, best_loss, best_state, step = [], math.inf, None, 0
    t0 = time.time()
    for epoch in range(math.ceil(total_steps / steps_per_epoch)):
        model.train()
        running, seen = 0.0, 0
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch.pop("labels")
            with _autocast(device, cfg):
                logits = model(**batch).logits
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits.float(), labels)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += loss.item() * len(labels)
            seen += len(labels)
            step += 1
            if step >= total_steps:
                break
        dev_loss = eval_loss(model, tok, dev_texts, y_dev, cfg, device)
        rec = {"epoch": epoch + 1, "step": step, "train_loss": running / max(seen, 1),
               "dev_loss": dev_loss, "elapsed_s": round(time.time() - t0, 1)}
        history.append(rec)
        if log_fn:
            log_fn(rec)
        if dev_loss < best_loss:
            best_loss = dev_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if step >= total_steps:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return {"history": history, "best_dev_loss": best_loss, "train_seconds": time.time() - t0,
            "steps": step, "device": device.type, **count_params(model)}

