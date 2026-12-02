"""Shared training loop (Plan section 7; spec docs/specs/H-10_training_loop.md). H-10 extension: Sheghaf; spec and
review: Nouran.

The SAME loop trains every PyTorch model, quantum or classical, so comparisons are fair: class-weighted
cross-entropy (weights ~ 1 / sqrt(family count), D11 part 1), Adam, mini-batches.

    result = fit(model, X, y, n_classes, X_val=X_val, y_val=y_val, lr=0.01, batch_size=256, seed=0)
    proba = predict_proba(model, X_test)       # [n, n_classes]; p = proba.argmax(1), attack_score = 1 - proba[:, 0]

fit() scores the validation block after every `eval_every` epochs (macro-F1 from fqml.eval.metrics), keeps a copy
of the best weights, stops on patience / max_epochs / max_seconds, and leaves the model holding the BEST weights,
not the last ones. The validation block only chooses the epoch; the test block is never seen here. A VQC trained
with shots is scored on validation with exact outputs, so shots change only its gradients (E5; review 29 Nov).

train() and evaluate() are the Phase 0 API, kept unchanged for old callers.
"""
from __future__ import annotations

import copy
import math
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn

from fqml.eval.metrics import multiclass

SELECT = ("macro_f1",)          # what fit() selects the epoch on (binary models: macro-F1 of the 2 classes)


def class_weights(y, n_classes, allow_absent=False):
    """Loss weight per class, proportional to 1 / sqrt(count in the training sample), mean 1 (D11 part 1).

    allow_absent=False: the Phase 0 behaviour, unchanged (a class with no rows is counted as one row).
    allow_absent=True: a class with no training rows gets weight 0 and the mean is taken over the classes that are
    present. Protocol B can hold out every type of a family (Spoofing in fold 0); the model keeps an output for it.
    """
    if not allow_absent:
        counts = np.maximum(np.bincount(y, minlength=n_classes), 1)
        w = 1.0 / np.sqrt(counts)            # inverse square-root frequency
        return torch.tensor(w / w.mean(), dtype=torch.float32)
    counts = np.bincount(np.asarray(y), minlength=n_classes).astype(np.float64)
    present = counts > 0
    if not present.any():
        raise ValueError("no training rows")
    w = np.zeros(n_classes)
    w[present] = 1.0 / np.sqrt(counts[present])
    return torch.tensor(w / w[present].mean(), dtype=torch.float32)


def train(model, X, y, n_classes, epochs=10, batch_size=32, lr=0.01, seed=0, on_epoch=None):
    g = torch.Generator().manual_seed(seed)
    Xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.long)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(y, n_classes))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for epoch in range(epochs):
        perm = torch.randperm(len(Xt), generator=g)
        total = 0.0
        for i in range(0, len(Xt), batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()
            loss = loss_fn(model(Xt[idx]), yt[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        if on_epoch:
            on_epoch(epoch, total / len(Xt))


@torch.no_grad()
def evaluate(model, X, y, return_proba=False):
    """Phase 0 API: {"macro_f1", "accuracy"}; with return_proba=True also "proba" (see predict_proba). The default
    keeps the old keys only, so callers that log every value as a metric keep working."""
    model.eval()
    pred = model(torch.tensor(X, dtype=torch.float32)).argmax(dim=1).numpy()
    out = {"macro_f1": f1_score(y, pred, average="macro"), "accuracy": accuracy_score(y, pred)}
    if return_proba:
        out["proba"] = predict_proba(model, X)
    return out


# ---- H-10: probabilities, validation and early stopping --------------------------------------------
def _device_dtype(model):
    """Device and floating dtype of the model's parameters (CPU float32 for a model without parameters)."""
    p = next(iter(model.parameters()), None)
    if p is None or not p.dtype.is_floating_point:
        return torch.device("cpu"), torch.float32
    return p.device, p.dtype


@torch.no_grad()
def predict_proba(model, X, batch_size=8192):
    """[n, n_classes] float32 class probabilities (softmax of the logits), rows sum to 1. Computed in batches with
    the model in eval mode; the model's train/eval mode is restored afterwards."""
    was_training = model.training
    model.eval()
    device, dtype = _device_dtype(model)
    Xt = torch.as_tensor(X)
    out = []
    for i in range(0, len(Xt), batch_size):
        logits = model(Xt[i:i + batch_size].to(device=device, dtype=dtype))
        out.append(torch.softmax(logits.double(), dim=1).float().cpu())
    model.train(was_training)
    if not out:
        raise ValueError("predict_proba needs at least one row")
    return torch.cat(out).numpy()


@dataclass
class FitResult:
    best_epoch: int                    # epoch whose weights the model holds at the end (1-based)
    best_score: float                  # validation macro-F1 at best_epoch
    stopped_because: str               # "patience" | "max_epochs" | "max_seconds"
    history: list = field(default_factory=list)   # per evaluation: epoch, train_loss, val_macro_f1, seconds
    n_params: int = 0                  # trainable parameters
    epochs_run: int = 0
    seconds: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def _val_macro_f1(model, X_val, y_val, families) -> float:
    """Validation macro-F1 with exact outputs: a model with `shots` set has them switched off while it is scored and
    switched back on after, so the epoch is never chosen on noisy scores (E5: shots act only in the gradients)."""
    shots = getattr(model, "shots", None)
    if shots:
        model.shots = None
    try:
        p = predict_proba(model, X_val).argmax(axis=1)
    finally:
        if shots:
            model.shots = shots
    return multiclass(y_val, p, families)["macro_f1"]


def fit(model, X, y, n_classes, *, X_val, y_val, max_epochs=100, batch_size=256, lr=0.01, seed=0, patience=10,
        eval_every=1, select="macro_f1", max_seconds=None, on_epoch=None, weight_decay=0.0, allow_absent=False,
        families=None) -> FitResult:
    """Train `model` on (X, y), choose the epoch on (X_val, y_val), and leave the model holding the best weights.

    X, X_val      float in [0, pi], [n, n_features] (already preprocessed for the fold, DATA-6)
    y, y_val      int family index of the task (8-class, c7m or binary)
    patience      stop after this many evaluations without a strictly better validation score
    batch_size    256 by default, the E0 batch (D11 part 2)
    max_seconds   stop once training has run this long (Colab / Kaggle limits); None = no limit
    on_epoch      called after every epoch as on_epoch(epoch, train_loss, val_score); val_score is None on
                  epochs that were not evaluated
    weight_decay  Adam weight decay (a tuning setting, D11 part 2)
    allow_absent  passed to class_weights: a family may have no training rows (protocol B)
    families      class names for the validation scores (default "0", "1", ...)

    Determinism: the batch order comes from a torch.Generator seeded with `seed`; anything else random inside the
    model (dropout) draws from a forked RNG seeded with `seed`, so the global torch RNG is left exactly as it was.
    Threads (torch.set_num_threads, D2) are the caller's job."""
    if select not in SELECT:
        raise ValueError(f"select must be one of {SELECT}, got {select!r}")
    if min(max_epochs, batch_size, patience, eval_every) < 1:
        raise ValueError("max_epochs, batch_size, patience and eval_every must be >= 1")
    y = np.array(y, dtype=np.int64)            # a copy: labels read from parquet can be read-only arrays
    y_val = np.array(y_val, dtype=np.int64)
    if len(X) != len(y) or len(X_val) != len(y_val) or not len(y) or not len(y_val):
        raise ValueError("X / y and X_val / y_val must be non-empty and of matching lengths")
    families = list(families) if families is not None else [str(i) for i in range(n_classes)]
    if len(families) != n_classes:
        raise ValueError(f"{len(families)} family names for {n_classes} classes")

    device, dtype = _device_dtype(model)
    Xt = torch.as_tensor(X).to(device=device, dtype=dtype)
    yt = torch.as_tensor(y).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(y, n_classes, allow_absent).to(device=device, dtype=dtype))
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(trainable, lr=lr, weight_decay=weight_decay)
    order = torch.Generator().manual_seed(seed)

    history, best_state, best_score, best_epoch = [], None, -math.inf, 0
    since_best, stopped, epoch = 0, "max_epochs", 0
    t0 = time.perf_counter()
    cuda = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=cuda):
        torch.default_generator.manual_seed(seed)
        for d in cuda:
            with torch.cuda.device(d):
                torch.cuda.manual_seed(seed)
        for epoch in range(1, max_epochs + 1):
            model.train()
            perm = torch.randperm(len(yt), generator=order)
            total = 0.0
            for i in range(0, len(perm), batch_size):
                idx = perm[i:i + batch_size].to(device)
                opt.zero_grad()
                loss = loss_fn(model(Xt[idx]), yt[idx])
                loss.backward()
                opt.step()
                total += loss.item() * len(idx)
            train_loss = total / len(yt)
            out_of_time = max_seconds is not None and time.perf_counter() - t0 >= max_seconds
            score = None
            if epoch % eval_every == 0 or epoch == max_epochs or out_of_time:
                score = _val_macro_f1(model, X_val, y_val, families)
                history.append({"epoch": epoch, "train_loss": train_loss, "val_macro_f1": score,
                                "seconds": round(time.perf_counter() - t0, 3)})
                if score > best_score:
                    best_score, best_epoch, since_best = score, epoch, 0
                    best_state = copy.deepcopy(model.state_dict())
                else:
                    since_best += 1
            if on_epoch is not None:
                on_epoch(epoch, train_loss, score)
            if score is not None and since_best >= patience:
                stopped = "patience"
                break
            if out_of_time:
                stopped = "max_seconds"
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return FitResult(best_epoch=best_epoch, best_score=float(best_score) if best_state is not None else math.nan,
                     stopped_because=stopped, history=history,
                     n_params=sum(p.numel() for p in trainable), epochs_run=epoch,
                     seconds=round(time.perf_counter() - t0, 3))
