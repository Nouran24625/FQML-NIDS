"""Shared training loop (H-10): the eight tests of docs/specs/H-10_training_loop.md section 3."""
import copy

import numpy as np
import pytest
import torch

from fqml.eval.metrics import multiclass
from fqml.models.classical import build
from fqml.models.mlp import MatchedMLP
from fqml.train.loop import FitResult, class_weights, evaluate, fit, predict_proba, train


def blobs(n=400, k=3, d=8, seed=0, spread=0.35):
    """k separable groups of points in [0, pi]^d, labels 0..k-1."""
    rng = np.random.default_rng(seed)
    centers = np.random.default_rng(100).uniform(0.4, np.pi - 0.4, size=(k, d))
    y = rng.integers(0, k, n)
    X = np.clip(centers[y] + rng.normal(0.0, spread, (n, d)), 0.0, np.pi).astype(np.float32)
    return X, y


def same_weights(a, b):
    return all(torch.equal(u, v) for u, v in zip(a.state_dict().values(), b.state_dict().values()))


def no_seconds(history):
    return [{k: v for k, v in h.items() if k != "seconds"} for h in history]


# ---- 1. early stopping restores the best weights --------------------------------------------------
def test_early_stopping_restores_best_weights():
    X, y = blobs(k=2)
    X_val, y_val = blobs(k=2, seed=1)
    y_val = 1 - y_val                  # validation labels flipped: the better the model fits, the worse it scores
    model = MatchedMLP(8, 2, target_params=64, seed=0)
    states = {}
    r = fit(model, X, y, 2, X_val=X_val, y_val=y_val, max_epochs=30, patience=3, lr=0.05, batch_size=32,
            on_epoch=lambda e, loss, s: states.__setitem__(e, copy.deepcopy(model.state_dict())))
    last = r.history[-1]["epoch"]
    assert isinstance(r, FitResult) and r.stopped_because == "patience"
    assert r.best_epoch < last
    final = multiclass(y_val, predict_proba(model, X_val).argmax(1), ["0", "1"])["macro_f1"]
    assert final == r.best_score
    assert all(torch.equal(v, states[r.best_epoch][k]) for k, v in model.state_dict().items())
    assert not all(torch.equal(v, states[last][k]) for k, v in model.state_dict().items())


# ---- 2. patience ----------------------------------------------------------------------------------
def test_patience_stops_after_no_improvement():
    X, y = blobs()
    model = MatchedMLP(8, 3, target_params=64, seed=0)
    r = fit(model, X, y, 3, X_val=X, y_val=y, max_epochs=50, patience=2, lr=0.0)   # lr 0: the score never moves
    assert r.stopped_because == "patience"
    assert r.best_epoch == 1 and r.history[-1]["epoch"] == 3 and r.epochs_run == 3


# ---- 3. time limit --------------------------------------------------------------------------------
def test_time_limit():
    X, y = blobs(n=3000)
    model = MatchedMLP(8, 3, target_params=3000, seed=0)
    r = fit(model, X, y, 3, X_val=X[:300], y_val=y[:300], max_epochs=100_000, patience=100_000, lr=1e-4,
            batch_size=8, max_seconds=0.5)
    assert r.stopped_because == "max_seconds"
    assert r.best_epoch >= 1 and r.epochs_run < 100_000 and r.history[-1]["epoch"] == r.epochs_run


# ---- 4. determinism -------------------------------------------------------------------------------
def test_same_seed_same_result_and_global_rng_untouched():
    X, y = blobs()
    X_val, y_val = blobs(seed=1)
    models = [MatchedMLP(8, 3, target_params=64, seed=0) for _ in range(3)]
    dropout = [build("mlp_large", n_in=8, n_classes=3, seed=0, dropout=0.5) for _ in range(2)]
    before = torch.get_rng_state().clone()
    kw = dict(X_val=X_val, y_val=y_val, max_epochs=4, patience=10, lr=0.02, batch_size=32)
    r = [fit(m, X, y, 3, seed=s, **kw) for m, s in zip(models, (0, 0, 1))]
    rd = [fit(m, X, y, 3, seed=0, **kw) for m in dropout]
    assert torch.equal(torch.get_rng_state(), before)               # the global torch RNG is left as it was
    assert same_weights(models[0], models[1]) and no_seconds(r[0].history) == no_seconds(r[1].history)
    assert not same_weights(models[0], models[2])                    # another seed, another batch order
    assert same_weights(*dropout) and no_seconds(rd[0].history) == no_seconds(rd[1].history)


# ---- 5. every model -------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["vqc", "vqc_lin", "vqc_noent", "mlp_p64", "mlp_p3000"])
@pytest.mark.parametrize("n_classes", [2, 8])
def test_every_model(name, n_classes):
    X, y = blobs(n=64, k=n_classes)
    X_val, y_val = blobs(n=32, k=n_classes, seed=1)
    model = build(name, n_in=8, n_classes=n_classes, seed=0)
    r = fit(model, X, y, n_classes, X_val=X_val, y_val=y_val, max_epochs=2, batch_size=32, lr=0.01)
    assert 1 <= r.best_epoch <= 2 and len(r.history) == 2 and r.n_params > 0
    assert predict_proba(model, X_val).shape == (32, n_classes)


# ---- 6. probabilities -----------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["vqc", "mlp_p64"])
def test_predict_proba(name):
    X, _ = blobs(n=123, k=8)
    model = build(name, n_in=8, n_classes=8, seed=0)
    model.train()
    proba = predict_proba(model, X, batch_size=50)                   # uneven last batch
    assert proba.shape == (123, 8) and proba.dtype == np.float32
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)
    with torch.no_grad():
        logits = model(torch.as_tensor(X)).numpy()
    assert (proba.argmax(axis=1) == logits.argmax(axis=1)).all()
    assert model.training                                            # the caller's mode is restored


# ---- 7. absent family -----------------------------------------------------------------------------
def test_absent_family():
    y = np.array([0] * 40 + [1] * 10 + [3] * 4)                      # class 2 has no rows
    w = class_weights(y, 4, allow_absent=True)
    assert w[2] == 0 and torch.isfinite(w).all() and (w[[0, 1, 3]] > 0).all()
    assert float(w[[0, 1, 3]].mean()) == pytest.approx(1.0)
    old = 1.0 / np.sqrt(np.maximum(np.bincount(y, minlength=4), 1))
    assert torch.equal(class_weights(y, 4), torch.tensor(old / old.mean(), dtype=torch.float32))   # unchanged
    X, _ = blobs(n=len(y), k=4)
    X_val, y_val = blobs(n=40, k=4, seed=1)
    r = fit(MatchedMLP(8, 4, target_params=64, seed=0), X, y, 4, X_val=X_val, y_val=y_val, max_epochs=2,
            allow_absent=True)
    assert r.best_epoch >= 1


# ---- 8. the Phase 0 API still works ---------------------------------------------------------------
def test_old_train_and_evaluate():
    X, y = blobs(k=2)
    model = MatchedMLP(8, 2, target_params=64, seed=0)
    losses = []
    train(model, X, y, n_classes=2, epochs=2, lr=0.01, seed=0, on_epoch=lambda e, loss: losses.append(loss))
    assert len(losses) == 2
    m = evaluate(model, X, y)
    assert set(m) == {"macro_f1", "accuracy"}                        # old callers log every value as a metric
    m = evaluate(model, X, y, return_proba=True)
    assert m["proba"].shape == (len(y), 2)


def test_bad_arguments():
    X, y = blobs()
    with pytest.raises(ValueError):
        fit(MatchedMLP(8, 3, target_params=64, seed=0), X, y, 3, X_val=X, y_val=y, select="accuracy")
    with pytest.raises(ValueError):
        fit(MatchedMLP(8, 3, target_params=64, seed=0), X, y[:-1], 3, X_val=X, y_val=y)


# ---- review of 29 Nov (Nouran): exact validation for shot-trained VQCs, batch 256 by default --------------------
def test_shot_trained_vqc_is_scored_exactly_on_validation():
    from fqml.train.loop import _val_macro_f1

    X, y = blobs(n=64, k=8)
    X_val, y_val = blobs(n=48, k=8, seed=1)
    names = [str(i) for i in range(8)]
    model = build("vqc", n_in=8, n_classes=8, seed=0, shots=16, shot_grad="shift")
    exact = multiclass(y_val, predict_proba(_exact_copy(model), X_val).argmax(1), names)["macro_f1"]
    assert _val_macro_f1(model, X_val, y_val, names) == exact and model.shots == 16     # shots back on after
    r = fit(model, X, y, 8, X_val=X_val, y_val=y_val, max_epochs=1, batch_size=32, lr=0.05)
    assert model.shots == 16
    final = multiclass(y_val, predict_proba(_exact_copy(model), X_val).argmax(1), names)["macro_f1"]
    assert r.best_score == final                       # the chosen epoch's score is the exact one


def _exact_copy(model):
    m = copy.deepcopy(model)
    m.shots = None
    return m


def test_default_batch_is_256():
    import inspect
    assert inspect.signature(fit).parameters["batch_size"].default == 256
