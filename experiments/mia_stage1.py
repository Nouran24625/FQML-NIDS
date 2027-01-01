"""Membership inference, Stage 1: the canary audit and the loss attack, one run per command (docs/PREREG_MIA.md).
Owner: Nouran. Reviewer: Kareem (PREREG_MIA, experiments/priv5_fed_audit.py).

    python -m experiments.mia_stage1 --model vqc --arm fed10 --seed 0 --gate1 <record>
    python -m experiments.mia_stage1 --model mlp_p64 --arm dp4 --seed 2 --canaries secondary --gate1 <record>
    python -m experiments.mia_stage1 --model vqc --arm exact --seed 0 --smoke        # pipeline check, tiny sizes
    python -m experiments.mia_stage1 --list --gate1 <record>                         # every run still to do

PREREG_MIA runs after Gate 1. A full-size run refuses to start without --gate1, a reference to ONE specific record of
the sign-off (gate1_record): a comment or review on a pull request or issue of this repository,
  https://github.com/Nouran24625/FQML-NIDS/pull/<n>#issuecomment-<id>   (or #pullrequestreview-<id>, #discussion_r<id>)
or a line of a committed file, <40-hex commit>:<path>#L<line> (e.g. the sign-off line of docs/DECISIONS.md). The code
checks that the reference names one record, and the same record is written into every result file and the summary;
whether that record is the sign-off is for the reviewers to check against it. A full-size run also refuses a changed
checkout (D14: a dirty run is never reported), and no run writes into a folder that holds runs of the other size.
--smoke runs use tiny sizes, write to runs/mia_smoke/ and end in ".smoke"; they are pipeline checks, never results.

Files and logging: MIA1-... files (format fqml-mia-stage1/1) are pilot files, like PRIV-4's PRIV4-... files: their
run IDs are not INTERFACES section 5 IDs on purpose, so fqml.exp.results.build_log (results_log.csv, E0's result
format) cannot take them. experiments/mia_stage1_summary.py is their only reader; it checks them (no duplicates, no
mixed smoke and full runs, D14 provenance) and writes summary.json, from which any table is made by script.

Stage 1 is sections 5 (canary audit, empirical eps) and 4.1 (loss-threshold attack) of PREREG_MIA, with the metrics of
section 6. LiRA (section 4.2), which alone decides whether an arm leaks (section 7), is Phase 3; nothing here or in
experiments/mia_stage1_summary.py gives a leak verdict.

One run = one model, one arm, one seed, one canary kind (section 3):
  models    vqc, mlp_p64 (same parameter count), vqc_noent (entanglement control); fqml.models.classical.build (CLS-1)
  arms      fed10      FedAvg, 10 clients of 500 members, all 10 train every round, 20 local epochs (157 steps of 64),
                       20 rounds; attackers: outsider and curious server
            fed50      the realistic reference, Kareem's final federated setting (experiments/fed_final.py): 50 IID
                       clients, 20 per round, 100 rounds, 50 local steps of 64; both attackers
            exact      central, dp_fit at eps = inf, on the same members; outsider
            shots1024  central, trained with 1,024 shots (parameter shift, E5); vqc and vqc_noent only; outsider
            dp8 dp4 dp1  central DP-SGD (D13: delta 1e-6, C = 1, Poisson q = 256 / n, sigma for 100 epochs); outsider
  canaries  primary    the audit module's uniform canaries (section 5, decide): the loss attack and the validation
                       scores come from this run
            secondary  rows of the training block with a random wrong label (section 5, reported): a run of its own,
                       so the primary run keeps the client size of section 5
  seeds     0, 1, 2; the row sets, the canaries and the client split depend on the seed only, so every arm and model
            of a seed sees the same records.

Steps of one run:
  1. Protocol A fold 0: training pool, DATA-6 inputs (top 8), E0's early-stopping sample (2,000 validation rows per
     type). Learning rate (and weight decay): E0's fold-0 tuning file, the one PRIV-4 used (path, sha256, commit
     recorded).
  2. Row sets (fqml.privacy.mia.draw_row_sets): 5,000 members, 10,000 non-members, 10,000 reference rows from the
     training pool, disjoint, no 35-feature twin group in two sets. The reference rows are for Phase 3's LiRA; their
     ids are hashed into the result so Phase 3 can check it draws the same ones.
  3. Canaries: 1,000, each included with probability 1/2, all on client 0 in the federated arms.
  4. Training and audit through the PRIV-3 / PRIV-5 code paths: fqml.privacy.audit.run_audit (central) and
     experiments.priv5_fed_audit.run_fed_audit (federated); k = 100 guesses on each side, 95% confidence.
  5. Loss attack (primary runs): outsider on all members against all non-members; curious server (federated) on
     client 0's next update, its members against non-members matched to them (two per member, same attack type).
     AUC with a 95% bootstrap interval over records, TPR at 1% FPR, and at 0.1% for the outsider only.
  6. Validation accuracy (primary runs, every arm): 8-class macro-F1 and attack recall at 1% FPR on the full
     validation block of fold 0 (the threshold from its benign rows). The test block is never read.
  7. One file <out>/runs/<run id>.json, "status": "preliminary" until the Stage 1 results PR is merged.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from fqml.data.folds import fold_rows, load_manifest
from fqml.data.rows import cap_per_label
from fqml.eval.metrics import binary, multiclass
from fqml.exp import e0
from fqml.exp.results import environment, now, read_json, write_json
from fqml.privacy import mia

ROOT = Path(__file__).resolve().parents[1]
FORMAT = "fqml-mia-stage1/1"
STATUS = "preliminary"
DATASET, PROTOCOL, FOLD, FEATURES = "ciciot2023", "A", 0, "top8"
MODELS = ("vqc", "mlp_p64", "vqc_noent")
SHOT_MODELS = ("vqc", "vqc_noent")
ARMS = ("fed10", "fed50", "exact", "shots1024", "dp8", "dp4", "dp1")
FED_ARMS = ("fed10", "fed50")
EPS = {"exact": math.inf, "shots1024": math.inf, "dp8": 8.0, "dp4": 4.0, "dp1": 1.0}
CANARIES = ("primary", "secondary")
SEEDS = (0, 1, 2)
# D13, as PRIV-4 uses it
DELTA, CLIP, BATCH, MAX_EPOCHS, PATIENCE = 1e-6, 1.0, 256, 100, 10
SHOTS = 1_024                              # E5
FED_BATCH, LOCAL_EPOCHS = 64, 20
FED = {"fed10": {"clients": 10, "clients_per_round": 10, "rounds": 20, "local_steps": None},   # steps from 20 epochs
       "fed50": {"clients": 50, "clients_per_round": 20, "rounds": 100, "local_steps": 50}}    # fed_final's setting
CANARY_SEED = 20_000                       # secondary canaries: which rows (the labels and inclusion: make_canaries)
DEFAULT_TUNING = ROOT / "results/e0_preliminary/tuning"    # the fold-0 files PRIV-4 used (same sha256)
DEFAULT_OUT = ROOT / "results/mia_stage1"


@dataclass(frozen=True)
class Sizes:
    """Section 3 and 5 sizes; Sizes() is the pre-registered run, SMOKE a pipeline check."""
    members: int = 5_000
    canaries: int = 1_000
    max_epochs: int = MAX_EPOCHS
    patience: int = PATIENCE
    fed_rounds: int | None = None           # None: the arm's rounds
    local_steps: int | None = None          # None: the arm's steps
    es_per_type: int = e0.ES_PER_TYPE
    eval_per_type: int | None = None        # cap on validation rows per type (None: the full block)
    bootstrap: int = mia.BOOTSTRAP
    batch: int = BATCH                      # expected DP-SGD batch (D13); smoke runs have fewer rows than 256


SMOKE = Sizes(members=200, canaries=100, max_epochs=2, patience=2, fed_rounds=2, local_steps=3, es_per_type=100,
              eval_per_type=500, bootstrap=50, batch=32)


_GATE1_URL = re.compile(r"^https://github\.com/nouran24625/fqml-nids/(pull|issues)/(\d+)"
                        r"#(issuecomment-\d+|pullrequestreview-\d+|discussion_r\d+)$", re.IGNORECASE)
_GATE1_LINE = re.compile(r"^([0-9a-f]{40}):([A-Za-z0-9_./-]+)#L(\d+)$")


def gate1_record(ref) -> dict | None:
    """The Gate 1 reference as a record {kind, ...}, or None if it does not name ONE specific record: a comment or
    review on a pull request or issue of this repository, or one line of a file at a full commit hash."""
    ref = (ref or "").strip()
    m = _GATE1_URL.match(ref)
    if m:
        return {"kind": "github", "ref": f"https://github.com/Nouran24625/FQML-NIDS/{m.group(1).lower()}/"
                                         f"{m.group(2)}#{m.group(3).lower()}"}
    m = _GATE1_LINE.match(ref)
    if m and ".." not in m.group(2) and not m.group(2).startswith("/"):
        return {"kind": "file_line", "ref": ref, "commit": m.group(1), "path": m.group(2), "line": int(m.group(3))}
    return None


def run_id(model: str, arm: str, seed: int, canaries: str = "primary") -> str:
    return f"MIA1-{DATASET}-{model}-c8.{FEATURES}.{arm}.{canaries}-{PROTOCOL}-f{FOLD}-s{seed}"


def check_run(model: str, arm: str, canaries: str) -> None:
    if model not in MODELS:
        raise SystemExit(f"model {model!r} is not in PREREG_MIA section 3 {MODELS}")
    if arm not in ARMS:
        raise SystemExit(f"arm {arm!r} is not in PREREG_MIA section 3 {ARMS}")
    if arm == "shots1024" and model not in SHOT_MODELS:
        raise SystemExit("the 1,024-shot arm is for vqc and vqc_noent only (PREREG_MIA section 3)")
    if canaries not in CANARIES:
        raise SystemExit(f"canaries must be one of {CANARIES}")


def all_runs() -> list[tuple[str, str, int, str]]:
    """Every Stage 1 run: 20 arms of 3 models x 3 seeds x 2 canary kinds = 120."""
    return [(m, a, s, c) for c in CANARIES for s in SEEDS for m in MODELS for a in ARMS
            if not (a == "shots1024" and m not in SHOT_MODELS)]


def ids_sha256(rows: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(np.asarray(rows, np.int64)).tobytes()).hexdigest()


class Net:
    """A trained nn.Module with EXP-0's model interface (proba) for e0.score_rows; exact outputs always."""

    def __init__(self, net):
        self.net = net

    def proba(self, X) -> np.ndarray:
        from fqml.train.loop import predict_proba
        with mia.exact_outputs(self.net):
            return predict_proba(self.net, X)


# ---- the fold and the records -------------------------------------------------------------------------------------
class Records:
    """Fold 0's rows, inputs and the seed's three row sets with their inputs (read once per run)."""

    def __init__(self, data: e0.Data, seed: int, sizes: Sizes, *, folds_dir, cache_dir, inputs_mode, log):
        self.data, self.seed = data, seed
        self.manifest = load_manifest(Path(folds_dir) / f"{DATASET}_{PROTOCOL}.json")
        ranges = data.label_ranges
        self.pool = data.family_rows(fold_rows(self.manifest, FOLD, "train"))
        self.val_rows = fold_rows(self.manifest, FOLD, "val")
        if sizes.eval_per_type:
            self.val_rows = cap_per_label(self.val_rows, ranges, sizes.eval_per_type)
        self.inputs, self.inputs_source = e0.load_inputs(data, self.manifest, FOLD, PROTOCOL, inputs_mode,
                                                         cache_dir=cache_dir, log=log)
        self.names = self.inputs.names(FEATURES)
        self.keys = e0.row_keys(data, cache_dir, log)
        self.sets = mia.draw_row_sets(self.pool, self.keys, data.family_ranges, members=sizes.members, seed=seed)
        self.Xm, self.ym = self._read(self.sets.members)
        self.Xn, self.yn = self._read(self.sets.nonmembers)
        self.es_ids = cap_per_label(self.val_rows, ranges, sizes.es_per_type)
        self.X_es, self.y_es = self._read(self.es_ids)

    def _read(self, rows):
        df = self.data.read(np.asarray(rows, np.int64), ["y", *self.data.input_features])
        return self.inputs.transform(df, FEATURES), df["y"].to_numpy(np.int64)

    def type_of(self, rows) -> np.ndarray:
        return self.sets.type_of(self.data.family_ranges, rows)

    def canaries(self, kind: str, m: int):
        """(X, y, included) and a description. Primary: the audit module's uniform canaries (seed = run seed).
        Secondary: m rows of the training pool, one per twin group, from groups with no row in any of the three sets
        (so none has a twin among the members) and of one attack type only, each with a random wrong label."""
        from fqml.privacy.audit import make_canaries
        n_fam = len(self.data.families)
        if kind == "primary":
            X, y, inc = make_canaries(m, len(self.names), n_fam, self.seed)
            return (X, y, inc), {"kind": "primary", "source": "uniform in [0, pi]^8, random label (PRIV-3)"}
        used = np.concatenate([self.sets.members, self.sets.nonmembers, self.sets.reference])
        pool_keys = np.asarray(self.keys[self.pool])
        banned = np.asarray(self.keys[used])
        # groups spanning several attack types are left out, as in draw_row_sets
        t = self.type_of(self.pool)
        order = np.lexsort((t, pool_keys))
        k_sorted, t_sorted = pool_keys[order], t[order]
        start = np.r_[True, k_sorted[1:] != k_sorted[:-1]]
        grp = np.cumsum(start) - 1
        t_min = np.minimum.reduceat(t_sorted, np.flatnonzero(start))
        t_max = np.maximum.reduceat(t_sorted, np.flatnonzero(start))
        one_type = (t_min == t_max)[grp]
        ok = one_type & ~np.isin(k_sorted, banned)
        rng = np.random.default_rng(CANARY_SEED + self.seed)
        cand_keys = np.unique(k_sorted[ok])
        if len(cand_keys) < m:
            raise RuntimeError(f"only {len(cand_keys)} eligible twin groups for {m} secondary canaries")
        chosen = rng.choice(cand_keys, m, replace=False)
        rows_ok = self.pool[order][ok]
        keys_ok = k_sorted[ok]
        pick = np.isin(keys_ok, chosen)
        rows_c, keys_c = rows_ok[pick], keys_ok[pick]
        perm = rng.permutation(len(rows_c))                        # one random row of each chosen group
        _, at = np.unique(keys_c[perm], return_index=True)
        rows = np.sort(rows_c[perm][at])
        Xr, yr = self._read(rows)
        X, y, inc, idx = make_canaries(m, len(self.names), n_fam, self.seed, rows=Xr, labels=yr, return_index=True)
        return (X, y, inc), {"kind": "secondary", "rows_sha256": ids_sha256(rows[idx]),
                             "eligible_groups": int(len(cand_keys)),
                             "source": "training pool rows, one per twin group, no group shared with a row set, "
                                       "random wrong label (make_canaries rows=)"}


def validation(net, rec: Records, chunk_rows, log) -> dict:
    """8-class macro-F1 and attack recall at 1% FPR on the validation block (threshold from its benign rows)."""
    val = e0.score_rows([Net(net)], rec.data, rec.val_rows, rec.inputs, FEATURES, chunk_rows=chunk_rows, log=log,
                        label="validation")
    mc = multiclass(val.y, val.p[0], rec.data.families, val.w)
    th = e0.thresholds_from(val.score[0][val.y == 0])
    b = binary(val.y, val.score[0], {"fpr_1pct": th["fpr_1pct"]}, val.w)
    return {"rows": int(len(val.y)), "c8_macro_f1": mc["macro_f1"], "attack_recall_fpr_1pct":
            b["fpr_1pct"]["attack_recall"], "threshold_fpr_1pct": th["fpr_1pct"],
            "fpr_reached": b["fpr_1pct"]["fpr_reached"]}


def _clean(v):
    if isinstance(v, float) and (math.isinf(v) or math.isnan(v)):
        return None
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    return v


# ---- one run -------------------------------------------------------------------------------------------------------
def run(model_name: str, arm: str, seed: int, canaries: str = "primary", *, data: e0.Data, gate1: str | None = None,
        out_dir=DEFAULT_OUT, tuning_dir=DEFAULT_TUNING, folds_dir=e0.FOLDS_DIR, cache_dir=e0.CACHE_DIR,
        inputs_mode="data6", threads: int = 1, sizes: Sizes | None = None, force=False, chunk_rows=e0.CHUNK_ROWS,
        log=e0.log_to_stdout) -> dict:
    import torch

    from experiments.priv4_pilot import tuned_setting
    from experiments.priv5_fed_audit import run_fed_audit
    from fqml.fl.equivalence import sqrt_class_weights
    from fqml.fl.partition import iid_partition
    from fqml.models.classical import build, load_tuning
    from fqml.privacy.audit import run_audit

    check_run(model_name, arm, canaries)
    sizes = sizes or Sizes()
    smoke = sizes != Sizes()
    record = None
    if not smoke:
        record = gate1_record(gate1)
        if record is None:
            raise SystemExit("PREREG_MIA runs after Gate 1: pass --gate1 with the link to the comment or review that "
                             "records the sign-off, or <commit>:<path>#L<line> of the line that records it "
                             f"(got {gate1!r}); --smoke for a pipeline check")
        from fqml.exp.results import git_state
        git = git_state()
        if git.get("dirty") is not False:
            raise SystemExit(f"the checkout has changes ({', '.join(git.get('changed') or ['state unknown'])}): "
                             "a dirty run is never reported (D14); commit or stash them first")
    out_dir = Path(out_dir)
    rid = run_id(model_name, arm, seed, canaries) + (".smoke" if smoke else "")
    path = out_dir / "runs" / f"{rid}.json"
    other = [f.name for f in (out_dir / "runs").glob("MIA1-*.json") if f.stem.endswith(".smoke") != smoke] \
        if (out_dir / "runs").is_dir() else []
    if other:
        raise SystemExit(f"{out_dir / 'runs'} holds {'full-size' if smoke else 'smoke'} runs ({other[0]}, ...): "
                         "smoke and full-size runs never share a folder")
    if path.is_file() and read_json(path).get("status") in (STATUS, "done") and not force:
        log(f"{rid}: already finished ({path}), skipped")
        return read_json(path)
    t0 = time.perf_counter()
    secs = {}

    def stamp(msg):
        log(f"[{time.perf_counter() - t0:7.1f} s] {msg}")

    torch.set_num_threads(int(threads))
    stamp(f"{rid}: start")
    tuning = tuned_setting(model_name, FOLD, tuning_dir, out_dir)                   # fails fast
    t = time.perf_counter()
    rec = Records(data, seed, sizes, folds_dir=folds_dir, cache_dir=cache_dir, inputs_mode=inputs_mode, log=stamp)
    secs["records"] = round(time.perf_counter() - t, 1)
    stamp(f"inputs: {rec.inputs_source}; members {len(rec.ym):,}, non-members {len(rec.yn):,}, "
          f"reference {len(rec.sets.reference):,}")
    (Xc, yc, inc), canary_info = rec.canaries(canaries, sizes.canaries)

    _, fixed = load_tuning(model_name)
    settings = {**fixed, **tuning["settings"]}
    if arm == "shots1024":
        settings.update({"shots": SHOTS, "shot_grad": "shift"})
    lr, wd = float(settings["lr"]), float(settings.get("weight_decay") or 0.0)
    n_in, n_fam = len(rec.names), len(data.families)

    def build_model(s):
        net = build(model_name, n_in=n_in, n_classes=n_fam, seed=s, **settings)
        if arm == "shots1024":
            net.shot_generator = torch.Generator().manual_seed(e0.SHOT_SEED + s)
        return net

    t = time.perf_counter()
    result_train, attackers, parts = {}, {}, None
    if arm in FED_ARMS:
        cfg = FED[arm]
        parts = iid_partition(len(rec.ym), cfg["clients"], seed)
        rows_per_client = len(rec.ym) / cfg["clients"]
        steps = cfg["local_steps"] or math.ceil(LOCAL_EPOCHS * rows_per_client / FED_BATCH)
        steps = min(steps, sizes.local_steps) if sizes.local_steps else steps
        rounds = min(cfg["rounds"], sizes.fed_rounds) if sizes.fed_rounds else cfg["rounds"]
        w = sqrt_class_weights(np.concatenate([rec.ym, yc[inc]]), n_fam).float()
        stamp(f"FedAvg: {cfg['clients']} clients, {cfg['clients_per_round']} per round, {rounds} rounds, "
              f"{steps} local steps of {FED_BATCH}, lr {lr:g}")
        audit, glob, local = run_fed_audit(build_model(seed), rec.Xm, rec.ym, parts, n_fam, canary_client=0,
                                           seed=seed, rounds=rounds, clients_per_round=cfg["clients_per_round"],
                                           local_steps=steps, batch_size=FED_BATCH, lr=lr, class_weights=w,
                                           canaries=(Xc, yc, inc), return_models=True)
        attackers = {"outsider": glob, "curious_server": local}
        result_train = {"trainer": "fqml.fl.batched.run_fedavg via experiments.priv5_fed_audit.run_fed_audit",
                        "clients": cfg["clients"], "clients_per_round": cfg["clients_per_round"], "rounds": rounds,
                        "local_steps": steps, "batch_size": FED_BATCH, "lr": lr, "optimizer": "Adam, fresh each round",
                        "class_weights": "1 / sqrt(count) of the training labels (members + included canaries)",
                        "client_rows": [int(len(p)) for p in parts]}
        audit = {"outsider": audit["outsider"], "curious_server": audit["curious_server"],
                 **{k: v for k, v in audit.items() if k not in ("outsider", "curious_server")}}
    else:
        eps = EPS[arm]
        stamp(f"dp_fit: epsilon {eps}, lr {lr:g}, weight decay {wd:g}{', 1,024 shots' if arm == 'shots1024' else ''}")
        audit, net, r = run_audit(build_model, rec.Xm, rec.ym, n_fam, target_epsilon=eps, delta=DELTA, seed=seed,
                                  canaries=(Xc, yc, inc), return_model=True, clip=CLIP, batch_size=sizes.batch,
                                  max_epochs=sizes.max_epochs, lr=lr, weight_decay=wd, X_val=rec.X_es,
                                  y_val=rec.y_es, patience=sizes.patience)
        attackers = {"outsider": net}
        dp = {k: v for k, v in asdict(r).items() if k != "history"}
        result_train = {"trainer": "fqml.privacy.dpsgd.dp_fit via fqml.privacy.audit.run_audit", **dp,
                        "shots": SHOTS if arm == "shots1024" else None, "lr": lr, "weight_decay": wd,
                        "max_epochs": sizes.max_epochs, "patience": sizes.patience, "epochs_run": len(r.history),
                        "early_stopping": "macro-F1 on E0's early-stopping sample, exact outputs",
                        "history": r.history}
        audit = {"outsider": {k: audit[k] for k in ("correct", "guesses", "empirical_epsilon_lower_bound")},
                 **{k: v for k, v in audit.items() if k not in ("correct", "guesses", "empirical_epsilon_lower_bound")},
                 "canaries_in_training": int(inc.sum()), "training_rows": int(len(rec.ym) + inc.sum())}
    secs["training_and_audit"] = round(time.perf_counter() - t, 1)
    stamp("audit: " + ", ".join(f"{who} eps >= {a['empirical_epsilon_lower_bound']:.3f} ({a['correct']}/"
                                f"{a['guesses']})" for who, a in audit.items() if isinstance(a, dict)
                                and "correct" in a))

    attacks, val = None, None
    if canaries == "primary":
        t = time.perf_counter()
        attacks = {}
        net = attackers["outsider"]
        attacks["outsider"] = {"attack": "loss threshold (Yeom et al., 2018)", **mia.attack_metrics(
            mia.loss_scores(net, rec.Xm, rec.ym), mia.loss_scores(net, rec.Xn, rec.yn), n_boot=sizes.bootstrap,
            seed=seed)}
        if arm in FED_ARMS:
            local, c0 = attackers["curious_server"], parts[0]
            matched, ratio = mia.matched_nonmembers(rec.sets.members[c0], rec.sets.nonmembers, rec.type_of, seed=seed)
            at = np.searchsorted(rec.sets.nonmembers, matched)
            attacks["curious_server"] = {
                "attack": "loss threshold on client 0's next update", "client": 0, "matched_ratio": ratio,
                **mia.attack_metrics(mia.loss_scores(local, rec.Xm[c0], rec.ym[c0]),
                                     mia.loss_scores(local, rec.Xn[at], rec.yn[at]),
                                     fprs={"fpr_1pct": 0.01}, n_boot=sizes.bootstrap, seed=seed)}
        secs["loss_attack"] = round(time.perf_counter() - t, 1)
        stamp("loss attack: " + ", ".join(f"{who} AUC {a['auc']:.4f} [{a['auc_ci95'][0]:.4f}, {a['auc_ci95'][1]:.4f}]"
                                          for who, a in attacks.items()))
        t = time.perf_counter()
        val = validation(net, rec, chunk_rows, stamp)
        secs["validation"] = round(time.perf_counter() - t, 1)
        stamp(f"validation: 8-class macro-F1 {val['c8_macro_f1']:.4f}, attack recall at 1% FPR "
              f"{val['attack_recall_fpr_1pct']:.4f}")
    secs["total"] = round(time.perf_counter() - t0, 1)

    d = {
        "format": FORMAT, "status": STATUS, "task": "PRIV-5 Stage 1", "plan": "docs/PREREG_MIA.md", "run_id": rid,
        "gate1": record, "smoke": smoke,
        "setting": {"model": model_name, "arm": arm, "seed": seed, "canaries": canaries, "protocol": PROTOCOL,
                    "fold": FOLD, "features": FEATURES, "names": rec.names, "task": "c8",
                    "epsilon_target": None if arm in FED_ARMS else EPS[arm]},
        "model": {"n_params": int(sum(p.numel() for p in attackers["outsider"].parameters() if p.requires_grad)),
                  "settings": settings},
        "tuning": tuning, "d13": {"delta": DELTA, "clip": CLIP, "expected_batch": BATCH, "sampling": "Poisson",
                                  "accountant": "RDP (opacus 1.6.0), PRV beside it"},
        "row_sets": {**rec.sets.summary(), "members_sha256": ids_sha256(rec.sets.members),
                     "nonmembers_sha256": ids_sha256(rec.sets.nonmembers),
                     "reference_sha256": ids_sha256(rec.sets.reference), "pool_rows": int(len(rec.pool)),
                     "rule": "one row per 35-feature twin group; groups in proportion to their rows, shuffled, then "
                             "cut 1 : 2 : 2 per attack type (fqml.privacy.mia.draw_row_sets)"},
        "canaries": {**canary_info, "m": int(len(Xc)), "included": int(inc.sum()), "k": int(max(1, len(Xc) // 10)),
                     "beta": 0.05, "audit_ceiling": audit_ceiling(len(Xc))},
        "training": result_train, "audit": audit, "attacks": attacks, "validation": val,
        "inputs": {"source": rec.inputs_source, "data": data.identity()},
        "sizes": asdict(sizes), "seconds": secs, "environment": environment(device="cpu", threads=int(threads)),
        "finished": now(),
    }
    write_json(path, _clean(d))
    stamp(f"{rid}: done -> {path}")
    return read_json(path)


def audit_ceiling(m: int) -> float:
    """The largest bound the audit can give: every one of the 2k guesses right (4.19 at m = 1,000, section 5)."""
    from fqml.privacy.audit import epsilon_lower_bound
    k = max(1, m // 10)
    return epsilon_lower_bound(2 * k, 2 * k)


def main(argv=None):
    ap = argparse.ArgumentParser(description="One membership-inference Stage 1 run (docs/PREREG_MIA.md).")
    ap.add_argument("--model", choices=MODELS)
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--seed", type=int, choices=SEEDS)
    ap.add_argument("--canaries", default="primary", choices=CANARIES)
    ap.add_argument("--gate1", default=None, help="the record of the Gate 1 sign-off (needed for a full run): a "
                    "comment or review link in this repository, or <commit>:<path>#L<line>")
    ap.add_argument("--list", action="store_true", help="print the command of every run still to do")
    ap.add_argument("--tuning-dir", default=str(DEFAULT_TUNING))
    ap.add_argument("--out-dir", default=None, help="default results/mia_stage1 (runs/mia_smoke with --smoke)")
    ap.add_argument("--inputs", default="data6", choices=("data6", "stand-in"))
    ap.add_argument("--cache-dir", default=str(e0.CACHE_DIR))
    ap.add_argument("--folds-dir", default=str(e0.FOLDS_DIR))
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="tiny sizes, 2 epochs / 2 rounds: a pipeline check")
    a = ap.parse_args(argv)
    out_dir = Path(a.out_dir) if a.out_dir else (ROOT / "runs/mia_smoke" if a.smoke else DEFAULT_OUT)
    if a.list:
        if not a.smoke and gate1_record(a.gate1) is None:
            raise SystemExit("--list writes full-size runs: pass --gate1 with the sign-off's record "
                             "(PREREG_MIA runs after Gate 1)")
        flag = "--smoke" if a.smoke else f'--gate1 "{a.gate1.strip()}"'
        for m, arm, s, c in all_runs():
            rid = run_id(m, arm, s, c) + (".smoke" if a.smoke else "")
            f = out_dir / "runs" / f"{rid}.json"
            if f.is_file() and read_json(f).get("status") in (STATUS, "done"):
                continue
            print(f"python -m experiments.mia_stage1 --model {m} --arm {arm} --seed {s} --canaries {c} {flag}")
        return None
    if a.model is None or a.arm is None or a.seed is None:
        ap.error("--model, --arm and --seed are required (or --list)")
    data = e0.Data.load(DATASET)
    return run(a.model, a.arm, a.seed, a.canaries, data=data, gate1=a.gate1, out_dir=out_dir,
               tuning_dir=Path(a.tuning_dir), folds_dir=Path(a.folds_dir), cache_dir=Path(a.cache_dir),
               inputs_mode=a.inputs, threads=a.threads, sizes=SMOKE if a.smoke else None, force=a.force)


if __name__ == "__main__":
    main()
