# =====================================================================
#  THRESHOLD-RULE ABLATION  --  Reviewer #7, comment 7.7, fourth factor
#  SELF-CONTAINED: nothing to upload, nothing to import.
#
#  Cell 1 (this one) is elliptic_tables_regen.py's machinery -- the data
#  loader, the 1,158-column block, StackedTreeEnsemble and the
#  statistics helpers, byte-identical to the released script. Its
#  __main__ guard has been REMOVED, so nothing runs here except the
#  definitions: the full table regeneration is NOT triggered.
#
#  Cells 2+ are the threshold ablation itself.
#
#  Runtime: 40 stacked fits. Expect ~4-5 h on a free Kaggle T4.
#  Set SPLITS = ["chronological"] in cell 2 to halve it (you then lose
#  the protocol-x-threshold interaction, keeping the ablation itself).
# =====================================================================

"""
elliptic_followup_experiments.py
=========================================================================
FOLLOW-UP run for AIEI2027 paper #1699 ("The GNN Mirage").

This is the trimmed companion to the full pipeline. The earlier full run
already produced Experiments A, B and C, but two reviewer requests were
left unanswered and the output FILES were lost (Kaggle discards
/kaggle/working unless you hit "Save Version"; only the notebook cell
output survived). This script closes those gaps cheaply and makes the
file loss irrelevant.

WHAT THIS RUN ADDS
  1. Timestep-43 diagnostic (Reviewer #1 point 5 AND Reviewer #7 point 8
     -- two reviewers asked). Decomposes the post-timestep-43 F1
     collapse into its candidate causes by plotting per-timestep label
     counts, illicit base rate and feature summary statistics against
     the collapse, instead of attributing it to the dark-market
     shutdown. Needs no GNN training: it reuses Experiment A's GSTE
     seed-0 test predictions.
  2. Memory consumption + model complexity (Reviewer #7 point 11, which
     asks for "training time, inference time, memory consumption, and
     model complexity"). The previous run recorded only the two times.
     Now also: peak GPU memory, peak process RSS, serialized model size,
     and a tree-count/depth complexity figure so the tree side is
     quantified too, not just the GNNs' parameter counts.
  3. McNemar's and DeLong's paired point-prediction tests on the main
     comparison, alongside the existing seed-variance tests.

WHAT IT SKIPS BY DEFAULT
  Experiments B (Optuna tuning) and C (full 1,158-column ablation) are
  OFF -- their results are already in hand, and they accounted for most
  of the previous run's 6h20m. Flags at the top of main() turn them back
  on. Turn C on only if you want bootstrap CIs on the ablation effects,
  which need its per-seed values.

NOTHING DEPENDS ON THE FILES SURVIVING
  Every number is printed to stdout in full at the end, including the
  complete summary as JSON. If /kaggle/working or /content is wiped
  again, the notebook cell output by itself is a complete record --
  just copy it. Files are still written as a convenience.

-------------------------------------------------------------------------
HOW TO RUN (Kaggle or Colab -- same file, no edits needed)
-------------------------------------------------------------------------
1. Turn the GPU on.
     Kaggle: Accelerator -> GPU; also Internet -> On (off by default,
             and needed for the dataset download).
     Colab:  Runtime -> Change runtime type -> T4 GPU.
2. Paste this whole file into one cell and run it. Dependencies install
   themselves; the Elliptic dataset downloads itself via
   torch_geometric. No dataset upload or attachment is needed.
3. Expect roughly an hour rather than six, since Optuna and the 40-fit
   ablation are skipped.
4. When it finishes, copy the whole cell output and send it back. That
   is sufficient on its own. On Kaggle, also click "Save Version" if you
   want the files to persist.

-------------------------------------------------------------------------
OUTPUT (written to the auto-detected output dir printed at startup, AND
echoed to stdout)
-------------------------------------------------------------------------
  results_rq1_main_comparison.csv        per-seed metrics, every model
  rq1_significance.csv                   seed-variance tests (Welch,
                                         Mann-Whitney, Holm, bootstrap CI)
  rq1_pointwise_significance.csv         McNemar + DeLong paired tests
  timestep43_diagnostics.csv             per-timestep F1, base rate,
  fig_timestep43_diagnostics.png         label count, feature stats + plot
  compute_efficiency.csv                 per-seed timings and memory
  compute_efficiency_summary.csv         per-model aggregate -- the shape
                                         Reviewer #7 point 11 wants
  results_summary.json                   all of the above in one file
=========================================================================
"""

import os
import sys
import json
import time
import math
import warnings
import random
import subprocess
import importlib
import importlib.util
from dataclasses import dataclass, field

# ---------------------------------------------------------------------
# Self-installing dependency check. Kaggle's base image ships numpy/
# pandas/scipy/sklearn/torch already, but NOT lightgbm's sklearn wrapper
# extras, catboost, optuna, or torch_geometric -- so install whatever is
# missing right here instead of relying on a separate !pip install cell,
# which is easy to skip or run out of order when pasting a .py file into
# a notebook.
# ---------------------------------------------------------------------
def _ensure(pip_name, import_name=None):
    import_name = import_name or pip_name
    try:
        __import__(import_name)
    except Exception as e:
        # Deliberately broad: a package can be present but broken (bad
        # partial install, version mismatch), which surfaces as something
        # other than ImportError. Either way the fix is the same -- try
        # installing it.
        print(f"[setup] {import_name} unavailable ({type(e).__name__}); "
              f"installing {pip_name} ...", flush=True)
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", pip_name]
        )

for _pip_name, _import_name in [
    ("lightgbm", "lightgbm"),
    ("catboost", "catboost"),
    ("optuna", "optuna"),
]:
    _ensure(_pip_name, _import_name)


def _tg_modules_in_sys_modules():
    return [m for m in list(sys.modules)
            if m == "torch_geometric" or m.startswith("torch_geometric.")]


def _torch_geometric_healthy_on_disk():
    """Probe, in a SUBPROCESS, whether the INSTALLED torch_geometric
    imports cleanly. A subprocess starts from a clean sys.modules, so
    this distinguishes 'the package on disk is broken' from 'this
    process's sys.modules is poisoned' -- two failures with identical
    tracebacks but completely different fixes."""
    probe = ("import torch_geometric, torch_geometric.nn, "
             "torch_geometric.datasets")
    return subprocess.call([sys.executable, "-c", probe],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL) == 0


def _import_pyg_layers():
    """Import (MessagePassing, GCNConv, SAGEConv), working around a
    failure mode seen on Kaggle:

        AttributeError: partially initialized module 'torch_geometric'
        has no attribute 'typing' (most likely due to a circular import)

    There are two distinct causes, and the cheap one is by far the most
    common:

    1. POISONED KERNEL (most common). An earlier import of
       torch_geometric in this same Jupyter kernel failed part-way
       through. Python deletes the failed 'torch_geometric' entry from
       sys.modules but LEAVES the submodules it already finished
       (torch_geometric.typing among them). On the next attempt the
       package body re-executes against a fresh, empty parent module
       object, the cached submodules are returned straight from
       sys.modules without being re-attached as attributes of that new
       parent, and torch_geometric/data/__init__.py's reference to
       `torch_geometric.typing.WITH_PT24` blows up. No amount of pip
       reinstalling fixes this, because nothing is wrong on disk. The
       fix is to purge every torch_geometric* entry from sys.modules so
       the retry is genuinely fresh.

    2. BROKEN INSTALL. Rarer. Caught by probing in a subprocess, and
       repaired with a real --force-reinstall (a plain `pip install` is
       a silent no-op when pip already considers the package installed),
       with --no-deps so pip cannot swap out the preinstalled,
       CUDA-matched torch build underneath us.

    Tried cheapest-first, so a healthy environment pays nothing.
    """
    def _do_import():
        import importlib
        mod = importlib.import_module("torch_geometric.nn")
        return mod.MessagePassing, mod.GCNConv, mod.SAGEConv

    # Fast path: healthy environment, or already fully imported.
    try:
        return _do_import()
    except Exception as e:
        print(f"[setup] torch_geometric import failed "
              f"({type(e).__name__}: {e})", flush=True)

    # Cause 1: purge stale/partial state and retry in-process.
    stale = _tg_modules_in_sys_modules()
    if stale:
        print(f"[setup] clearing {len(stale)} stale torch_geometric entries "
              "left in sys.modules by an earlier failed import, and "
              "retrying ...", flush=True)
        for mod in stale:
            del sys.modules[mod]
        try:
            layers = _do_import()
            print("[setup] torch_geometric imported cleanly after clearing "
                  "the stale modules.", flush=True)
            return layers
        except Exception as e:
            print(f"[setup] still failing ({type(e).__name__}: {e})",
                  flush=True)

    # Cause 2: the install itself is broken -- verify out-of-process,
    # then force-reinstall.
    if not _torch_geometric_healthy_on_disk():
        print("[setup] the installed torch_geometric is broken; forcing a "
              "clean reinstall ...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
                                "--force-reinstall", "--no-deps",
                                "torch_geometric"])
        if not _torch_geometric_healthy_on_disk():
            print("[setup] still broken; falling back to "
                  "torch_geometric==2.5.3 ...", flush=True)
            subprocess.check_call([sys.executable, "-m", "pip", "install",
                                    "-q", "--force-reinstall", "--no-deps",
                                    "torch_geometric==2.5.3"])
        for mod in _tg_modules_in_sys_modules():
            del sys.modules[mod]
        try:
            return _do_import()
        except Exception:
            pass

    raise RuntimeError(
        "\n"
        "=====================================================\n"
        " torch_geometric cannot be imported in THIS kernel.\n"
        "=====================================================\n"
        "The package on disk imports fine in a fresh process, so this\n"
        "kernel's import state is the problem -- something it cannot\n"
        "recover from in place (torch_geometric registers DataPipe names\n"
        "globally at import time, and that registration cannot be redone\n"
        "in a process that already did it part-way).\n"
        "\n"
        "FIX: restart the session, then run this cell FIRST, before\n"
        "anything else touches torch_geometric.\n"
        "  Kaggle:  Run -> Restart session   (or the 'Restart' button)\n"
        "  Colab:   Runtime -> Restart session\n"
        "\n"
        "This costs you nothing but the restart -- no reinstall needed,\n"
        "and the script runs normally from a clean kernel."
    )


import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    f1_score, precision_score, recall_score, accuracy_score,
    average_precision_score, roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

import lightgbm as lgb
from catboost import CatBoostClassifier

import torch
import torch.nn as nn
import torch.nn.functional as F

# Imported AFTER torch (torch_geometric's package init reads the
# installed torch version). See _import_pyg_layers' docstring for the
# Kaggle circular-import failure this handles. Getting through this also
# warms the base package for the later `from torch_geometric.datasets
# import EllipticBitcoinDataset` inside resolve_data_dir(), which
# therefore needs no repair logic of its own.
MessagePassing, GCNConv, SAGEConv = _import_pyg_layers()

warnings.filterwarnings("ignore")

# =========================================================================
# CONFIG -- dataset location
# =========================================================================
def resolve_data_dir():
    """Fetches the Elliptic dataset via torch_geometric's own built-in
    dataset class -- torch_geometric.datasets.EllipticBitcoinDataset --
    instead of relying on a Kaggle "+ Add Input" attachment or guessing a
    mount path (which is what broke last time: the attached dataset's
    actual folder name on Kaggle didn't match the hardcoded path).

    PyG downloads the official raw distribution (the same three CSVs:
    elliptic_txs_features.csv, elliptic_txs_classes.csv,
    elliptic_txs_edgelist.csv) straight from its own hosted URL the
    first time this runs, and caches it under OUT_DIR afterward -- no
    Kaggle dataset attachment needed at all, on Kaggle or anywhere else.
    load_elliptic() below is unchanged: it just gets pointed at PyG's
    raw_dir instead of a Kaggle input path.
    """
    from torch_geometric.datasets import EllipticBitcoinDataset

    root = os.path.join(DATA_CACHE_DIR, "elliptic_pyg")
    try:
        dataset = EllipticBitcoinDataset(root=root)
    except Exception as e:
        raise RuntimeError(
            "Could not fetch the Elliptic dataset via torch_geometric's "
            "built-in EllipticBitcoinDataset loader (it downloads the raw "
            "CSVs from https://data.pyg.org/datasets/elliptic the first "
            "time it runs).\n"
            "  Kaggle: internet is OFF by default -- Notebook options "
            "(right sidebar) -> Internet -> On, then Save & re-run.\n"
            "  Colab:  internet is on by default, so a failure here is "
            "more likely a transient download error; just re-run.\n"
            f"Original error: {type(e).__name__}: {e}"
        ) from e
    raw_dir = dataset.raw_dir

    expected = os.path.join(raw_dir, "elliptic_txs_features.csv")
    if not os.path.isfile(expected):
        raise FileNotFoundError(
            f"torch_geometric downloaded the Elliptic dataset to {raw_dir} "
            f"but {expected} is missing -- PyG's internal raw file layout "
            f"may have changed in your installed version. Inspect {raw_dir} "
            f"directly and adjust load_elliptic()'s filenames if needed."
        )
    print(f"[data] Elliptic dataset ready at: {raw_dir}")
    return raw_dir


DATA_DIR = None  # resolved lazily in main()/load_elliptic() via resolve_data_dir()


def _default_out_dir():
    """Where results go. Detected rather than hardcoded, so the same file
    runs unchanged on Kaggle, Colab, or a local machine.

    On Colab, a mounted Google Drive is preferred when present: /content
    is wiped when the runtime disconnects, and this script runs for
    hours, so a disconnect would otherwise take the results with it. To
    use Drive, run this in a cell BEFORE this script:

        from google.colab import drive; drive.mount('/content/drive')

    Override explicitly at any time with the ELLIPTIC_OUT_DIR env var.
    """
    if os.path.isdir("/kaggle/working"):                  # Kaggle
        return "/kaggle/working"
    if os.path.isdir("/content"):                         # Colab
        drive = "/content/drive/MyDrive"
        if os.path.isdir(drive):
            return os.path.join(drive, "elliptic_reviewer_experiments")
        return "/content/elliptic_reviewer_experiments"
    return os.path.join(os.getcwd(), "elliptic_reviewer_experiments")


OUT_DIR = os.environ.get("ELLIPTIC_OUT_DIR") or _default_out_dir()
os.makedirs(OUT_DIR, exist_ok=True)

# The PyG dataset cache is kept on LOCAL disk even when OUT_DIR points at
# Google Drive -- it is a few hundred MB of raw CSVs that the run reads
# repeatedly, and reading those over a Drive mount is painfully slow.
DATA_CACHE_DIR = ("/kaggle/working" if os.path.isdir("/kaggle/working")
                  else "/content" if os.path.isdir("/content")
                  else os.getcwd())

print(f"[setup] results -> {OUT_DIR}")
print(f"[setup] dataset cache -> {os.path.join(DATA_CACHE_DIR, 'elliptic_pyg')}")
if OUT_DIR.startswith("/content/") and "drive" not in OUT_DIR:
    print("[setup] NOTE: Colab without Drive mounted -- results are lost if "
          "the runtime disconnects. To keep them, mount Drive first:\n"
          "        from google.colab import drive; drive.mount('/content/drive')")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

N_SEEDS_TREE = 10          # matches Sections V-A/V-B of the paper
N_SEEDS_GNN = 3            # matches Sections V-A/V-B of the paper
N_SEEDS_STAT = 5           # matches Sections V-E/V-F of the paper
N_OPTUNA_TRIALS = 30       # equal-budget tuning, matching the tree-side
                           # pilot search budget referenced in Section III-C

# Weber-comparable protocol (Sections V-A/V-B): fixed 0.5 threshold
WEBER_TRAIN_MAX_T = 34     # train: t <= 34
# test: t > 34

# Statistically tested protocol (Sections V-E/V-F): three-way split
STAT_TRAIN_MAX_T = 24      # train: t <= 24
STAT_CALIB_MAX_T = 29      # calibration: 24 < t <= 29
STAT_THRESH_MAX_T = 34     # threshold-selection: 29 < t <= 34
# test: t > 34

# Table I -- fixed tree hyperparameters
LGBM_PARAMS = dict(n_estimators=300, learning_rate=0.05, num_leaves=31)
RF_PARAMS = dict(n_estimators=300, max_depth=15, max_features="sqrt",
                  min_samples_leaf=5, class_weight="balanced")
CATBOOST_PARAMS = dict(iterations=300, depth=6, learning_rate=0.05,
                        l2_leaf_reg=3.0, verbose=False)
if torch.cuda.is_available():
    # CatBoost is the dominant cost in this script (roughly 250+ fits
    # across Experiments A and C on full-size data); GPU training cuts
    # this dramatically and Kaggle always has a GPU available when the
    # accelerator is turned on.
    CATBOOST_PARAMS.update(task_type="GPU", devices="0")

# Table II -- fixed GNN scaffold hyperparameters (default / untuned)
GNN_DEFAULT_PARAMS = dict(
    hidden_dim=128, gru_dim=64, n_blocks=2, dropout=0.1,
    temporal_window=6, lr=3e-4, weight_decay=1e-5,
    grad_clip=1.0, epochs=50, class_balanced_beta=0.999,
)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# =========================================================================
# SECTION 1 -- Data loading
# =========================================================================
def load_elliptic(data_dir: str = None):
    """Loads the standard Elliptic dataset CSVs. If data_dir is None
    (the default), resolves it automatically via resolve_data_dir()
    (torch_geometric's built-in downloader).

    Returns
    -------
    feats : DataFrame, indexed by txId, columns = ['timestep'] + 165 raw
            feature columns (named f0..f164)
    labels : Series, indexed by txId, values in {1 (illicit), 0 (licit),
             -1 (unknown/unlabeled)}
    edges : (M, 2) int64 ndarray of txId pairs (directed, as released)
    """
    if data_dir is None:
        data_dir = resolve_data_dir()
    feat_path = os.path.join(data_dir, "elliptic_txs_features.csv")
    class_path = os.path.join(data_dir, "elliptic_txs_classes.csv")
    edge_path = os.path.join(data_dir, "elliptic_txs_edgelist.csv")

    feat_cols = ["txId", "timestep"] + [f"f{i}" for i in range(165)]
    feats = pd.read_csv(feat_path, header=None, names=feat_cols)
    feats = feats.set_index("txId")

    classes = pd.read_csv(class_path)
    classes["txId"] = classes["txId"].astype(feats.index.dtype)
    label_map = {"1": 1, "2": 0, "unknown": -1}
    classes["label"] = classes["class"].astype(str).map(label_map)
    labels = classes.set_index("txId")["label"]
    labels = labels.reindex(feats.index).fillna(-1).astype(int)

    edges = pd.read_csv(edge_path)
    edges = edges.to_numpy().astype(np.int64)

    assert feats.shape[1] == 166, f"expected 166 cols (timestep+165), got {feats.shape[1]}"
    return feats, labels, edges


# =========================================================================
# SECTION 2 -- Feature engineering (Section III-B of the paper)
# =========================================================================
def build_global_adjacency(node_ids: np.ndarray, edges: np.ndarray):
    """Builds the full-graph adjacency once, over all 49 snapshots pooled
    together, exactly as Section III-A/III-B specifies: 'a single global
    propagation computed once over G = union_t G_t before any split.'
    """
    id_to_idx = {tx: i for i, tx in enumerate(node_ids)}
    n = len(node_ids)
    rows, cols = [], []
    for a, b in edges:
        ia, ib = id_to_idx.get(a), id_to_idx.get(b)
        if ia is not None and ib is not None:
            rows.append(ia); cols.append(ib)
    data = np.ones(len(rows), dtype=np.float32)
    A = sp.coo_matrix((data, (rows, cols)), shape=(n, n)).tocsr()
    # symmetrize for the structural propagation (Elliptic edges are
    # directed payment flow; low-pass propagation over the undirected
    # skeleton is the standard GCN-style convention used in Section III-B)
    A = A.maximum(A.T)
    return A, id_to_idx


def pagerank_power_iteration(A: sp.csr_matrix, n_iter: int = 10, damping: float = 0.85):
    n = A.shape[0]
    deg = np.asarray(A.sum(axis=1)).flatten()
    deg[deg == 0] = 1.0
    A_rw = sp.diags(1.0 / deg) @ A  # row-stochastic
    pr = np.full(n, 1.0 / n, dtype=np.float64)
    teleport = (1 - damping) / n
    for _ in range(n_iter):
        pr = damping * (A_rw.T @ pr) + teleport
    return pr.astype(np.float32)


def build_spectral_block_1158(X: np.ndarray, A: sp.csr_matrix) -> np.ndarray:
    """Full 1,158-column graph-spectral block, exactly per Section III-B:
      - symmetric-normalized adjacency A_hat = D^-1/2 A D^-1/2
      - X1 = A_hat X, X2 = A_hat X1, X3 = A_hat X2   (165 cols each)
      - high-pass residual Xh = X - X1                (165 cols)
      - row-stochastic A_rw = D^-1 A; A_rw X exact neighbor mean (165 cols)
      - neighbor std via E[X^2]-E[X]^2 under A_rw      (165 cols)
      - degree + log-degree                            (2 cols)
      - PageRank centrality (10 power-iteration steps)  (1 col)
    Total: 7*165 + 2 + 1 = 1158.
    """
    n = A.shape[0]
    deg = np.asarray(A.sum(axis=1)).flatten()
    deg_safe = np.where(deg == 0, 1.0, deg)

    D_inv_sqrt = sp.diags(1.0 / np.sqrt(deg_safe))
    A_hat = D_inv_sqrt @ A @ D_inv_sqrt  # symmetric normalization

    D_inv = sp.diags(1.0 / deg_safe)
    A_rw = D_inv @ A  # row-stochastic

    X1 = A_hat @ X
    X2 = A_hat @ X1
    X3 = A_hat @ X2
    Xh = X - X1

    nbr_mean = A_rw @ X
    nbr_sq_mean = A_rw @ (X ** 2)
    nbr_var = np.maximum(nbr_sq_mean - nbr_mean ** 2, 0.0)
    nbr_std = np.sqrt(nbr_var)

    log_deg = np.log1p(deg).reshape(-1, 1)
    deg_col = deg.reshape(-1, 1)
    pr = pagerank_power_iteration(A, n_iter=10).reshape(-1, 1)

    block = np.concatenate(
        [X, X1, X2, X3, Xh, nbr_mean, nbr_std, deg_col, log_deg, pr], axis=1
    ).astype(np.float32)
    assert block.shape[1] == 1158, f"expected 1158 cols, got {block.shape[1]}"
    return block


def standardize_fit_on_train(block: np.ndarray, train_mask: np.ndarray):
    """Fits StandardScaler on the training rows only, applies to all rows,
    then clips to [-10, 10] -- exactly per Section III-B."""
    scaler = StandardScaler()
    scaler.fit(block[train_mask])
    scaled = scaler.transform(block)
    return np.clip(scaled, -10, 10)


# =========================================================================
# SECTION 3 -- Tree stacking ensemble + isotonic calibration (III-C/D/E)
# =========================================================================
class StackedTreeEnsemble:
    """LightGBM + Random Forest + CatBoost combined by 5-fold stratified
    out-of-fold stacking (logistic-regression meta-learner), with an
    optional isotonic-calibration stage fit on a separate window.
    Exactly Sections III-C/III-D of the paper.
    """

    def __init__(self, seed: int, use_stacking: bool = True):
        self.seed = seed
        self.use_stacking = use_stacking
        self.base_learners = None
        self.meta = None
        self.calibrator = None

    def _fresh_base_learners(self, pos_weight: float):
        lgbm = lgb.LGBMClassifier(random_state=self.seed, scale_pos_weight=pos_weight,
                                   verbosity=-1, **LGBM_PARAMS)
        rf = RandomForestClassifier(random_state=self.seed, n_jobs=-1, **RF_PARAMS)
        cat = CatBoostClassifier(random_seed=self.seed, scale_pos_weight=pos_weight,
                                  **CATBOOST_PARAMS)
        return {"lgbm": lgbm, "rf": rf, "cat": cat}

    def fit(self, X_train, y_train):
        pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
        if not self.use_stacking:
            # flat average ensemble (ablation: stacking OFF)
            self.base_learners = self._fresh_base_learners(pos_weight)
            for m in self.base_learners.values():
                m.fit(X_train, y_train)
            return self

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.seed)
        oof = np.zeros((len(y_train), 3))
        names = ["lgbm", "rf", "cat"]
        for fold_tr, fold_va in skf.split(X_train, y_train):
            fold_learners = self._fresh_base_learners(pos_weight)
            for j, name in enumerate(names):
                fold_learners[name].fit(X_train[fold_tr], y_train[fold_tr])
                oof[fold_va, j] = fold_learners[name].predict_proba(X_train[fold_va])[:, 1]

        self.meta = LogisticRegression(class_weight="balanced", max_iter=1000)
        self.meta.fit(oof, y_train)

        # refit base learners on the FULL training period for test-time use
        self.base_learners = self._fresh_base_learners(pos_weight)
        for m in self.base_learners.values():
            m.fit(X_train, y_train)
        return self

    def _base_probs(self, X):
        names = ["lgbm", "rf", "cat"]
        P = np.column_stack([self.base_learners[n].predict_proba(X)[:, 1] for n in names])
        return P

    def predict_proba_raw(self, X):
        P = self._base_probs(X)
        if not self.use_stacking:
            return P.mean(axis=1)
        return self.meta.predict_proba(P)[:, 1]

    def fit_calibration(self, X_calib, y_calib):
        raw = self.predict_proba_raw(X_calib)
        self.calibrator = IsotonicRegression(out_of_bounds="clip")
        self.calibrator.fit(raw, y_calib)
        return self

    def predict_proba(self, X, calibrated: bool = True):
        raw = self.predict_proba_raw(X)
        if calibrated and self.calibrator is not None:
            return self.calibrator.predict(raw)
        return raw


# =========================================================================
# SECTION 4 -- GNN architecture (Table II scaffold, Section III-F)
# =========================================================================
class GRNConv(MessagePassing):
    """Tanh-bounded, mean-aggregated retention-style message-passing layer."""

    def __init__(self, in_dim, out_dim):
        super().__init__(aggr="mean")
        self.lin = nn.Linear(in_dim, out_dim)

    def forward(self, x, edge_index):
        x = self.lin(x)
        out = self.propagate(edge_index, x=x)
        return torch.tanh(out)

    def message(self, x_j):
        return x_j


def make_conv(conv_type: str, in_dim: int, out_dim: int):
    if conv_type == "gcn":
        return GCNConv(in_dim, out_dim)
    elif conv_type == "sage":
        return SAGEConv(in_dim, out_dim)
    elif conv_type == "grn":
        return GRNConv(in_dim, out_dim)
    raise ValueError(conv_type)


class ConvBlock(nn.Module):
    """conv + residual + LayerNorm, then FFN sub-layer + residual + LayerNorm."""

    def __init__(self, conv_type, dim, dropout):
        super().__init__()
        self.conv = make_conv(conv_type, dim, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.norm2 = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, edge_index):
        h = self.conv(x, edge_index)
        x = self.norm1(x + self.drop(h))
        h2 = self.ffn(x)
        x = self.norm2(x + self.drop(h2))
        return x


class TemporalGNN(nn.Module):
    """Shared outer scaffold across GCN / GraphSAGE / GRN (Table II):
    linear input projection -> n_blocks ConvBlocks -> learned gated
    readout per snapshot -> GRU across the temporal window -> linear
    classification head on concat(node_embedding, gru_state).
    """

    def __init__(self, conv_type, in_dim=1158, hidden_dim=128, gru_dim=64,
                 n_blocks=2, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(in_dim, hidden_dim)
        self.blocks = nn.ModuleList(
            [ConvBlock(conv_type, hidden_dim, dropout) for _ in range(n_blocks)]
        )
        self.readout_gate = nn.Sequential(nn.Linear(hidden_dim, 1), nn.Sigmoid())
        self.gru = nn.GRU(hidden_dim, gru_dim, batch_first=True)
        self.head = nn.Linear(hidden_dim + gru_dim, 1)
        self.hidden_dim = hidden_dim
        self.gru_dim = gru_dim

    def embed_snapshot(self, x, edge_index):
        x = self.input_proj(x)
        for blk in self.blocks:
            x = blk(x, edge_index)
        return x  # (n_nodes_t, hidden_dim)

    def forward(self, snapshot_list):
        """snapshot_list: list of (x_t, edge_index_t) for a contiguous
        window of timesteps, oldest first. Returns, for the LAST
        snapshot in the window, per-node logits.
        """
        node_embs = [self.embed_snapshot(x, ei) for x, ei in snapshot_list]
        graph_vecs = []
        for emb in node_embs:
            gate = self.readout_gate(emb)
            graph_vecs.append((gate * emb).sum(dim=0) / (gate.sum() + 1e-8))
        seq = torch.stack(graph_vecs, dim=0).unsqueeze(0)  # (1, T, hidden)
        gru_out, _ = self.gru(seq)
        last_state = gru_out[0, -1]  # (gru_dim,)

        last_emb = node_embs[-1]
        last_state_bcast = last_state.unsqueeze(0).expand(last_emb.size(0), -1)
        concat = torch.cat([last_emb, last_state_bcast], dim=1)
        logits = self.head(concat).squeeze(-1)
        return logits


def class_balanced_weight(y, beta=0.999):
    counts = np.array([(y == 0).sum(), (y == 1).sum()])
    counts = np.maximum(counts, 1)
    effective_num = 1.0 - np.power(beta, counts)
    weights = (1.0 - beta) / effective_num
    weights = weights / weights.sum() * 2
    return torch.tensor(weights, dtype=torch.float32)


# =========================================================================
# SECTION 5 -- Metrics & timing
# =========================================================================
def compute_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    return dict(
        acc=accuracy_score(y_true, y_pred),
        f1=f1_score(y_true, y_pred, zero_division=0),
        prec=precision_score(y_true, y_pred, zero_division=0),
        rec=recall_score(y_true, y_pred, zero_division=0),
        pr_auc=average_precision_score(y_true, y_prob),
        roc_auc=roc_auc_score(y_true, y_prob) if len(set(y_true)) > 1 else float("nan"),
    )


def best_threshold_by_f1(y_true, y_prob, grid=None):
    if grid is None:
        grid = np.linspace(0.01, 0.99, 197)
    best_t, best_f1 = 0.5, -1
    for t in grid:
        f1 = f1_score(y_true, (y_prob >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return best_t, best_f1


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# -------------------------------------------------------------------
# Memory + model-complexity instrumentation (Reviewer #7, point 11,
# which asks for "training time, inference time, memory consumption,
# and model complexity" -- the first two were already recorded, these
# two were not).
# -------------------------------------------------------------------
class PeakMemory:
    """Context manager recording peak memory used inside a block.

    GPU is exact: peak stats are reset on entry and read on exit.

    CPU is sampled, not exact, and deliberately so. The tree learners do
    nearly all their allocating inside native CatBoost/LightGBM code,
    which tracemalloc cannot see, so a background thread polls process
    RSS every 50 ms and keeps the maximum. That catches native
    allocations, at the cost of missing any spike shorter than the poll
    interval -- fine for fits lasting seconds to minutes, and the number
    is reported as a measured peak RSS rather than as an exact
    high-water mark.
    """

    def __init__(self, poll_s: float = 0.05):
        self.poll_s = poll_s
        self.peak_rss_mb = float("nan")
        self.peak_gpu_mb = float("nan")
        self._thread = None
        self._stop = None
        self._peak = None

    def __enter__(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        try:
            import threading
            import psutil
            proc = psutil.Process()
            self._peak = [proc.memory_info().rss]
            self._stop = threading.Event()

            def _poll():
                while not self._stop.is_set():
                    try:
                        self._peak[0] = max(self._peak[0], proc.memory_info().rss)
                    except Exception:
                        pass
                    self._stop.wait(self.poll_s)

            self._thread = threading.Thread(target=_poll, daemon=True)
            self._thread.start()
        except Exception:
            self._peak = None  # psutil unavailable: GPU figures only
        return self

    def __exit__(self, *exc):
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=2.0)
            self.peak_rss_mb = self._peak[0] / 1024 ** 2
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            self.peak_gpu_mb = torch.cuda.max_memory_allocated() / 1024 ** 2
        return False


def model_size_mb(model) -> float:
    """Serialized model size -- a concrete 'model complexity' figure that
    is comparable across trees and networks, unlike a parameter count
    (undefined for a tree ensemble) or a tree count (undefined for a
    network)."""
    import pickle
    try:
        return len(pickle.dumps(model)) / 1024 ** 2
    except Exception:
        return float("nan")


def tree_complexity(model: "StackedTreeEnsemble") -> dict:
    """Tree-side analogue of a parameter count: how many trees the
    deployed model actually carries, and how deep they are allowed to
    go. Reported alongside n_params so Reviewer #7's 'model complexity'
    is answered for both model families rather than only the GNNs."""
    n_trees = (LGBM_PARAMS.get("n_estimators", 0)
               + RF_PARAMS.get("n_estimators", 0)
               + CATBOOST_PARAMS.get("iterations", 0))
    return dict(
        n_trees=n_trees,
        lgbm_leaves=LGBM_PARAMS.get("num_leaves"),
        rf_max_depth=RF_PARAMS.get("max_depth"),
        catboost_depth=CATBOOST_PARAMS.get("depth"),
        stacking=model.use_stacking,
    )


# =========================================================================
# SECTION 6 -- Statistical testing utilities (Section III-G machinery)
# =========================================================================
def welch_mannwhitney(a: np.ndarray, b: np.ndarray):
    t_stat, p_welch = stats.ttest_ind(a, b, equal_var=False)
    u_stat, p_mw = stats.mannwhitneyu(a, b, alternative="two-sided")
    return p_welch, p_mw


def holm_correction(p_values):
    p_values = np.asarray(p_values)
    order = np.argsort(p_values)
    m = len(p_values)
    adjusted = np.empty(m)
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = (m - rank) * p_values[idx]
        running_max = max(running_max, adj)
        adjusted[idx] = min(running_max, 1.0)
    return adjusted


def bootstrap_ci_diff(a: np.ndarray, b: np.ndarray, n_boot=10000, seed=0):
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        sa = rng.choice(a, size=len(a), replace=True)
        sb = rng.choice(b, size=len(b), replace=True)
        diffs[i] = sa.mean() - sb.mean()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return diffs.mean(), lo, hi


def paired_wilcoxon(a: np.ndarray, b: np.ndarray):
    try:
        stat, p = stats.wilcoxon(a, b)
    except ValueError:
        p = 1.0
    return p


def kendall_tau_ranks(scores_a: dict, scores_b: dict):
    """scores_a, scores_b: {model_name: mean_metric}. Returns Kendall tau
    between the two rankings over the shared model names."""
    names = list(scores_a.keys())
    ranks_a = stats.rankdata([scores_a[n] for n in names])
    ranks_b = stats.rankdata([scores_b[n] for n in names])
    tau, _ = stats.kendalltau(ranks_a, ranks_b)
    return tau


# -------------------------------------------------------------------
# Paired point-prediction significance tests (McNemar's, DeLong's).
# These complement -- they do NOT replace -- the seed-variance tests
# above. The seed-variance test (Welch/Mann-Whitney over N independent
# training seeds) asks "is the gap robust to re-training noise?"; a
# paired point-prediction test asks a different, equally standard
# question that many published papers report instead or alongside:
# "on the SAME held-out test rows, do these two already-trained models'
# predictions differ more than chance?" Both are run here (seed 0 of
# each model, the one already produced inside the existing seed loop --
# no extra training needed) and both are reported; the paper can cite
# whichever framing a given claim calls for, and they are expected to
# agree in direction.
# -------------------------------------------------------------------
def mcnemar_test(y_true: np.ndarray, prob_a: np.ndarray, prob_b: np.ndarray,
                  threshold: float = 0.5):
    """Paired test on binary classification agreement at a fixed
    threshold (matches the F1 columns, which are all @0.5 in the Weber
    protocol). Uses the exact binomial form when discordant pairs are
    few, the standard chi-square continuity-corrected form otherwise."""
    y_true = np.asarray(y_true)
    pred_a = (np.asarray(prob_a) >= threshold).astype(int)
    pred_b = (np.asarray(prob_b) >= threshold).astype(int)
    correct_a = pred_a == y_true
    correct_b = pred_b == y_true
    n10 = int(np.sum(correct_a & ~correct_b))   # A right, B wrong
    n01 = int(np.sum(~correct_a & correct_b))   # A wrong, B right
    n_disc = n10 + n01
    if n_disc == 0:
        return dict(n10=n10, n01=n01, statistic=0.0, p_value=1.0,
                    method="no_discordant_pairs")
    if n_disc < 25:
        p = min(2 * stats.binom.cdf(min(n10, n01), n_disc, 0.5), 1.0)
        return dict(n10=n10, n01=n01, statistic=float("nan"), p_value=p,
                    method="exact_binomial")
    stat = (abs(n10 - n01) - 1) ** 2 / n_disc
    p = float(1 - stats.chi2.cdf(stat, df=1))
    return dict(n10=n10, n01=n01, statistic=float(stat), p_value=p,
                method="chi2_continuity_corrected")


def _delong_compute_midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    z = x[order]
    n = len(z)
    t = np.zeros(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j < n and z[j] == z[i]:
            j += 1
        t[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n, dtype=float)
    out[order] = t
    return out


def _delong_fast(preds_sorted: np.ndarray, m: int):
    """preds_sorted: (2, N) array of two classifiers' scores on the same
    N test rows, columns ordered so the m positive rows come first. This
    is the standard O(N log N) DeLong covariance algorithm (Sun & Xu,
    2014) used to test whether two correlated ROC-AUCs differ."""
    n = preds_sorted.shape[1] - m
    k = preds_sorted.shape[0]
    pos = preds_sorted[:, :m]
    neg = preds_sorted[:, m:]
    tx = np.empty((k, m)); ty = np.empty((k, n)); tz = np.empty((k, m + n))
    for r in range(k):
        tx[r] = _delong_compute_midrank(pos[r])
        ty[r] = _delong_compute_midrank(neg[r])
        tz[r] = _delong_compute_midrank(preds_sorted[r])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    cov = sx / m + sy / n
    return aucs, cov


def delong_test(y_true: np.ndarray, prob_a: np.ndarray, prob_b: np.ndarray):
    """Paired test on the two models' ROC-AUC, computed from correlated
    predictions on the same test rows (matches the ROC-AUC columns
    already reported in Tables III-V)."""
    y_true = np.asarray(y_true)
    order = np.argsort(-y_true, kind="stable")  # positives first
    y_sorted = y_true[order]
    m = int(np.sum(y_sorted == 1))
    preds_sorted = np.vstack([np.asarray(prob_a)[order], np.asarray(prob_b)[order]])
    aucs, cov = _delong_fast(preds_sorted, m)
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    if var <= 0:
        return dict(auc_a=float(aucs[0]), auc_b=float(aucs[1]), z=0.0, p_value=1.0)
    z = (aucs[0] - aucs[1]) / math.sqrt(var)
    p = float(2 * (1 - stats.norm.cdf(abs(z))))
    return dict(auc_a=float(aucs[0]), auc_b=float(aucs[1]), z=float(z), p_value=p)


# =========================================================================
# SECTION 7 -- Experiment A: main RQ1 comparison + significance testing
# =========================================================================
def run_experiment_a(feats, labels, A, timesteps):
    print("=== Experiment A: main GSTE-vs-GNN comparison (Weber protocol) ===")
    X_raw = feats.drop(columns=["timestep"]).to_numpy(dtype=np.float32)
    labeled_mask = labels.values != -1
    train_mask = (timesteps <= WEBER_TRAIN_MAX_T) & labeled_mask
    test_mask = (timesteps > WEBER_TRAIN_MAX_T) & labeled_mask

    spectral = build_spectral_block_1158(X_raw, A)
    spectral_scaled = standardize_fit_on_train(spectral, train_mask)

    y = labels.values
    rows = []
    compute_rows = []
    # seed-0 point predictions on the test set, one array per model --
    # captured for free from the seed loops below (no extra training),
    # used only by the paired McNemar's/DeLong's tests further down.
    pointwise = {}

    # --- Tree-side: GSTE + isotonic, 10 seeds ---
    for seed in range(N_SEEDS_TREE):
        set_seed(seed)
        t0 = time.perf_counter()
        with PeakMemory() as mem:
            model = StackedTreeEnsemble(seed=seed, use_stacking=True)
            model.fit(spectral_scaled[train_mask], y[train_mask])
            # calibration fit on an inner window strictly inside training
            # (Section III-D): last 20% of training timesteps, train-only
            calib_cut = np.quantile(timesteps[train_mask], 0.8)
            calib_mask = train_mask & (timesteps > calib_cut)
            model.fit_calibration(spectral_scaled[calib_mask], y[calib_mask])
        train_time = time.perf_counter() - t0

        t1 = time.perf_counter()
        prob = model.predict_proba(spectral_scaled[test_mask], calibrated=True)
        infer_time = (time.perf_counter() - t1) / max(test_mask.sum(), 1) * 1000

        m = compute_metrics(y[test_mask], prob, threshold=0.5)
        rows.append(dict(model="GSTE+isotonic", seed=seed, **m))
        compute_rows.append(dict(model="GSTE+isotonic", n_params=np.nan,
                                  train_time_s=train_time,
                                  inference_time_s_per_1000_rows=infer_time,
                                  peak_rss_mb=mem.peak_rss_mb,
                                  peak_gpu_mb=mem.peak_gpu_mb,
                                  model_size_mb=model_size_mb(model),
                                  **tree_complexity(model)))
        if seed == 0:
            pointwise["GSTE+isotonic"] = prob.copy()

    # --- GNN side: GCN / GraphSAGE / GRN, 3 seeds each, default hyperparams ---
    snapshot_cache = _build_snapshot_cache(spectral_scaled, timesteps, A)
    for conv_type, label_name in [("gcn", "GCN"), ("sage", "GraphSAGE"), ("grn", "GRN")]:
        for seed in range(N_SEEDS_GNN):
            set_seed(seed)
            with PeakMemory() as mem:
                model, train_time = train_gnn(conv_type, snapshot_cache, timesteps, y,
                                               train_max_t=WEBER_TRAIN_MAX_T,
                                               params=GNN_DEFAULT_PARAMS, seed=seed)
            prob_all, infer_time = predict_gnn(model, snapshot_cache, timesteps)
            m = compute_metrics(y[test_mask], prob_all[test_mask], threshold=0.5)
            rows.append(dict(model=label_name, seed=seed, **m))
            compute_rows.append(dict(model=label_name, n_params=count_parameters(model),
                                      train_time_s=train_time,
                                      inference_time_s_per_1000_rows=infer_time,
                                      peak_rss_mb=mem.peak_rss_mb,
                                      peak_gpu_mb=mem.peak_gpu_mb,
                                      model_size_mb=model_size_mb(model),
                                      n_trees=np.nan, lgbm_leaves=np.nan,
                                      rf_max_depth=np.nan, catboost_depth=np.nan,
                                      stacking=False))
            if seed == 0:
                pointwise[label_name] = prob_all[test_mask].copy()

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "results_rq1_main_comparison.csv"), index=False)

    # --- (A) significance testing, seed-variance framing: GSTE+iso vs. each GNN ---
    gste_f1 = df[df.model == "GSTE+isotonic"].f1.to_numpy()
    sig_rows = []
    p_vals = []
    comparisons = []
    for gnn_name in ["GCN", "GraphSAGE", "GRN"]:
        gnn_f1 = df[df.model == gnn_name].f1.to_numpy()
        p_welch, p_mw = welch_mannwhitney(gste_f1, gnn_f1)
        diff_mean, lo, hi = bootstrap_ci_diff(gste_f1, gnn_f1)
        comparisons.append(dict(comparison=f"GSTE+isotonic vs {gnn_name}",
                                 mean_a=gste_f1.mean(), mean_b=gnn_f1.mean(),
                                 diff=diff_mean, ci_lo=lo, ci_95=hi,
                                 p_welch=p_welch, p_mannwhitney=p_mw))
        p_vals.append(min(p_welch, p_mw))
    p_holm = holm_correction(p_vals)
    for row, p in zip(comparisons, p_holm):
        row["p_holm"] = p
        sig_rows.append(row)
    sig_df = pd.DataFrame(sig_rows)
    sig_df.to_csv(os.path.join(OUT_DIR, "rq1_significance.csv"), index=False)

    # --- (A, pointwise) paired tests, point-prediction framing: same
    # seed-0 models, McNemar's (F1/threshold agreement) + DeLong's
    # (ROC-AUC) on the SAME test rows. Complements, does not replace,
    # the seed-variance test above (both use seed 0; no retraining). ---
    y_test = y[test_mask]
    gste_prob0 = pointwise["GSTE+isotonic"]
    pw_meta = []
    pw_pvals = []
    for gnn_name in ["GCN", "GraphSAGE", "GRN"]:
        gnn_prob0 = pointwise[gnn_name]
        mc = mcnemar_test(y_test, gste_prob0, gnn_prob0, threshold=0.5)
        dl = delong_test(y_test, gste_prob0, gnn_prob0)
        pw_meta.append((gnn_name, mc, dl))
        pw_pvals.append(mc["p_value"])
        pw_pvals.append(dl["p_value"])
    pw_holm = holm_correction(pw_pvals)  # one family: 3 McNemar + 3 DeLong p-values
    pw_rows = []
    for i, (gnn_name, mc, dl) in enumerate(pw_meta):
        pw_rows.append(dict(comparison=f"GSTE+isotonic vs {gnn_name}", test="mcnemar",
                             seed_used=0, n10=mc["n10"], n01=mc["n01"],
                             statistic=mc["statistic"], p_value=mc["p_value"],
                             p_holm=pw_holm[2 * i], method=mc["method"]))
        pw_rows.append(dict(comparison=f"GSTE+isotonic vs {gnn_name}", test="delong",
                             seed_used=0, auc_a=dl["auc_a"], auc_b=dl["auc_b"],
                             statistic=dl["z"], p_value=dl["p_value"],
                             p_holm=pw_holm[2 * i + 1], method="delong_covariance"))
    pw_df = pd.DataFrame(pw_rows)
    pw_df.to_csv(os.path.join(OUT_DIR, "rq1_pointwise_significance.csv"), index=False)

    compute_df = pd.DataFrame(compute_rows)
    print(df.groupby("model").f1.agg(["mean", "std"]))
    print(sig_df)
    print(pw_df)
    return df, sig_df, compute_df, pw_df, pointwise


# =========================================================================
# SECTION 7b -- Diagnostic: decomposing the post-timestep-43 collapse
#               (Section VIII item 5 -- "the direct next step is plotting
#               [per-timestep label counts, illicit base rate, feature
#               summary statistics] against the F1 collapse"). Uses data
#               already loaded plus the GSTE seed-0 test predictions
#               captured above -- no retraining needed.
# =========================================================================
def run_diagnostic_timestep43(feats, labels, timesteps, gste_test_prob,
                               collapse_timestep: int = 43):
    print("=== Diagnostic: post-timestep-43 collapse, candidate causes "
          "(Section VIII item 5) ===")
    X_raw = feats.drop(columns=["timestep"]).to_numpy(dtype=np.float32)
    y = labels.values
    labeled_mask = y != -1
    test_mask = (timesteps > WEBER_TRAIN_MAX_T) & labeled_mask

    test_ts = timesteps[test_mask]
    test_y = y[test_mask]
    test_X = X_raw[test_mask]
    gste_test_prob = np.asarray(gste_test_prob)
    assert len(gste_test_prob) == test_mask.sum(), (
        "gste_test_prob must already be sliced to this same test_mask "
        "(Experiment A's pointwise['GSTE+isotonic'] is exactly this)."
    )

    rows = []
    for t in sorted(np.unique(test_ts)):
        tmask = test_ts == t
        n_labeled = int(tmask.sum())
        n_illicit = int((test_y[tmask] == 1).sum())
        illicit_rate = n_illicit / n_labeled if n_labeled else float("nan")
        mean_abs_feature = float(np.mean(np.abs(test_X[tmask]))) if n_labeled else float("nan")
        f1_t = (f1_score(test_y[tmask], (gste_test_prob[tmask] >= 0.5).astype(int),
                          zero_division=0) if n_labeled else float("nan"))
        rows.append(dict(timestep=int(t), n_labeled=n_labeled, n_illicit=n_illicit,
                          illicit_rate=illicit_rate, mean_abs_feature=mean_abs_feature,
                          f1=f1_t))
    diag_df = pd.DataFrame(rows)
    diag_df.to_csv(os.path.join(OUT_DIR, "timestep43_diagnostics.csv"), index=False)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(4, 1, figsize=(8, 10), sharex=True)
        axes[0].plot(diag_df.timestep, diag_df.f1, marker="o")
        axes[0].set_ylabel("GSTE+iso F1 (@0.5)")
        axes[1].plot(diag_df.timestep, diag_df.illicit_rate, marker="o", color="tab:orange")
        axes[1].set_ylabel("Illicit base rate")
        axes[2].plot(diag_df.timestep, diag_df.n_labeled, marker="o", color="tab:green")
        axes[2].set_ylabel("# labeled nodes")
        axes[3].plot(diag_df.timestep, diag_df.mean_abs_feature, marker="o", color="tab:red")
        axes[3].set_ylabel("Mean |raw feature|")
        axes[3].set_xlabel("Timestep (test period, t > 34)")
        for ax in axes:
            ax.axvline(collapse_timestep, color="gray", linestyle="--", linewidth=1)
            ax.grid(alpha=0.3)
        fig.suptitle(f"Candidate causes of the F1 collapse after timestep {collapse_timestep}")
        fig.tight_layout()
        fig.savefig(os.path.join(OUT_DIR, "fig_timestep43_diagnostics.png"), dpi=150)
        plt.close(fig)
        print("[diagnostic] wrote fig_timestep43_diagnostics.png")
    except Exception as e:
        print(f"[diagnostic] plotting skipped ({type(e).__name__}: {e}) "
              "-- timestep43_diagnostics.csv still has the full table")

    print(diag_df)
    return diag_df


def _build_snapshot_cache(X_scaled, timesteps, A):
    """Pre-slices the global scaled feature block + adjacency into one
    PyG-ready (x, edge_index) pair per timestep, to avoid recomputing
    this on every epoch/seed."""
    cache = {}
    unique_ts = np.unique(timesteps)
    A_coo = A.tocoo()
    for t in unique_ts:
        idx = np.where(timesteps == t)[0]
        idx_set = set(idx.tolist())
        local_map = {g: l for l, g in enumerate(idx)}
        mask_edges = [(local_map[r], local_map[c]) for r, c in zip(A_coo.row, A_coo.col)
                      if r in idx_set and c in idx_set]
        if mask_edges:
            edge_index = torch.tensor(mask_edges, dtype=torch.long).t().contiguous()
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
        x = torch.tensor(X_scaled[idx], dtype=torch.float32)
        cache[t] = (x.to(DEVICE), edge_index.to(DEVICE), idx)
    return cache


def train_gnn(conv_type, snapshot_cache, timesteps, y, train_max_t, params, seed):
    set_seed(seed)
    model = TemporalGNN(conv_type, in_dim=1158, hidden_dim=params["hidden_dim"],
                         gru_dim=params["gru_dim"], n_blocks=params["n_blocks"],
                         dropout=params["dropout"]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=params["lr"],
                             weight_decay=params["weight_decay"])
    scaler = torch.cuda.amp.GradScaler(enabled=(DEVICE.type == "cuda"))

    train_ts = sorted([t for t in snapshot_cache if t <= train_max_t])
    window = params["temporal_window"]

    train_labels_full = y.copy()
    cb_weights = class_balanced_weight(train_labels_full[train_labels_full != -1],
                                        beta=params["class_balanced_beta"]).to(DEVICE)

    t0 = time.perf_counter()
    model.train()
    for epoch in range(params["epochs"]):
        for end_i in range(window - 1, len(train_ts)):
            win_ts = train_ts[end_i - window + 1: end_i + 1]
            snapshots = [(snapshot_cache[t][0], snapshot_cache[t][1]) for t in win_ts]
            last_t = win_ts[-1]
            idx_global = snapshot_cache[last_t][2]
            labels_t = torch.tensor(y[idx_global], dtype=torch.long, device=DEVICE)
            labeled = labels_t != -1
            if labeled.sum() == 0:
                continue
            opt.zero_grad()
            with torch.cuda.amp.autocast(enabled=(DEVICE.type == "cuda")):
                logits = model(snapshots)
                loss = F.binary_cross_entropy_with_logits(
                    logits[labeled], labels_t[labeled].float(),
                    pos_weight=cb_weights[1] / cb_weights[0],
                )
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), params["grad_clip"])
            scaler.step(opt)
            scaler.update()
    train_time = time.perf_counter() - t0
    return model, train_time


def predict_gnn(model, snapshot_cache, timesteps, window=6):
    model.eval()
    all_ts = sorted(snapshot_cache.keys())
    n_total = len(timesteps)
    prob_all = np.zeros(n_total, dtype=np.float32)
    t0 = time.perf_counter()
    with torch.no_grad():
        for end_i in range(window - 1, len(all_ts)):
            win_ts = all_ts[end_i - window + 1: end_i + 1]
            snapshots = [(snapshot_cache[t][0], snapshot_cache[t][1]) for t in win_ts]
            last_t = win_ts[-1]
            idx_global = snapshot_cache[last_t][2]
            logits = model(snapshots)
            prob_all[idx_global] = torch.sigmoid(logits).cpu().numpy()
    infer_time = (time.perf_counter() - t0) / max(n_total, 1) * 1000
    return prob_all, infer_time


# =========================================================================
# SECTION 8 -- Experiment B: equal-budget Optuna tuning for GNNs
# =========================================================================
def run_experiment_b(feats, labels, A, timesteps, snapshot_cache=None):
    print("=== Experiment B: equal-budget GNN tuning (Optuna, "
          f"{N_OPTUNA_TRIALS} trials each) ===")
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    X_raw = feats.drop(columns=["timestep"]).to_numpy(dtype=np.float32)
    labeled_mask = labels.values != -1
    train_mask = (timesteps <= WEBER_TRAIN_MAX_T) & labeled_mask
    test_mask = (timesteps > WEBER_TRAIN_MAX_T) & labeled_mask
    # validation window for tuning: last slice of the training period,
    # NEVER the test period -- "no hyperparameter was selected by
    # observing test-period performance" (Section IV)
    val_cut = np.quantile(timesteps[train_mask], 0.8)
    val_mask = train_mask & (timesteps > val_cut)

    spectral = build_spectral_block_1158(X_raw, A)
    spectral_scaled = standardize_fit_on_train(spectral, train_mask)
    cache = snapshot_cache or _build_snapshot_cache(spectral_scaled, timesteps, A)
    y = labels.values

    best_params_all = {}
    tuned_rows = []
    compute_rows = []

    for conv_type, label_name in [("gcn", "GCN"), ("sage", "GraphSAGE"), ("grn", "GRN")]:
        def objective(trial):
            params = dict(
                hidden_dim=trial.suggest_categorical("hidden_dim", [64, 128, 256]),
                gru_dim=trial.suggest_categorical("gru_dim", [32, 64, 128]),
                n_blocks=trial.suggest_int("n_blocks", 1, 3),
                dropout=trial.suggest_float("dropout", 0.0, 0.5),
                temporal_window=trial.suggest_categorical("temporal_window", [3, 6, 9]),
                lr=trial.suggest_float("lr", 1e-5, 3e-3, log=True),
                weight_decay=trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
                grad_clip=1.0, epochs=20,  # shortened epochs during search only
                class_balanced_beta=0.999,
            )
            model, _ = train_gnn(conv_type, cache, timesteps, y,
                                  train_max_t=int(val_cut), params=params, seed=0)
            prob_all, _ = predict_gnn(model, cache, timesteps, window=params["temporal_window"])
            _, best_f1 = best_threshold_by_f1(y[val_mask], prob_all[val_mask])
            return best_f1

        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=N_OPTUNA_TRIALS)
        best = dict(study.best_params)
        best.update(grad_clip=1.0, epochs=50, class_balanced_beta=0.999)
        best_params_all[label_name] = dict(best_params=best,
                                            best_val_f1=study.best_value)

        # retrain with tuned params across N_SEEDS_GNN seeds, report on test
        for seed in range(N_SEEDS_GNN):
            model, train_time = train_gnn(conv_type, cache, timesteps, y,
                                           train_max_t=WEBER_TRAIN_MAX_T,
                                           params=best, seed=seed)
            prob_all, infer_time = predict_gnn(model, cache, timesteps,
                                                window=best["temporal_window"])
            m = compute_metrics(y[test_mask], prob_all[test_mask], threshold=0.5)
            tuned_rows.append(dict(model=f"{label_name} (tuned)", seed=seed, **m))
            compute_rows.append(dict(model=f"{label_name} (tuned)",
                                      n_params=count_parameters(model),
                                      train_time_s=train_time,
                                      inference_time_s_per_1000_rows=infer_time))

    with open(os.path.join(OUT_DIR, "gnn_tuning_best_params.json"), "w") as f:
        json.dump(best_params_all, f, indent=2)
    tuned_df = pd.DataFrame(tuned_rows)
    tuned_df.to_csv(os.path.join(OUT_DIR, "results_rq1_tuned_comparison.csv"), index=False)
    print(tuned_df.groupby("model").f1.agg(["mean", "std"]))
    return tuned_df, pd.DataFrame(compute_rows), best_params_all


# =========================================================================
# SECTION 9 -- Experiment C: full 1,158-column statistically-tested
#              protocol ablation (replaces the 447-column stand-in)
# =========================================================================
def run_experiment_c(feats, labels, A, timesteps):
    print("=== Experiment C: statistically-tested protocol, FULL 1,158-column block ===")
    X_raw = feats.drop(columns=["timestep"]).to_numpy(dtype=np.float32)
    labeled_mask = labels.values != -1
    y = labels.values

    train_mask = (timesteps <= STAT_TRAIN_MAX_T) & labeled_mask
    calib_mask = (timesteps > STAT_TRAIN_MAX_T) & (timesteps <= STAT_CALIB_MAX_T) & labeled_mask
    thresh_mask = (timesteps > STAT_CALIB_MAX_T) & (timesteps <= STAT_THRESH_MAX_T) & labeled_mask
    test_mask = (timesteps > STAT_THRESH_MAX_T) & labeled_mask

    raw_scaled = standardize_fit_on_train(X_raw, train_mask)
    spectral_full = build_spectral_block_1158(X_raw, A)
    spectral_scaled = standardize_fit_on_train(spectral_full, train_mask)

    configs = [
        ("full_stack", True, True, True),     # stacking + full spectral + iso
        ("no_stacking", False, True, True),
        ("no_spectral", True, False, True),   # raw-only, full stacking
        ("no_isotonic", True, True, False),
    ]

    def run_one(seed, use_stacking, use_spectral, use_isotonic, split_mode):
        X_block = spectral_scaled if use_spectral else raw_scaled
        if split_mode == "random":
            rng = np.random.default_rng(seed)
            n = X_block.shape[0]
            perm = rng.permutation(n)
            n_train = train_mask.sum()
            n_calib = calib_mask.sum()
            n_thresh = thresh_mask.sum()
            labeled_idx = np.where(labeled_mask)[0]
            rng.shuffle(labeled_idx)
            tr_idx = labeled_idx[:n_train]
            ca_idx = labeled_idx[n_train:n_train + n_calib]
            th_idx = labeled_idx[n_train + n_calib:n_train + n_calib + n_thresh]
            te_idx = labeled_idx[n_train + n_calib + n_thresh:]
            tr_m = np.zeros(n, dtype=bool); tr_m[tr_idx] = True
            ca_m = np.zeros(n, dtype=bool); ca_m[ca_idx] = True
            th_m = np.zeros(n, dtype=bool); th_m[th_idx] = True
            te_m = np.zeros(n, dtype=bool); te_m[te_idx] = True
        else:
            tr_m, ca_m, th_m, te_m = train_mask, calib_mask, thresh_mask, test_mask

        model = StackedTreeEnsemble(seed=seed, use_stacking=use_stacking)
        model.fit(X_block[tr_m], y[tr_m])
        if use_isotonic:
            model.fit_calibration(X_block[ca_m], y[ca_m])

        thresh_prob = model.predict_proba(X_block[th_m], calibrated=use_isotonic)
        adapt_t, _ = best_threshold_by_f1(y[th_m], thresh_prob)
        test_prob = model.predict_proba(X_block[te_m], calibrated=use_isotonic)
        f1_adapt = f1_score(y[te_m], (test_prob >= adapt_t).astype(int), zero_division=0)
        pr_auc = average_precision_score(y[te_m], test_prob)
        roc_auc = roc_auc_score(y[te_m], test_prob)

        oracle_t, oracle_f1 = best_threshold_by_f1(y[te_m], test_prob)
        threshold_gap = oracle_f1 - f1_adapt
        return dict(f1_adapt=f1_adapt, pr_auc=pr_auc, roc_auc=roc_auc,
                     threshold_gap=threshold_gap)

    rows = []
    for config_name, use_stacking, use_spectral, use_isotonic in configs:
        for split_mode in ["chronological", "random"]:
            for seed in range(N_SEEDS_STAT):
                r = run_one(seed, use_stacking, use_spectral, use_isotonic, split_mode)
                rows.append(dict(config=config_name, split=split_mode, seed=seed, **r))

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "results_statistical_protocol_1158.csv"), index=False)

    # Holm-corrected paired Wilcoxon per ablation factor (chronological split only,
    # matching Table V's design), comparing "full_stack" against the single-factor-off configs
    sig_rows = []
    base = df[(df.config == "full_stack") & (df.split == "chronological")].sort_values("seed")
    factor_map = {"no_stacking": "Stacking", "no_spectral": "Spectral features",
                  "no_isotonic": "Isotonic calib."}
    p_vals, meta = [], []
    for cfg, factor_name in factor_map.items():
        other = df[(df.config == cfg) & (df.split == "chronological")].sort_values("seed")
        for metric in ["f1_adapt", "pr_auc"]:
            a = base[metric].to_numpy()
            b = other[metric].to_numpy()
            p = paired_wilcoxon(a, b)
            p_vals.append(p)
            meta.append((factor_name, metric, (a - b).mean()))
    p_holm = holm_correction(p_vals)
    for (factor_name, metric, effect), p in zip(meta, p_holm):
        sig_rows.append(dict(factor=factor_name, metric=metric, effect=effect, p_holm=p))

    # Kendall tau between chronological and random rankings (mean f1_adapt per config)
    chrono_means = df[df.split == "chronological"].groupby("config").f1_adapt.mean().to_dict()
    random_means = df[df.split == "random"].groupby("config").f1_adapt.mean().to_dict()
    tau = kendall_tau_ranks(chrono_means, random_means)
    sig_rows.append(dict(factor="Kendall_tau_random_vs_chrono", metric="f1_adapt",
                          effect=tau, p_holm=np.nan))

    sig_df = pd.DataFrame(sig_rows)
    sig_df.to_csv(os.path.join(OUT_DIR, "statistical_protocol_1158_significance.csv"),
                   index=False)
    print(df.groupby(["config", "split"]).f1_adapt.mean())
    print(sig_df)
    return df, sig_df


# =========================================================================
# MAIN
# =========================================================================
def dump_to_stdout(summary: dict):
    """Print every result to stdout, in full, as text.

    This exists because the previous run's output files were lost:
    Kaggle discards /kaggle/working unless you explicitly Save Version,
    and a Colab runtime wipes /content when it disconnects. The notebook
    CELL OUTPUT survives both. So every number this script produces is
    printed here as well as written to disk, and the whole summary is
    echoed as JSON at the end -- if the files disappear again, the
    notebook output alone is still a complete, copy-pasteable record.
    """
    pd.set_option("display.max_rows", 400)
    pd.set_option("display.max_columns", 60)
    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", lambda v: f"{v:.6f}")

    print("\n\n" + "#" * 78)
    print("# FULL RESULTS DUMP -- copy this whole cell output if the files are lost")
    print("#" * 78)
    for name, payload in summary.items():
        print("\n" + "=" * 78)
        print(f"== {name}")
        print("=" * 78)
        if isinstance(payload, list) and payload and isinstance(payload[0], dict):
            print(pd.DataFrame(payload).to_string(index=False))
        else:
            print(json.dumps(payload, indent=2, default=str))

    print("\n\n" + "#" * 78)
    print("# SAME CONTENT AS JSON (paste this back if the .json file is gone)")
    print("#" * 78)
    print(json.dumps(summary, indent=1, default=str))


# =========================================================================
# TABLE III + TABLE IV REGENERATION
#
# Regenerates BOTH of the paper's central tables from this one file, so
# every number in them -- and every significance test attached to them --
# comes from a single reproducible script. This exists because the
# original per-seed outputs behind the submitted Tables III/IV no longer
# exist, which left the paper's reproducibility commitment (Section IV,
# Reviewer #7 point 14) unsatisfiable: a reader running the released code
# would get different numbers from the ones printed in the tables.
#
#   Table III -- 1,158-column spectral block, Weber protocol, fixed 0.5
#                threshold: RF-Weber anchor, GCN, GraphSAGE, GRN,
#                ENS +spectral, GSTE (uncal.), GSTE + isotonic
#   Table IV  -- raw 165-column AF block, same protocol: RF-Weber anchor,
#                LGBM, RF, CatBoost, ENS (flat average),
#                GSTE (stacked, uncal.), GSTE + isotonic
#
# Two fits per seed per feature block cover almost all of it: the stacked
# fit yields BOTH GSTE rows (the uncalibrated row is read from the same
# fitted model before calibration, so it is free), and the flat-ensemble
# fit yields the three individual learner rows plus the flat-average row,
# since a flat ensemble just *is* the three base learners fitted on the
# full training period.
# =========================================================================

# Weber et al. (2019)'s Random Forest configuration, used only for the
# "RF-Weber (ref.)" anchor row -- deliberately NOT the paper's own Table I
# RF settings, which is why Table IV carries both an "RF-Weber (ref.)" row
# and a separate "RF" row. If your original anchor used different
# settings, change them here; nothing else in this script depends on them.
RF_WEBER_PARAMS = dict(n_estimators=50, max_features=50)


def run_tables_iii_iv(feats, labels, A, timesteps):
    print("=== Regenerating Table III (spectral) + Table IV (raw AF) ===",
          flush=True)
    X_raw = feats.drop(columns=["timestep"]).to_numpy(dtype=np.float32)
    y = labels.values
    labeled = y != -1
    train_mask = (timesteps <= WEBER_TRAIN_MAX_T) & labeled
    test_mask = (timesteps > WEBER_TRAIN_MAX_T) & labeled
    y_test = y[test_mask]

    raw_scaled = standardize_fit_on_train(X_raw, train_mask)
    spectral = build_spectral_block_1158(X_raw, A)
    spectral_scaled = standardize_fit_on_train(spectral, train_mask)

    # Calibration window: last 20% of the TRAINING timesteps, never test
    # (Section III-D) -- identical to Experiment A.
    calib_cut = np.quantile(timesteps[train_mask], 0.8)
    calib_mask = train_mask & (timesteps > calib_cut)

    rows, compute_rows, pointwise = [], [], {}

    for block_name, X in [("spectral", spectral_scaled), ("raw", raw_scaled)]:
        for seed in range(N_SEEDS_TREE):
            # ---- stacked fit -> GSTE (uncal.) AND GSTE + isotonic ----
            set_seed(seed)
            t0 = time.perf_counter()
            with PeakMemory() as mem:
                stacked = StackedTreeEnsemble(seed=seed, use_stacking=True)
                stacked.fit(X[train_mask], y[train_mask])
                stacked.fit_calibration(X[calib_mask], y[calib_mask])
            train_time = time.perf_counter() - t0

            t1 = time.perf_counter()
            p_cal = stacked.predict_proba(X[test_mask], calibrated=True)
            infer_time = (time.perf_counter() - t1) / max(test_mask.sum(), 1) * 1000
            p_unc = stacked.predict_proba(X[test_mask], calibrated=False)

            rows.append(dict(block=block_name, model="GSTE + isotonic", seed=seed,
                             **compute_metrics(y_test, p_cal)))
            rows.append(dict(block=block_name, model="GSTE (uncal.)", seed=seed,
                             **compute_metrics(y_test, p_unc)))
            compute_rows.append(dict(
                model=f"GSTE + isotonic [{block_name}]", n_params=np.nan,
                train_time_s=train_time, inference_time_s_per_1000_rows=infer_time,
                peak_rss_mb=mem.peak_rss_mb, peak_gpu_mb=mem.peak_gpu_mb,
                model_size_mb=model_size_mb(stacked), **tree_complexity(stacked)))
            if seed == 0 and block_name == "spectral":
                pointwise["GSTE+isotonic"] = p_cal.copy()

            # ---- flat fit -> LGBM, RF, CatBoost, ENS (flat average) ----
            set_seed(seed)
            t0 = time.perf_counter()
            with PeakMemory() as mem_f:
                flat = StackedTreeEnsemble(seed=seed, use_stacking=False)
                flat.fit(X[train_mask], y[train_mask])
            flat_train_time = time.perf_counter() - t0

            P = flat._base_probs(X[test_mask])          # (n_test, 3)
            for j, nm in enumerate(["LGBM", "RF", "CatBoost"]):
                rows.append(dict(block=block_name, model=nm, seed=seed,
                                 **compute_metrics(y_test, P[:, j])))
            ens_name = "ENS +spectral" if block_name == "spectral" else "ENS (flat average)"
            rows.append(dict(block=block_name, model=ens_name, seed=seed,
                             **compute_metrics(y_test, P.mean(axis=1))))
            compute_rows.append(dict(
                model=f"{ens_name} [{block_name}]", n_params=np.nan,
                train_time_s=flat_train_time,
                inference_time_s_per_1000_rows=np.nan,
                peak_rss_mb=mem_f.peak_rss_mb, peak_gpu_mb=mem_f.peak_gpu_mb,
                model_size_mb=model_size_mb(flat), **tree_complexity(flat)))

            print(f"  [{block_name}] seed {seed+1}/{N_SEEDS_TREE} done "
                  f"({train_time:.0f}s stacked, {flat_train_time:.0f}s flat)",
                  flush=True)

    # ---- RF-Weber anchor: Weber's own RF config, raw AF features ----
    for seed in range(N_SEEDS_TREE):
        set_seed(seed)
        rfw = RandomForestClassifier(random_state=seed, n_jobs=-1,
                                      **RF_WEBER_PARAMS)
        rfw.fit(raw_scaled[train_mask], y[train_mask])
        p = rfw.predict_proba(raw_scaled[test_mask])[:, 1]
        rows.append(dict(block="raw", model="RF-Weber (ref.)", seed=seed,
                         **compute_metrics(y_test, p)))
    print("  RF-Weber anchor done", flush=True)

    # ---- GNN baselines on the spectral block (Table III only) ----
    cache = _build_snapshot_cache(spectral_scaled, timesteps, A)
    for conv_type, nm in [("gcn", "GCN"), ("sage", "GraphSAGE"), ("grn", "GRN")]:
        for seed in range(N_SEEDS_GNN):
            set_seed(seed)
            with PeakMemory() as mem_g:
                model, train_time = train_gnn(conv_type, cache, timesteps, y,
                                               train_max_t=WEBER_TRAIN_MAX_T,
                                               params=GNN_DEFAULT_PARAMS, seed=seed)
            prob_all, infer_time = predict_gnn(model, cache, timesteps)
            rows.append(dict(block="spectral", model=nm, seed=seed,
                             **compute_metrics(y_test, prob_all[test_mask])))
            compute_rows.append(dict(
                model=nm, n_params=count_parameters(model),
                train_time_s=train_time,
                inference_time_s_per_1000_rows=infer_time,
                peak_rss_mb=mem_g.peak_rss_mb, peak_gpu_mb=mem_g.peak_gpu_mb,
                model_size_mb=model_size_mb(model), n_trees=np.nan,
                lgbm_leaves=np.nan, rf_max_depth=np.nan,
                catboost_depth=np.nan, stacking=False))
            if seed == 0:
                pointwise[nm] = prob_all[test_mask].copy()
        print(f"  GNN {nm} done", flush=True)

    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(os.path.join(OUT_DIR, "tables_iii_iv_per_seed.csv"), index=False)

    # ---- assemble the two tables in the paper's own row order ----
    metric_cols = ["acc", "f1", "prec", "rec", "pr_auc", "roc_auc"]
    agg = (per_seed.groupby(["block", "model"])[metric_cols]
           .agg(["mean", "std"]).reset_index())
    agg.columns = ["block", "model"] + [f"{m}_{s}" for m, s in agg.columns[2:]]
    agg.to_csv(os.path.join(OUT_DIR, "tables_iii_iv_aggregated.csv"), index=False)

    def _table(block, order):
        sub = agg[agg.block == block].set_index("model")
        keep = [m for m in order if m in sub.index]
        return sub.loc[keep].reset_index()

    table_iii = _table("spectral", ["GCN", "GraphSAGE", "GRN", "ENS +spectral",
                                     "GSTE (uncal.)", "GSTE + isotonic"])
    # The RF-Weber anchor is a raw-AF model but appears in BOTH tables,
    # exactly as in the submitted paper.
    rfw_row = agg[(agg.block == "raw") & (agg.model == "RF-Weber (ref.)")]
    table_iii = pd.concat([rfw_row, table_iii], ignore_index=True)

    table_iv = _table("raw", ["RF-Weber (ref.)", "LGBM", "RF", "CatBoost",
                               "ENS (flat average)", "GSTE (uncal.)",
                               "GSTE + isotonic"])

    # Same column order in both, so the printed output is directly
    # comparable row-for-row with the paper's tables.
    col_order = ["model", "block"] + [c for c in agg.columns
                                       if c not in ("model", "block")]
    table_iii = table_iii[col_order]
    table_iv = table_iv[col_order]

    table_iii.to_csv(os.path.join(OUT_DIR, "table_iii_regenerated.csv"), index=False)
    table_iv.to_csv(os.path.join(OUT_DIR, "table_iv_regenerated.csv"), index=False)

    print("\n---- TABLE III (1,158-col spectral block) ----")
    print(table_iii.to_string(index=False))
    print("\n---- TABLE IV (raw 165-col AF block) ----")
    print(table_iv.to_string(index=False))

    # ---- significance: GSTE+isotonic (spectral) vs each GNN ----
    gste_f1 = per_seed[(per_seed.block == "spectral")
                       & (per_seed.model == "GSTE + isotonic")].f1.to_numpy()
    comparisons, p_vals = [], []
    for nm in ["GCN", "GraphSAGE", "GRN"]:
        gnn_f1 = per_seed[(per_seed.block == "spectral")
                          & (per_seed.model == nm)].f1.to_numpy()
        p_welch, p_mw = welch_mannwhitney(gste_f1, gnn_f1)
        diff, lo, hi = bootstrap_ci_diff(gste_f1, gnn_f1)
        comparisons.append(dict(comparison=f"GSTE+isotonic vs {nm}",
                                mean_a=gste_f1.mean(), mean_b=gnn_f1.mean(),
                                diff=diff, ci_lo=lo, ci_95=hi,
                                p_welch=p_welch, p_mannwhitney=p_mw))
        p_vals.append(min(p_welch, p_mw))
    for row, p in zip(comparisons, holm_correction(p_vals)):
        row["p_holm"] = p
    sig_df = pd.DataFrame(comparisons)
    sig_df.to_csv(os.path.join(OUT_DIR, "table_iii_significance.csv"), index=False)

    # ---- paired point-prediction tests on the same seed-0 models ----
    pw_rows, pw_meta, pw_p = [], [], []
    g0 = pointwise["GSTE+isotonic"]
    for nm in ["GCN", "GraphSAGE", "GRN"]:
        mc = mcnemar_test(y_test, g0, pointwise[nm], threshold=0.5)
        dl = delong_test(y_test, g0, pointwise[nm])
        pw_meta.append((nm, mc, dl)); pw_p += [mc["p_value"], dl["p_value"]]
    pw_holm = holm_correction(pw_p)
    for i, (nm, mc, dl) in enumerate(pw_meta):
        pw_rows.append(dict(comparison=f"GSTE+isotonic vs {nm}", test="mcnemar",
                            n10=mc["n10"], n01=mc["n01"], statistic=mc["statistic"],
                            p_value=mc["p_value"], p_holm=pw_holm[2 * i],
                            method=mc["method"]))
        pw_rows.append(dict(comparison=f"GSTE+isotonic vs {nm}", test="delong",
                            auc_a=dl["auc_a"], auc_b=dl["auc_b"], statistic=dl["z"],
                            p_value=dl["p_value"], p_holm=pw_holm[2 * i + 1],
                            method="delong_covariance"))
    pw_df = pd.DataFrame(pw_rows)
    pw_df.to_csv(os.path.join(OUT_DIR, "table_iii_pointwise_significance.csv"),
                 index=False)

    # ---- RQ2 cross-check Reviewer #5 point 1 turns on: does the raw-AF
    # GSTE+isotonic still beat every GNN in Table III? ----
    raw_gste = per_seed[(per_seed.block == "raw")
                        & (per_seed.model == "GSTE + isotonic")].f1.mean()
    best_gnn = max(per_seed[(per_seed.block == "spectral")
                            & (per_seed.model == nm)].f1.mean()
                   for nm in ["GCN", "GraphSAGE", "GRN"])
    spec_gste = gste_f1.mean()
    rq2 = dict(raw_af_gste_isotonic_f1=float(raw_gste),
               spectral_gste_isotonic_f1=float(spec_gste),
               spectral_minus_raw=float(spec_gste - raw_gste),
               best_gnn_f1=float(best_gnn),
               raw_gste_still_beats_best_gnn=bool(raw_gste > best_gnn))
    print("\n---- RQ2 cross-check (Reviewer #5, point 1) ----")
    print(json.dumps(rq2, indent=2))

    print("\n---- Table III significance ----")
    print(sig_df.to_string(index=False))
    print("\n---- Paired point-prediction tests ----")
    print(pw_df.to_string(index=False))

    return (per_seed, table_iii, table_iv, sig_df, pw_df,
            pd.DataFrame(compute_rows), rq2, pointwise)


def main():
    t_start = time.perf_counter()
    print("Loading Elliptic dataset...", flush=True)
    feats, labels, edges = load_elliptic()
    timesteps = feats["timestep"].to_numpy()
    node_ids = feats.index.to_numpy()
    A, _ = build_global_adjacency(node_ids, edges)
    print(f"Loaded {len(node_ids)} nodes, {edges.shape[0]} edges, "
          f"{int(timesteps.max())} timesteps, {int((labels != -1).sum())} labeled.")
    print(f"[run] device={DEVICE}  N_SEEDS_TREE={N_SEEDS_TREE} "
          f"N_SEEDS_GNN={N_SEEDS_GNN}", flush=True)

    (per_seed, table_iii, table_iv, sig_df, pw_df,
     compute_df, rq2, pointwise) = run_tables_iii_iv(feats, labels, A, timesteps)

    diag_df = run_diagnostic_timestep43(
        feats, labels, timesteps, pointwise["GSTE+isotonic"])

    compute_df.to_csv(os.path.join(OUT_DIR, "compute_efficiency.csv"), index=False)
    agg = (compute_df.groupby("model")
           .agg(train_time_s_mean=("train_time_s", "mean"),
                train_time_s_std=("train_time_s", "std"),
                infer_ms_per_1000_rows=("inference_time_s_per_1000_rows", "mean"),
                peak_rss_mb=("peak_rss_mb", "max"),
                peak_gpu_mb=("peak_gpu_mb", "max"),
                model_size_mb=("model_size_mb", "mean"),
                n_params=("n_params", "max"),
                n_trees=("n_trees", "max"))
           .reset_index())
    agg.to_csv(os.path.join(OUT_DIR, "compute_efficiency_summary.csv"), index=False)

    summary = dict(
        table_iii_regenerated=table_iii.to_dict(orient="records"),
        table_iv_regenerated=table_iv.to_dict(orient="records"),
        tables_iii_iv_per_seed=per_seed.to_dict(orient="records"),
        table_iii_significance=sig_df.to_dict(orient="records"),
        table_iii_pointwise_significance=pw_df.to_dict(orient="records"),
        rq2_cross_check=rq2,
        timestep43_diagnostics=diag_df.to_dict(orient="records"),
        compute_efficiency=compute_df.to_dict(orient="records"),
        compute_efficiency_summary=agg.to_dict(orient="records"),
        run_metadata=dict(
            total_wall_clock_s=time.perf_counter() - t_start,
            device=str(DEVICE),
            gpu_name=(torch.cuda.get_device_name(0)
                      if torch.cuda.is_available() else "cpu-only"),
            n_seeds_tree=N_SEEDS_TREE, n_seeds_gnn=N_SEEDS_GNN,
            rf_weber_params=RF_WEBER_PARAMS,
            torch_version=torch.__version__, out_dir=OUT_DIR),
    )
    with open(os.path.join(OUT_DIR, "results_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)

    dump_to_stdout(summary)
    mins = summary["run_metadata"]["total_wall_clock_s"] / 60
    print(f"\n\nAll done in {mins:.1f} min. Files are in {OUT_DIR}, but you do "
          "NOT need them:\neverything above in the cell output is the complete "
          "record -- copy it and send it back.\nOn Kaggle, also click 'Save "
          "Version' if you want the files themselves to persist.")

# ---------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------
N_SEEDS = 5
SPLITS = ["chronological", "random"]
CONFIGS = [
    ("full_stack",   True,  True,  True),
    ("no_stacking",  False, True,  True),
    ("no_spectral",  True,  False, True),
    ("no_isotonic",  True,  True,  False),
]
RULES = ["fixed", "adaptive", "oracle"]
N_BOOT = 10000
MCNEMAR_SEED = 0          # seed whose per-row predictions feed McNemar

# ---------------------------------------------------------------------
# Locate the machinery
# ---------------------------------------------------------------------
OUT = OUT_DIR
print(f"[setup] device={DEVICE}  out={OUT}", flush=True)

# ---------------------------------------------------------------------
# Data, blocks and masks
# ---------------------------------------------------------------------
import os, json, time
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (f1_score, precision_score, recall_score,
                             average_precision_score, roc_auc_score)

t0 = time.time()
feats, labels, edges = load_elliptic()
timesteps = feats["timestep"].to_numpy()
node_ids = feats.index.to_numpy()
A, _ = build_global_adjacency(node_ids, edges)
print(f"[data] {len(node_ids)} nodes, {edges.shape[0]} edges, "
      f"{int((labels != -1).sum())} labelled", flush=True)

X_raw = feats.drop(columns=["timestep"]).to_numpy(dtype=np.float32)
labeled_mask = labels.values != -1
y = labels.values

train_mask  = (timesteps <= STAT_TRAIN_MAX_T) & labeled_mask
calib_mask  = (timesteps > STAT_TRAIN_MAX_T) & (timesteps <= STAT_CALIB_MAX_T) & labeled_mask
thresh_mask = (timesteps > STAT_CALIB_MAX_T) & (timesteps <= STAT_THRESH_MAX_T) & labeled_mask
test_mask   = (timesteps > STAT_THRESH_MAX_T) & labeled_mask
print(f"[masks] train={train_mask.sum()} calib={calib_mask.sum()} "
      f"thresh={thresh_mask.sum()} test={test_mask.sum()}", flush=True)

raw_scaled = standardize_fit_on_train(X_raw, train_mask)
print("[block] building the 1,158-column block ...", flush=True)
spectral_scaled = standardize_fit_on_train(
    build_spectral_block_1158(X_raw, A), train_mask)
print(f"[block] done in {time.time()-t0:.1f}s", flush=True)

# ---------------------------------------------------------------------
# One fit, three threshold rules
# ---------------------------------------------------------------------
def _masks_for(split_mode, seed):
    if split_mode == "chronological":
        return train_mask, calib_mask, thresh_mask, test_mask
    rng = np.random.default_rng(seed)
    n = len(y)
    idx = np.where(labeled_mask)[0]
    rng.shuffle(idx)
    n_tr, n_ca, n_th = train_mask.sum(), calib_mask.sum(), thresh_mask.sum()
    cuts = [idx[:n_tr], idx[n_tr:n_tr+n_ca],
            idx[n_tr+n_ca:n_tr+n_ca+n_th], idx[n_tr+n_ca+n_th:]]
    out = []
    for c in cuts:
        m = np.zeros(n, dtype=bool); m[c] = True; out.append(m)
    return tuple(out)


def run_one(config_name, use_stacking, use_spectral, use_isotonic,
            split_mode, seed):
    set_seed(seed)
    X_block = spectral_scaled if use_spectral else raw_scaled
    tr_m, ca_m, th_m, te_m = _masks_for(split_mode, seed)

    t_fit = time.time()
    model = StackedTreeEnsemble(seed=seed, use_stacking=use_stacking)
    model.fit(X_block[tr_m], y[tr_m])
    if use_isotonic:
        model.fit_calibration(X_block[ca_m], y[ca_m])
    fit_s = time.time() - t_fit

    thresh_prob = model.predict_proba(X_block[th_m], calibrated=use_isotonic)
    test_prob = model.predict_proba(X_block[te_m], calibrated=use_isotonic)
    y_te = y[te_m]

    t_adapt, _ = best_threshold_by_f1(y[th_m], thresh_prob)
    t_oracle, _ = best_threshold_by_f1(y_te, test_prob)
    thr = {"fixed": 0.5, "adaptive": float(t_adapt), "oracle": float(t_oracle)}

    # discrimination depends on the score vector only -- computed once
    pr_auc = float(average_precision_score(y_te, test_prob))
    roc_auc = float(roc_auc_score(y_te, test_prob))

    rows, preds = [], {}
    for rule in RULES:
        p = (test_prob >= thr[rule]).astype(int)
        preds[rule] = p
        rows.append(dict(
            config=config_name, split=split_mode, seed=seed, rule=rule,
            threshold=thr[rule],
            f1=float(f1_score(y_te, p, zero_division=0)),
            precision=float(precision_score(y_te, p, zero_division=0)),
            recall=float(recall_score(y_te, p, zero_division=0)),
            n_flagged=int(p.sum()),
            pr_auc=pr_auc, roc_auc=roc_auc,
            tie_fraction=float(np.mean(
                pd.Series(test_prob).duplicated(keep=False))),
            fit_seconds=fit_s))
    return rows, preds, y_te


# ---------------------------------------------------------------------
# Run the grid
# ---------------------------------------------------------------------
all_rows, kept_preds = [], {}
n_fits = len(CONFIGS) * len(SPLITS) * N_SEEDS
k = 0
for cname, st, sp, iso in CONFIGS:
    for split_mode in SPLITS:
        for seed in range(N_SEEDS):
            k += 1
            print(f"[{k}/{n_fits}] {cname} / {split_mode} / seed {seed}",
                  flush=True)
            rows, preds, y_te = run_one(cname, st, sp, iso, split_mode, seed)
            all_rows.extend(rows)
            if seed == MCNEMAR_SEED:
                kept_preds[(cname, split_mode)] = (preds, y_te)

df = pd.DataFrame(all_rows)
df.to_csv(os.path.join(OUT, "threshold_ablation_per_seed.csv"), index=False)
print(df.groupby(["config", "split", "rule"])[
    ["f1", "precision", "recall", "threshold"]].mean().round(4).to_string(),
    flush=True)

# ---------------------------------------------------------------------
# Invariance check: the rule cannot move discrimination
# ---------------------------------------------------------------------
inv = df.groupby(["config", "split", "seed"])[["pr_auc", "roc_auc"]].nunique()
assert (inv == 1).all().all(), "PR/ROC-AUC differ across rules -- impossible"
print("[check] PR-AUC and ROC-AUC identical across all three rules: PASS",
      flush=True)

# ---------------------------------------------------------------------
# Paired seed-level effects (chronological), with the floor stated
# ---------------------------------------------------------------------
def paired_boot(d, n_boot=N_BOOT, seed=0):
    """Paired bootstrap on the differences themselves. The released
    bootstrap_ci_diff resamples the two arms independently, which is an
    unpaired interval and too wide for this design."""
    rng = np.random.default_rng(seed)
    d = np.asarray(d, dtype=float)
    means = np.array([rng.choice(d, size=len(d), replace=True).mean()
                      for _ in range(n_boot)])
    return float(d.mean()), float(np.percentile(means, 2.5)), \
        float(np.percentile(means, 97.5))


contrasts = [("adaptive", "fixed"), ("oracle", "adaptive")]
eff_rows = []
for split_mode in SPLITS:
    for cname, *_ in CONFIGS:
        sub = df[(df.config == cname) & (df.split == split_mode)]
        for hi, lo in contrasts:
            a = sub[sub.rule == hi].sort_values("seed").f1.to_numpy()
            b = sub[sub.rule == lo].sort_values("seed").f1.to_numpy()
            d = a - b
            # paired_wilcoxon returns a bare p-value, and falls back to
            # 1.0 when every difference is zero -- which can happen here
            # if the frozen threshold lands inside the same tie block
            # as 0.5, so it is a real outcome rather than an error.
            p_w = float(paired_wilcoxon(a, b))
            m, clo, chi = paired_boot(d)
            eff_rows.append(dict(split=split_mode, config=cname,
                                 contrast=f"{hi}-{lo}", delta_f1=m,
                                 ci_lo=clo, ci_hi=chi,
                                 n_identical=int(np.sum(d == 0)),
                                 p_wilcoxon=p_w, n_seeds=len(d)))
eff = pd.DataFrame(eff_rows)
chrono = eff[eff.split == "chronological"].copy()
chrono["p_holm"] = np.nan
for c in contrasts:
    lab = f"{c[0]}-{c[1]}"
    m = chrono.contrast == lab
    chrono.loc[m, "p_holm"] = holm_correction(
        chrono.loc[m, "p_wilcoxon"].to_numpy())
eff = eff.merge(chrono[["split", "config", "contrast", "p_holm"]],
                on=["split", "config", "contrast"], how="left")
eff.to_csv(os.path.join(OUT, "threshold_ablation_effects.csv"), index=False)
print(eff.round(4).to_string(index=False), flush=True)
floor = 2 / 2 ** N_SEEDS
print(f"[floor] {N_SEEDS} paired seeds -> smallest attainable Wilcoxon p = "
      f"{floor:.4f}; Holm over {len(CONFIGS)} configs -> "
      f"{min(floor*len(CONFIGS),1.0):.4f}. Effect sizes and paired "
      f"intervals carry any conclusion, not these p-values.", flush=True)

# ---------------------------------------------------------------------
# Row-level McNemar: thousands of rows, so no seed floor
# ---------------------------------------------------------------------
def mcnemar_on_preds(y_true, pred_a, pred_b):
    ca, cb = pred_a == y_true, pred_b == y_true
    n10 = int(np.sum(ca & ~cb)); n01 = int(np.sum(~ca & cb))
    nd = n10 + n01
    if nd == 0:
        return dict(n10=n10, n01=n01, statistic=0.0, p_value=1.0,
                    method="no_discordant_pairs")
    if nd < 25:
        return dict(n10=n10, n01=n01, statistic=float("nan"),
                    p_value=float(min(2*stats.binom.cdf(min(n10, n01), nd, 0.5), 1.0)),
                    method="exact_binomial")
    s = (abs(n10-n01)-1)**2/nd
    return dict(n10=n10, n01=n01, statistic=float(s),
                p_value=float(1-stats.chi2.cdf(s, df=1)),
                method="chi2_continuity_corrected")


mc_rows = []
for (cname, split_mode), (preds, y_te) in kept_preds.items():
    for hi, lo in contrasts:
        r = mcnemar_on_preds(y_te, preds[hi], preds[lo])
        mc_rows.append(dict(config=cname, split=split_mode,
                            contrast=f"{hi}-{lo}", seed=MCNEMAR_SEED,
                            n_test=len(y_te), **r))
mc = pd.DataFrame(mc_rows)
mc["p_holm"] = holm_correction(mc.p_value.to_numpy())
mc.to_csv(os.path.join(OUT, "threshold_ablation_mcnemar.csv"), index=False)
print(mc.round(6).to_string(index=False), flush=True)

# ---------------------------------------------------------------------
# Is the protocol inflation threshold-mediated?
# ---------------------------------------------------------------------
piv = df.groupby(["config", "split", "rule"]).f1.mean().unstack("split")
if {"random", "chronological"} <= set(piv.columns):
    piv["random_minus_chrono"] = piv["random"] - piv["chronological"]
else:
    print("[gap] only one split was run; the protocol-x-threshold "
          "interaction is skipped.", flush=True)
gap = piv.reset_index()
gap.to_csv(os.path.join(OUT, "threshold_ablation_protocol_gap.csv"), index=False)
print(gap.round(4).to_string(index=False), flush=True)

summary = dict(
    per_seed_rows=len(df),
    mean_f1_by_rule=df[df.split == "chronological"].groupby("rule").f1.mean().round(4).to_dict(),
    mean_threshold_by_rule=df[df.split == "chronological"].groupby("rule").threshold.mean().round(4).to_dict(),
    effects=eff.round(6).to_dict("records"),
    mcnemar=mc.round(8).to_dict("records"),
    protocol_gap_by_rule=gap.round(6).to_dict("records"),
    wilcoxon_floor=floor, n_seeds=N_SEEDS,
    total_minutes=round((time.time()-t0)/60, 1),
)
with open(os.path.join(OUT, "threshold_ablation_summary.json"), "w") as f:
    json.dump(summary, f, indent=2, default=str)
print("\n================ PASTE THIS BACK ================", flush=True)
print(json.dumps(summary, indent=1, default=str), flush=True)
