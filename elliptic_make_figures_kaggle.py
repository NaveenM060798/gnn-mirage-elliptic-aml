"""
elliptic_make_figures_kaggle.py
=========================================================================
Regenerates the three paper figures whose source data was lost:
  fig_feature_importance.png      LightGBM split importances, top 20
  fig_dark_market_collapse.png    per-timestep F1, six configurations
  fig_calibration_composite.png   score distributions, tie fractions,
                                  F1-vs-threshold

Tree models only -- no GNN training, no Optuna -- so expect roughly
25-35 minutes rather than hours.

HOW TO RUN: paste this whole file into one cell on Kaggle (Internet ON)
or Colab (T4 GPU) and run it. Dependencies install themselves and the
Elliptic dataset downloads itself.

IMPORTANT: the output of this script is IMAGE FILES, which -- unlike
every other result in this project -- cannot be copied out of the cell
output. You must download the three PNGs; the footer printed at the end
says exactly how. The numeric diagnostics ARE printed to stdout.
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
# FIGURE REGENERATION
#
# Produces the three figures whose source data was lost: LightGBM split
# importances, the per-timestep collapse across six configurations, and
# the calibration composite. Everything else in the paper is already
# regenerated; these are the last placeholders.
#
# One deliberate change from the submitted version: the calibration
# composite is computed on the FULL 1,158-column block rather than the
# lighter 447-column stand-in. That is the block GSTE actually uses, it
# removes the paper's last feature-block provenance caveat, and the 447
# block's exact composition is not recoverable from the manuscript. The
# tie fraction it reports will therefore differ from the previously
# published 0.54; the printed numbers below are what the paper should
# quote.
# =========================================================================
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
VIOLET, RED = "#6250d6", "#e34948"
INK, MUTED, GRIDC = "#1a1a19", "#5c5b55", "#d8d7d2"


def _style():
    plt.rcParams.update({
        "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6,
        "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
        "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "figure.dpi": 300, "savefig.dpi": 300,
    })


def _tidy(ax, axis="x"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=axis, color=GRIDC, lw=0.5, zorder=0)
    ax.set_axisbelow(True)


def spectral_column_names():
    """Column names for the 1,158-column block, in the order
    build_spectral_block_1158 concatenates them."""
    raw = [f"f{i}" for i in range(165)]
    names = []
    for tag in ["raw", "X1(1-hop)", "X2(2-hop)", "X3(3-hop)", "Xh(high-pass)",
                "nbr-mean", "nbr-std"]:
        names += [f"{tag}:{c}" for c in raw]
    names += ["degree", "log-degree", "pagerank"]
    assert len(names) == 1158
    return names


def expected_calibration_error(y, p, n_bins=15):
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p > lo) & (p <= hi)
        if m.sum() == 0:
            continue
        ece += (m.sum() / len(p)) * abs(y[m].mean() - p[m].mean())
    return float(ece)


def tie_fraction(p):
    """Share of predictions whose exact score is shared with at least one
    other prediction -- the diagnostic Section V-D turns on."""
    _, counts = np.unique(p, return_counts=True)
    return float((counts[counts > 1].sum()) / len(p))


def make_figures(feats, labels, A, timesteps):
    _style()
    X_raw = feats.drop(columns=["timestep"]).to_numpy(dtype=np.float32)
    y = labels.values
    labeled = y != -1
    train_mask = (timesteps <= WEBER_TRAIN_MAX_T) & labeled
    test_mask = (timesteps > WEBER_TRAIN_MAX_T) & labeled

    print("[fig] building the 1,158-column block ...", flush=True)
    block = build_spectral_block_1158(X_raw, A)
    Xs = standardize_fit_on_train(block, train_mask)
    out = {}

    # =================================================== FIG: importances
    print("[fig] 1/3 feature importances ...", flush=True)
    set_seed(0)
    imp_model = lgb.LGBMClassifier(
        random_state=0, verbosity=-1,
        scale_pos_weight=(y[train_mask] == 0).sum() / max((y[train_mask] == 1).sum(), 1),
        **LGBM_PARAMS)
    imp_model.fit(Xs[train_mask], y[train_mask])
    names = np.array(spectral_column_names())
    imp = imp_model.feature_importances_.astype(float)
    order = np.argsort(-imp)[:20]
    top_names, top_imp = names[order], imp[order]
    is_spec = np.array([not n.startswith("raw:") for n in top_names])
    ranks = [int(np.where(np.argsort(-imp) == i)[0][0]) + 1 for i in order]
    out["feature_importance_top20"] = [
        dict(rank=r, feature=n, importance=float(v), spectral=bool(s))
        for r, n, v, s in zip(ranks, top_names, top_imp, is_spec)]
    best_spec = next((r for r, s in zip(ranks, is_spec) if s), None)
    out["best_spectral_rank"] = best_spec
    out["n_spectral_in_top20"] = int(is_spec.sum())

    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    ypos = np.arange(len(top_imp))[::-1]
    ax.barh(ypos, top_imp, 0.68,
            color=[RED if s else BLUE for s in is_spec], zorder=3)
    ax.set_yticks(ypos)
    ax.set_yticklabels([n if len(n) < 22 else n[:21] + "." for n in top_names],
                       fontsize=5.2)
    _tidy(ax)
    ax.set_xlabel("LightGBM split importance")
    h = [plt.Rectangle((0, 0), 1, 1, color=BLUE),
         plt.Rectangle((0, 0), 1, 1, color=RED)]
    ax.legend(h, ["raw feature", "spectral block"], frameon=False,
              loc="lower right")
    ax.set_title(f"Top-20 importances: best spectral column ranks "
                 f"{best_spec}", loc="left", fontsize=6.8)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT_DIR, "fig_feature_importance.png"))
    plt.close(fig)

    # ============================================ FIG: per-timestep collapse
    print("[fig] 2/3 per-timestep collapse (6 configurations) ...", flush=True)
    calib_cut = np.quantile(timesteps[train_mask], 0.8)
    calib_mask = train_mask & (timesteps > calib_cut)

    set_seed(0)
    stacked = StackedTreeEnsemble(seed=0, use_stacking=True)
    stacked.fit(Xs[train_mask], y[train_mask])
    stacked.fit_calibration(Xs[calib_mask], y[calib_mask])
    set_seed(0)
    flat = StackedTreeEnsemble(seed=0, use_stacking=False)
    flat.fit(Xs[train_mask], y[train_mask])

    P = flat._base_probs(Xs[test_mask])
    probs = {
        "LightGBM": P[:, 0], "Random Forest": P[:, 1], "CatBoost": P[:, 2],
        "ENS (flat avg.)": P.mean(axis=1),
        "GSTE (uncal.)": stacked.predict_proba(Xs[test_mask], calibrated=False),
        "GSTE + isotonic": stacked.predict_proba(Xs[test_mask], calibrated=True),
    }
    t_test = timesteps[test_mask]
    y_test = y[test_mask]
    ts = sorted(np.unique(t_test))
    colors = [BLUE, ORANGE, AQUA, YELLOW, VIOLET, RED]

    per_ts = {}
    fig, ax = plt.subplots(figsize=(3.4, 2.25))
    for (nm, p), c in zip(probs.items(), colors):
        f1s = [f1_score(y_test[t_test == t], (p[t_test == t] >= 0.5).astype(int),
                        zero_division=0) for t in ts]
        per_ts[nm] = [float(v) for v in f1s]
        ax.plot(ts, f1s, marker="o", ms=2.6, lw=1.2, color=c, label=nm, zorder=3)
    ax.axvline(43, color=MUTED, ls="--", lw=1.0)
    ax.axvspan(42.5, max(ts) + .5, color="0.93", zorder=0)
    _tidy(ax, axis="y")
    ax.set_xlabel("Timestep (test period)")
    ax.set_ylabel("F1 @0.5")
    ax.set_ylim(-0.03, 1.05)
    # legend outside the axes: on the real data the post-t43 region is
    # at F1~0, so an in-axes legend would sit on top of the finding.
    # No in-axes title: the legend occupies the strip above the axes and
    # the LaTeX caption already names the figure.
    ax.legend(frameon=False, ncol=3, fontsize=5.0, loc="upper center",
              bbox_to_anchor=(0.5, 1.19), columnspacing=1.0,
              handlelength=1.3, handletextpad=0.4)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT_DIR, "fig_dark_market_collapse.png"))
    plt.close(fig)
    out["per_timestep_f1"] = dict(timesteps=[int(t) for t in ts], **per_ts)

    # ================================================ FIG: calibration
    print("[fig] 3/3 calibration composite (three-way split) ...", flush=True)
    tr = (timesteps <= STAT_TRAIN_MAX_T) & labeled
    ca = (timesteps > STAT_TRAIN_MAX_T) & (timesteps <= STAT_CALIB_MAX_T) & labeled
    th = (timesteps > STAT_CALIB_MAX_T) & (timesteps <= STAT_THRESH_MAX_T) & labeled
    te = (timesteps > STAT_THRESH_MAX_T) & labeled
    Xs2 = standardize_fit_on_train(block, tr)

    set_seed(0)
    st2 = StackedTreeEnsemble(seed=0, use_stacking=True)
    st2.fit(Xs2[tr], y[tr])
    st2.fit_calibration(Xs2[ca], y[ca])
    set_seed(0)
    fl2 = StackedTreeEnsemble(seed=0, use_stacking=False)
    fl2.fit(Xs2[tr], y[tr])

    P2 = fl2._base_probs(Xs2[te])
    probs2 = {
        "LightGBM": P2[:, 0], "Random Forest": P2[:, 1], "CatBoost": P2[:, 2],
        "ENS (flat avg.)": P2.mean(axis=1),
        "GSTE (uncal.)": st2.predict_proba(Xs2[te], calibrated=False),
        "GSTE + isotonic": st2.predict_proba(Xs2[te], calibrated=True),
    }
    yte = y[te]
    diag = {}
    for nm, p in probs2.items():
        diag[nm] = dict(brier=float(np.mean((p - yte) ** 2)),
                        ece=expected_calibration_error(yte, p),
                        tie_fraction=tie_fraction(p))
    out["calibration_diagnostics_full_block"] = diag

    fig, axes = plt.subplots(1, 3, figsize=(3.5, 1.55))
    ax = axes[0]
    ax.hist(probs2["GSTE (uncal.)"], bins=40, color=BLUE, alpha=.85,
            label="uncal.", zorder=3)
    ax.hist(probs2["GSTE + isotonic"], bins=40, color=ORANGE, alpha=.75,
            label="isotonic", zorder=3)
    ax.set_yscale("log"); _tidy(ax, axis="y")
    ax.set_xlabel("score", fontsize=5.8); ax.set_ylabel("count", fontsize=5.8)
    ax.legend(frameon=False, fontsize=5)
    ax.set_title("score dist.", loc="left", fontsize=6)

    ax = axes[1]
    nms = list(diag.keys())
    tf = [diag[n]["tie_fraction"] for n in nms]
    ax.barh(np.arange(len(nms))[::-1], tf, 0.65,
            color=[ORANGE if "isotonic" in n else BLUE for n in nms], zorder=3)
    ax.set_yticks(np.arange(len(nms))[::-1])
    ax.set_yticklabels([n.replace(" (flat avg.)", "").replace("Random Forest", "RF")
                        for n in nms], fontsize=5)
    _tidy(ax)
    ax.set_xlabel("tie fraction", fontsize=5.8)
    ax.set_title("tied scores", loc="left", fontsize=6)

    ax = axes[2]
    grid = np.linspace(0.01, 0.99, 99)
    pth = st2.predict_proba(Xs2[th], calibrated=True)
    ax.plot(grid, [f1_score(y[th], (pth >= g).astype(int), zero_division=0)
                   for g in grid], color=AQUA, lw=1.3, label="selection", zorder=3)
    ax.plot(grid, [f1_score(yte, (probs2["GSTE + isotonic"] >= g).astype(int),
                            zero_division=0) for g in grid],
            color=ORANGE, lw=1.3, label="test", zorder=3)
    _tidy(ax, axis="y")
    ax.set_xlabel("threshold", fontsize=5.8); ax.set_ylabel("F1", fontsize=5.8)
    ax.legend(frameon=False, fontsize=5)
    ax.set_title("F1 vs thresh.", loc="left", fontsize=6)
    fig.tight_layout(pad=0.25)
    fig.savefig(os.path.join(OUT_DIR, "fig_calibration_composite.png"))
    plt.close(fig)

    with open(os.path.join(OUT_DIR, "figure_numbers.json"), "w") as f:
        json.dump(out, f, indent=2, default=str)
    return out


def main():
    t0 = time.perf_counter()
    print("Loading Elliptic dataset...", flush=True)
    feats, labels, edges = load_elliptic()
    timesteps = feats["timestep"].to_numpy()
    A, _ = build_global_adjacency(feats.index.to_numpy(), edges)
    print(f"Loaded {len(feats)} nodes, {edges.shape[0]} edges.", flush=True)

    out = make_figures(feats, labels, A, timesteps)
    out["run_metadata"] = dict(total_wall_clock_s=time.perf_counter() - t0,
                               device=str(DEVICE), out_dir=OUT_DIR)
    dump_to_stdout(out)
    print(f"""

================================================================
 THREE PNG FILES WERE WRITTEN TO {OUT_DIR}:
   fig_feature_importance.png
   fig_dark_market_collapse.png
   fig_calibration_composite.png

 These are IMAGES -- unlike every other result in this project,
 they cannot be recovered from the cell output above. You must
 download the files themselves:
   Kaggle: click 'Save Version' (Quick Save), then open the
           finished version and download them from the Output tab.
   Colab:  the file browser on the left, or
           from google.colab import files
           for f in ['fig_feature_importance.png',
                     'fig_dark_market_collapse.png',
                     'fig_calibration_composite.png']:
               files.download('{OUT_DIR}/'+f)

 The numbers printed above (tie fractions, Brier, ECE, importance
 ranks) are what the paper text should quote -- send those too.
 Finished in {out['run_metadata']['total_wall_clock_s']/60:.1f} min.
================================================================""")


if __name__ == "__main__":
    main()
