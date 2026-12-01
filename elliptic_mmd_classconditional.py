"""Class-conditional drift test — Elliptic Bitcoin
==================================================

Follow-up to the population-level MMD test. That run showed the feature
distribution P(x) differs significantly from the training window at EVERY
test timestep, and only ~1.3x more after t=43 than before it — too small
and too overlapping to explain F1 falling from 0.89 to 0.00. So a shift in
the overall feature space is not the cause of the collapse.

This notebook tests the remaining candidate: P(x | illicit). If the illicit
class's signature moved far more than the licit population's did, the
collapse is new laundering patterns that the old decision boundary cannot
see — concept shift, not covariate shift.

Four comparisons, on both feature blocks:

  illicit_train -> illicit_post      did the illicit signature move?
  licit_train   -> licit_post        control: did the population move?
  illicit_train -> illicit_pre_test  control: had it already moved?
  licit_train   -> licit_pre_test    control

Run at 2,000 permutations — only eight tests, so there is no permutation
floor problem of the kind that made the previous run's Holm column
uninformative.

Self-contained: runs from a fresh kernel. Roughly 10-15 min on Kaggle,
most of it the dataset download on first use.
"""

import os
import subprocess
import sys
import json
import glob
import time


# --------------------------------------------------------------- 0. setup


OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "/content"
if not os.path.isdir(OUT):
    OUT = os.getcwd()
ON_KAGGLE = os.path.isdir("/kaggle/working")


def _probe_pyg():
    """Import torch_geometric in a CLEAN process, so a poisoned kernel
    (half-initialised module left behind by a failed import) cannot make a
    working install look broken."""
    r = subprocess.run(
        [sys.executable, "-c",
         "import torch_geometric as g; print(g.__version__)"],
        capture_output=True, text=True)
    return r.returncode == 0, (r.stdout or r.stderr).strip()


def ensure_pyg():
    ok, msg = _probe_pyg()
    if not ok:
        print("torch_geometric not importable; installing ...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                        "torch_geometric"], check=True)
        ok, msg = _probe_pyg()
        if not ok:
            raise SystemExit(
                "torch_geometric still fails to import in a clean process:\n"
                + msg + "\n\nRestart the kernel and run this cell again.")
    try:
        import torch_geometric  # noqa: F401
    except Exception as e:                       # poisoned long-lived kernel
        raise SystemExit(
            f"torch_geometric imports in a clean process but not in this "
            f"kernel ({type(e).__name__}: {e}).\n"
            "Restart the kernel (Run > Restart session) and re-run this cell.")
    print("torch_geometric", msg)


ensure_pyg()

import numpy as np                                                  # noqa: E402
import pandas as pd                                                 # noqa: E402
import scipy.sparse as sp                                           # noqa: E402
from scipy.stats import spearmanr                                   # noqa: E402
from torch_geometric.datasets import EllipticBitcoinDataset         # noqa: E402

RNG = np.random.default_rng(0)

# Per-timestep illicit F1 of GSTE + isotonic, from the paper's own run
# (results_final.json -> timestep43_diagnostics). Used only for the
# MMD-vs-performance correlation.
F1_BY_T = {
    35: 0.977654, 36: 0.885714, 37: 0.794118, 38: 0.947867, 39: 0.942675,
    40: 0.791444, 41: 0.955357, 42: 0.890951, 43: 0.000000, 44: 0.064516,
    45: 0.000000, 46: 0.333333, 47: 0.000000, 48: 0.000000, 49: 0.033898,
}

TRAIN_MAX_T = 34          # training window is t <= 34, as in the paper
N_SAMPLE = 1500           # subsample size per side (MMD is O(n^2))
N_PERM = 200              # permutations for the p-value
SELF_LOOPS = True         # \hat A = \tilde D^-1/2 (A + I) \tilde D^-1/2


# ----------------------------------------------------- 1. load the dataset


t0 = time.time()
ds = EllipticBitcoinDataset(root=os.path.join(OUT, "elliptic_pyg"))
data = ds[0]
X_raw = data.x.numpy().astype(np.float32)
y = data.y.numpy()
edge_index = data.edge_index.numpy()
n_nodes = X_raw.shape[0]
print(f"nodes {n_nodes}  features {X_raw.shape[1]}  "
      f"edges {edge_index.shape[1]}  ({time.time()-t0:.0f}s)")
print("class counts:", dict(zip(*np.unique(y, return_counts=True))))


def get_timesteps():
    """PyG drops the time-step column from `x`. Recover it: first from the
    Data object if a version happens to carry it, otherwise from the raw
    features CSV, whose row order IS the node index order."""
    for attr in ("time_step", "t", "ts", "time"):
        v = getattr(data, attr, None)
        if v is not None:
            arr = np.asarray(v).reshape(-1).astype(int)
            if arr.shape[0] == n_nodes:
                print(f"timesteps from data.{attr}")
                return arr
    cands = [p for p in glob.glob(os.path.join(ds.raw_dir, "*"))
             if "features" in os.path.basename(p).lower()]
    if not cands:
        raise SystemExit(f"no raw features file under {ds.raw_dir}: "
                         f"{os.listdir(ds.raw_dir)}")
    path = sorted(cands)[0]
    df = pd.read_csv(path, header=None, usecols=[0, 1])
    arr = df.iloc[:, 1].to_numpy().astype(int)
    if arr.shape[0] != n_nodes:
        raise SystemExit(f"raw file has {arr.shape[0]} rows but the graph has "
                         f"{n_nodes} nodes; row alignment is not safe.")
    print(f"timesteps from {os.path.basename(path)}")
    return arr


ts = get_timesteps()
test_steps = sorted(int(t) for t in np.unique(ts) if t > TRAIN_MAX_T)
print(f"train window t<={TRAIN_MAX_T}: {(ts <= TRAIN_MAX_T).sum()} nodes; "
      f"test steps {test_steps[0]}..{test_steps[-1]}")


# ------------------------------------------- 2. graph operators (scipy)


src, dst = edge_index[0], edge_index[1]
A = sp.coo_matrix((np.ones(src.size, np.float32), (src, dst)),
                  shape=(n_nodes, n_nodes)).tocsr()
A = A + A.T                      # Elliptic edges are directed; symmetrise
A.data[:] = 1.0                  # binary
A.setdiag(0)
A.eliminate_zeros()

deg = np.asarray(A.sum(1)).ravel().astype(np.float32)

A_sl = (A + sp.eye(n_nodes, dtype=np.float32, format="csr")) if SELF_LOOPS else A
d_sl = np.asarray(A_sl.sum(1)).ravel().astype(np.float32)
d_inv_sqrt = np.divide(1.0, np.sqrt(d_sl), out=np.zeros_like(d_sl),
                       where=d_sl > 0)
S = sp.diags(d_inv_sqrt) @ A_sl @ sp.diags(d_inv_sqrt)   # symmetric-normalised
S = S.tocsr().astype(np.float32)

d_inv = np.divide(1.0, deg, out=np.zeros_like(deg), where=deg > 0)
R = (sp.diags(d_inv) @ A).tocsr().astype(np.float32)     # row-stochastic


def pagerank(R_rowstoch, degrees, alpha=0.85, iters=60, tol=1e-10):
    n = R_rowstoch.shape[0]
    pr = np.full(n, 1.0 / n, dtype=np.float64)
    dangling = degrees == 0
    Rt = R_rowstoch.T.tocsr().astype(np.float64)
    for _ in range(iters):
        leaked = pr[dangling].sum()
        nxt = alpha * (Rt @ pr + leaked / n) + (1 - alpha) / n
        if np.abs(nxt - pr).sum() < tol:
            pr = nxt
            break
        pr = nxt
    return pr.astype(np.float32)


print("computing pagerank ...")
pr = pagerank(R, deg)


# ---------------------------------------------- 3. feature block builder

def build_blocks():
    """Return (raw165, full1158) feature matrices for the sampled nodes only.

    Propagation runs over all nodes (it must), but only sampled rows are
    retained, which keeps peak memory near 300 MB rather than ~1 GB.
    """
    print("building feature blocks ...")
    t = time.time()
    raw = X_raw[take]

    parts = [raw]                                   # X
    X1 = (S @ X_raw).astype(np.float32)
    parts.append(X1[take])                          # X1
    X2 = (S @ X1).astype(np.float32)
    del X1
    parts.append(X2[take])                          # X2
    X3 = (S @ X2).astype(np.float32)
    del X2
    parts.append(X3[take])                          # X3
    del X3
    parts.append(raw - parts[1])                    # Xh = X - X1 (high-pass)

    nbr_mean = (R @ X_raw).astype(np.float32)
    nbr_sq = (R @ (X_raw * X_raw)).astype(np.float32)
    nbr_std = np.sqrt(np.maximum(nbr_sq - nbr_mean * nbr_mean, 0.0,
                                 dtype=np.float32))
    parts.append(nbr_mean[take])
    parts.append(nbr_std[take])
    del nbr_mean, nbr_sq, nbr_std

    scalars = np.stack([deg[take], np.log1p(deg[take]), pr[take]], 1)
    full = np.concatenate(parts + [scalars], 1).astype(np.float32)
    print(f"  raw {raw.shape}  full {full.shape}  ({time.time()-t:.0f}s)")
    return raw, full



# --------------------------------------------------- 4. the MMD machinery



def mmd2_unbiased_from_K(K, n):
    """Unbiased MMD^2 estimator from a pooled kernel matrix, first n rows
    being sample X and the rest sample Y."""
    m = K.shape[0] - n
    Kxx, Kyy, Kxy = K[:n, :n], K[n:, n:], K[:n, n:]
    sx = (Kxx.sum() - np.trace(Kxx)) / (n * (n - 1))
    sy = (Kyy.sum() - np.trace(Kyy)) / (m * (m - 1))
    return float(sx + sy - 2.0 * Kxy.mean())


def sq_dists(Z):
    sq = np.einsum("ij,ij->i", Z, Z)
    D = sq[:, None] + sq[None, :] - 2.0 * (Z @ Z.T)
    np.maximum(D, 0.0, out=D)
    return D


def mmd_test(Zx, Zy, n_perm=N_PERM, rng=None):
    """RBF-kernel MMD with a permutation test at the median-heuristic
    bandwidth, plus the statistic at 0.5x and 2x that bandwidth."""
    rng = rng or np.random.default_rng(0)
    n, m = Zx.shape[0], Zy.shape[0]
    Z = np.concatenate([Zx, Zy], 0).astype(np.float64)
    D = sq_dists(Z)

    iu = np.triu_indices(D.shape[0], 1)
    med = np.median(D[iu])
    if med <= 0:
        med = 1.0
    out = {"n_train": int(n), "n_test": int(m),
           "median_sq_dist": float(med)}

    for tag, scale in (("half", 0.5), ("median", 1.0), ("double", 2.0)):
        K = np.exp(-D / (scale * med))
        out[f"mmd2_{tag}"] = mmd2_unbiased_from_K(K, n)
        if tag == "median":
            obs = out[f"mmd2_{tag}"]
            total = n + m
            count = 0
            for _ in range(n_perm):
                p = rng.permutation(total)
                Kp = K[np.ix_(p, p)]
                if mmd2_unbiased_from_K(Kp, n) >= obs:
                    count += 1
            # (count + 1)/(n_perm + 1): never reports p = 0
            out["p_perm"] = (count + 1) / (n_perm + 1)
            out["n_perm"] = n_perm
    return out


def holm(pvals):
    """Holm-Bonferroni adjusted p-values, order preserved."""
    p = np.asarray(pvals, float)
    k = p.size
    order = np.argsort(p)
    adj = np.empty(k)
    running = 0.0
    for i, idx in enumerate(order):
        running = max(running, (k - i) * p[idx])
        adj[idx] = min(running, 1.0)
    return adj



# ------------------------------------------- 5. class-conditional drift
#
#  The population-level test showed drift is present at every timestep
#  and only ~1.3x larger after t=43 -- too small, and too overlapping,
#  to explain F1 going from 0.89 to 0.00. So P(x) is not the story.
#  This cell tests the remaining candidate: P(x | illicit). If the
#  ILLICIT signature moves far more than the licit population does,
#  the collapse is new laundering patterns, not a shifted feature space.
# ===================================================================

N_PERM_CC = 2000          # only ~8 tests here, so no permutation floor
COLLAPSE_T = 43

ill = np.flatnonzero(y == 1)
lic = np.flatnonzero(y == 0)


def _grp(idx, lo, hi):
    """nodes of this class with lo <= t <= hi"""
    return idx[(ts[idx] >= lo) & (ts[idx] <= hi)]


GROUPS = {
    "illicit_train":    _grp(ill, 0, TRAIN_MAX_T),
    "illicit_pre_test": _grp(ill, TRAIN_MAX_T + 1, COLLAPSE_T - 1),
    "illicit_post":     _grp(ill, COLLAPSE_T, 49),
    "licit_train":      _grp(lic, 0, TRAIN_MAX_T),
    "licit_pre_test":   _grp(lic, TRAIN_MAX_T + 1, COLLAPSE_T - 1),
    "licit_post":       _grp(lic, COLLAPSE_T, 49),
}
print("group sizes (before subsampling):")
for k, v in GROUPS.items():
    print(f"  {k:18s} {v.size:6d}")

SUB = {}
for k, v in GROUPS.items():
    SUB[k] = (RNG.choice(v, min(N_SAMPLE, v.size), replace=False)
              if v.size > 0 else v)

# rebuild the blocks over exactly these nodes (build_blocks reads `take`)
take = np.unique(np.concatenate([v for v in SUB.values() if v.size]))
pos = {int(g): i for i, g in enumerate(take)}
RAW_CC, FULL_CC = build_blocks()

PAIRS = [
    ("illicit_train", "illicit_post",     "ILLICIT signature moved?"),
    ("licit_train",   "licit_post",       "  licit control"),
    ("illicit_train", "illicit_pre_test", "  illicit, before collapse"),
    ("licit_train",   "licit_pre_test",   "  licit, before collapse"),
]

cc = {}
for block_name, BLOCK in (("full1158", FULL_CC), ("raw165", RAW_CC)):
    print(f"\n=== class-conditional MMD, {block_name} "
          f"(N_PERM={N_PERM_CC}) ===")
    print(f"{'comparison':44s} {'n_a':>5} {'n_b':>5} {'MMD2':>10} {'p':>9}")
    for a, b, label in PAIRS:
        ia, ib = SUB[a], SUB[b]
        if ia.size < 30 or ib.size < 30:
            print(f"{label:44s} {ia.size:>5} {ib.size:>5}   too few nodes")
            continue
        Za = BLOCK[np.array([pos[int(g)] for g in ia])]
        Zb = BLOCK[np.array([pos[int(g)] for g in ib])]
        # POOLED standardisation: identical under every permutation, so the
        # permutation null is exact. Standardising on the train side alone
        # leaves the test side off-centre by sampling noise, which the
        # permutations destroy -- that biases p downward.
        mu = np.concatenate([Za, Zb], 0).mean(0)
        sd = np.concatenate([Za, Zb], 0).std(0)
        sd[sd < 1e-8] = 1.0
        r = mmd_test((Za - mu) / sd, (Zb - mu) / sd,
                     n_perm=N_PERM_CC,
                     rng=np.random.default_rng(abs(hash(a + b)) % 2**31))
        cc[f"{block_name}|{a}->{b}"] = r
        print(f"{label:44s} {ia.size:>5} {ib.size:>5} "
              f"{r['mmd2_median']:>10.6f} {r['p_perm']:>9.5f}")

    k_ill = f"{block_name}|illicit_train->illicit_post"
    k_lic = f"{block_name}|licit_train->licit_post"
    if k_ill in cc and k_lic in cc:
        ri, pi = cc[k_ill]["mmd2_median"], cc[k_ill]["p_perm"]
        rl, pl = cc[k_lic]["mmd2_median"], cc[k_lic]["p_perm"]
        # MMD^2 is unbiased, so a true null can land slightly below zero.
        # Never divide by it; read the two tests instead.
        print(f"\n  illicit : MMD2 = {ri:+.6f}  p = {pi:.5f}")
        print(f"  licit   : MMD2 = {rl:+.6f}  p = {pl:.5f}")
        print(f"  difference (illicit - licit) = {ri - rl:+.6f}")
        A = 0.05
        if pi < A and pl >= A:
            print("  -> the illicit signature moved; the licit population did not.")
            print("     That is concept shift: the feature space is intact, what")
            print("     changed is what illicit activity looks like inside it.")
        elif pi < A and pl < A:
            if rl > 1e-6:
                print(f"  -> both moved; illicit is {ri/rl:.2f}x the licit shift.")
            else:
                print("  -> both significant, licit effect too small to form a ratio.")
            print("     Class-specific only if the illicit shift is much larger.")
        elif pi >= A:
            print("  -> no detectable shift in the illicit signature.")
            print("     Concept shift is NOT supported; the collapse stays open.")

with open(os.path.join(OUT, "mmd_classconditional.json"), "w") as f:
    json.dump({"group_sizes": {k: int(v.size) for k, v in GROUPS.items()},
               "n_perm": N_PERM_CC, "results": cc}, f, indent=2)
print(f"\nwrote {os.path.join(OUT, 'mmd_classconditional.json')}")

# ------------------------------------------------------------- 6. figure

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BLUE, ORANGE = "#74A8E2", "#EC8F60"
    INK, MUTED, GRID, EDGE = "#1a1a19", "#5c5b55", "#deddd8", "#4a4a46"
    plt.rcParams.update({
        "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
        "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
        "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "figure.dpi": 300, "savefig.dpi": 300,
    })

    labels = ["pre-collapse\n(t 35-42)", "post-collapse\n(t 43-49)"]
    ill = [cc.get(f"full1158|illicit_train->illicit_pre_test", {}).get("mmd2_median"),
           cc.get(f"full1158|illicit_train->illicit_post", {}).get("mmd2_median")]
    lic = [cc.get(f"full1158|licit_train->licit_pre_test", {}).get("mmd2_median"),
           cc.get(f"full1158|licit_train->licit_post", {}).get("mmd2_median")]

    if all(v is not None for v in ill + lic):
        fig, ax = plt.subplots(figsize=(3.4, 1.7))
        x = np.arange(2); w = 0.38
        bar = dict(edgecolor=EDGE, linewidth=0.45, zorder=3)
        ax.bar(x - w/2 - .01, ill, w, color=ORANGE, label="illicit nodes", **bar)
        ax.bar(x + w/2 + .01, lic, w, color=BLUE, label="licit nodes", **bar)
        for xi, v in zip(x - w/2 - .01, ill):
            ax.text(xi, v, f"{v:.3f}", ha="center", va="bottom", fontsize=5.6)
        for xi, v in zip(x + w/2 + .01, lic):
            ax.text(xi, v, f"{v:.3f}", ha="center", va="bottom", fontsize=5.6)
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=6.2)
        ax.set_ylabel("MMD$^2$ vs training window")
        ax.set_ylim(0, max(ill + lic) * 1.30)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(axis="y", color=GRID, lw=0.5, zorder=0); ax.set_axisbelow(True)
        ax.legend(frameon=False, ncol=2, loc="upper center", fontsize=6,
                  columnspacing=1.2, handlelength=1.1)
        ax.set_title("Class-conditional drift against the training window",
                     loc="left", fontsize=6.8, pad=10)
        fig.tight_layout(pad=0.3)
        figpath = os.path.join(OUT, "fig_mmd_classconditional.png")
        fig.savefig(figpath); plt.close(fig)
        print(f"wrote {figpath}")
    else:
        print("(figure skipped: some comparisons had too few nodes)")
except Exception as e:
    print(f"(figure skipped: {type(e).__name__}: {e})")

# ----------------------------------------------------------- 7. download

try:
    import zipfile
    from IPython.display import Image as IPImage, display, FileLink

    jp = os.path.join(OUT, "mmd_classconditional.json")
    fp = os.path.join(OUT, "fig_mmd_classconditional.png")
    files = [p for p in (jp, fp) if os.path.isfile(p)]
    zp = os.path.join(OUT, "mmd_classconditional_outputs.zip")
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, arcname=os.path.basename(p))
    print(f"\nbundled -> {zp} ({os.path.getsize(zp)/1024:.0f} KB)")
    display(FileLink(zp))
    if os.path.isfile(fp):
        display(IPImage(filename=fp))
    if ON_KAGGLE:
        print("\nKAGGLE: right-click the image to save it, or use Save Version\n"
              "and take the files from the Output tab.")
    else:
        from google.colab import files as colab_files
        for p in files:
            colab_files.download(p)
except Exception as e:
    print(f"(download cell skipped: {type(e).__name__}: {e})")
