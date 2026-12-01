"""Matched-n robustness check — Elliptic class-conditional drift
===============================================================

The class-conditional run gave this, each class measured against the same
training window:

                       pre-collapse   post-collapse   increase
    illicit (1158-col)     0.0733         0.1907        2.60x
    licit   (1158-col)     0.0607         0.0662        1.09x

A difference-in-differences of 2.39x: the feature space is near-stationary
while the illicit signature moves. That is concept shift, and it is the
explanation left standing after labels, prevalence and population-level
covariate shift were each ruled out.

One confound remains. illicit_post has n=169; illicit_pre_test has n=914.
MMD^2 is unbiased, so unequal n does not bias the estimate — but the
median-heuristic BANDWIDTH is set by the pooled sample, and that does
depend on n. This notebook matches n exactly: it holds the training side
fixed, subsamples the pre-collapse side to the post-collapse size, and
repeats 40 times, so the post value is read against a distribution built
at identical sample size.

If the illicit post value sits far above its matched-n pre-collapse
distribution while the licit one sits inside its own, the 2.6x-vs-1.09x
result is not a sample-size artefact.

Self-contained, and it skips the permutation tests you have already run,
so it is mostly dataset-loading time: a few minutes.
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




# ------------------------------- 5. class groups and blocks (no tests here)


#
#  The population-level test showed drift is present at every timestep
#  and only ~1.3x larger after t=43 -- too small, and too overlapping,
#  to explain F1 going from 0.89 to 0.00. So P(x) is not the story.
#  This cell tests the remaining candidate: P(x | illicit). If the
#  ILLICIT signature moves far more than the licit population does,
#  the collapse is new laundering patterns, not a shifted feature space.
# ===================================================================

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

# ------------------------------------------ 6. matched-n robustness check

N_DRAWS = 40
rng_mn = np.random.default_rng(12345)


def _mmd_only(Za, Zb):
    """point estimate at the median bandwidth, no permutation test"""
    P = np.concatenate([Za, Zb], 0)
    mu, sd = P.mean(0), P.std(0)
    sd[sd < 1e-8] = 1.0
    Z = np.concatenate([(Za - mu) / sd, (Zb - mu) / sd], 0).astype(np.float64)
    D = sq_dists(Z)
    med = np.median(D[np.triu_indices(D.shape[0], 1)]) or 1.0
    return mmd2_unbiased_from_K(np.exp(-D / med), Za.shape[0])


def _rows(BLOCK, idx):
    return BLOCK[np.array([pos[int(g)] for g in idx])]


for block_name, BLOCK in (("full1158", FULL_CC), ("raw165", RAW_CC)):
    print(f"\n=== matched-n check, {block_name} ===")
    for cls, train_key, pre_key, post_key in (
            ("illicit", "illicit_train", "illicit_pre_test", "illicit_post"),
            ("licit",   "licit_train",   "licit_pre_test",   "licit_post")):

        n_post = SUB[post_key].size
        Ztr = _rows(BLOCK, SUB[train_key])
        obs = _mmd_only(Ztr, _rows(BLOCK, SUB[post_key]))

        # pre-collapse side, repeatedly subsampled to exactly n_post
        pre_pool = SUB[pre_key]
        draws = np.array([
            _mmd_only(Ztr, _rows(BLOCK, rng_mn.choice(pre_pool, n_post,
                                                      replace=False)))
            for _ in range(N_DRAWS)])

        mn_, sd_ = draws.mean(), draws.std(ddof=1)
        above = int((draws >= obs).sum())
        print(f"  {cls:8s} n={n_post:5d}  post MMD2 = {obs:.6f}")
        print(f"           pre-collapse at the SAME n: mean {mn_:.6f} "
              f"sd {sd_:.6f}  range [{draws.min():.6f}, {draws.max():.6f}]")
        # MMD^2 is unbiased, so a null baseline can sit at or below zero.
        # A ratio is only meaningful when the baseline is clearly positive.
        if mn_ > max(3 * sd_, 1e-4):
            print(f"           post is {obs / mn_:.2f}x the matched pre mean, "
                  f"exceeded by {above}/{N_DRAWS} draws")
        else:
            print(f"           baseline indistinguishable from zero -- ratio not "
                  f"meaningful; difference = {obs - mn_:+.6f}, "
                  f"exceeded by {above}/{N_DRAWS} draws")

print("\nReading it: if the illicit post value sits far above its matched-n "
      "\npre-collapse distribution while the licit one sits inside its own, "
      "\nthe 2.6x-vs-1.09x result is not a sample-size artefact.")

# ------------------------------------------------- 7. save and download

summary = {}
for block_name, BLOCK in (("full1158", FULL_CC), ("raw165", RAW_CC)):
    for cls, tk, pk, sk in (
            ("illicit", "illicit_train", "illicit_pre_test", "illicit_post"),
            ("licit",   "licit_train",   "licit_pre_test",   "licit_post")):
        n_post = SUB[sk].size
        Ztr = _rows(BLOCK, SUB[tk])
        obs = _mmd_only(Ztr, _rows(BLOCK, SUB[sk]))
        r2 = np.random.default_rng(777)
        draws = np.array([_mmd_only(Ztr, _rows(BLOCK, r2.choice(SUB[pk], n_post,
                                                                replace=False)))
                          for _ in range(N_DRAWS)])
        summary[f"{block_name}|{cls}"] = {
            "n_matched": int(n_post),
            "post_mmd2": float(obs),
            "pre_matched_mean": float(draws.mean()),
            "pre_matched_sd": float(draws.std(ddof=1)),
            "pre_matched_min": float(draws.min()),
            "pre_matched_max": float(draws.max()),
            "ratio_post_over_pre": (float(obs / draws.mean())
                                    if draws.mean() > max(3 * draws.std(ddof=1), 1e-4)
                                    else None),
            "difference_post_minus_pre": float(obs - draws.mean()),
            "draws_at_or_above_post": int((draws >= obs).sum()),
            "n_draws": int(N_DRAWS),
        }

print("\n=== difference-in-differences at matched n ===")
for b in ("full1158", "raw165"):
    ri = summary[f"{b}|illicit"]["ratio_post_over_pre"]
    rl = summary[f"{b}|licit"]["ratio_post_over_pre"]
    if ri is not None and rl is not None and rl > 0:
        print(f"  {b:10s} illicit {ri:.2f}x   licit {rl:.2f}x   "
              f"difference-in-differences {ri/rl:.2f}x")
    else:
        print(f"  {b:10s} a baseline was indistinguishable from zero; compare the "
              f"absolute post values instead:")
        print(f"             illicit {summary[f'{b}|illicit']['post_mmd2']:.6f}   "
              f"licit {summary[f'{b}|licit']['post_mmd2']:.6f}")

print("\nCaveat for the write-up: the 40 draws all come from the SAME "
      "pre-collapse\npool, so they are correlated and their spread understates "
      "the variability of\na genuinely independent group. Read the ratio and the "
      "draws-above count;\ntreat the spread as indicative, not as a standard error.")

jp = os.path.join(OUT, "mmd_matchedn.json")
with open(jp, "w") as f:
    json.dump({"n_draws": N_DRAWS, "results": summary}, f, indent=2)
print(f"\nwrote {jp}")

try:
    from IPython.display import FileLink, display
    display(FileLink(jp))
    if not ON_KAGGLE:
        from google.colab import files as colab_files
        colab_files.download(jp)
except Exception as e:
    print(f"(download skipped: {type(e).__name__}: {e})")
