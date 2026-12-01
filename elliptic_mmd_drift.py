"""
Kernel two-sample (MMD) drift test for the Elliptic Bitcoin dataset.
=====================================================================

Replaces the paper's first-moment drift proxy (mean |raw feature|) with a
proper distributional two-sample test, per test timestep against the
training window.

What it computes, for each timestep t = 35..49:

  * unbiased MMD^2 with an RBF kernel, training window (t <= 34) vs t
  * a permutation p-value for that MMD^2 (label-free; the null is
    "same distribution"), Holm-corrected across the 15 timesteps
  * the same statistic at 0.5x, 1x and 2x the median-heuristic
    bandwidth, so bandwidth sensitivity is disclosed rather than hidden
  * Spearman rho between MMD^2 and your measured per-timestep F1

...on four configurations: {raw 165 columns, full 1,158-column spectral
block} x {all nodes, labeled nodes only}.

Nothing here is pre-filled with an expected answer. Run it and read the
output. If MMD is flat through t=43, the paper's covariate-shift reading
is wrong and should be dropped; if it tracks the collapse, the reading is
supported by the right instrument and the Limitations caveat can go.

Runtime: roughly 15-30 min on a Kaggle T4 (the GPU is not used; this is
CPU/BLAS work). Download of the dataset is a few minutes on first run.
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

# -------------------------------- 3. sample node indices, then build blocks

labeled_mask = np.isin(y, [0, 1])
NODE_SETS = {
    "all": np.ones(n_nodes, bool),
    "labeled": labeled_mask,
}


def sample_indices(mask):
    """Training-window sample plus one sample per test timestep."""
    out = {}
    tr = np.flatnonzero(mask & (ts <= TRAIN_MAX_T))
    out["train"] = RNG.choice(tr, min(N_SAMPLE, tr.size), replace=False)
    for t in test_steps:
        pool = np.flatnonzero(mask & (ts == t))
        if pool.size >= 50:                       # too few -> MMD meaningless
            out[t] = RNG.choice(pool, min(N_SAMPLE, pool.size), replace=False)
        else:
            out[t] = pool                          # keep, but flag n below
    return out


SAMPLES = {name: sample_indices(m) for name, m in NODE_SETS.items()}
take = np.unique(np.concatenate(
    [v for s in SAMPLES.values() for v in s.values()]))
pos = {int(g): i for i, g in enumerate(take)}      # global index -> row in block
print(f"distinct sampled nodes: {take.size}")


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


RAW_BLOCK, FULL_BLOCK = build_blocks()
assert FULL_BLOCK.shape[1] == 7 * X_raw.shape[1] + 3, FULL_BLOCK.shape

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


# ------------------------------------------------------------- 5. run it

CONFIGS = [
    ("full1158", "labeled", FULL_BLOCK),   # the measurement the paper promises
    ("full1158", "all",     FULL_BLOCK),
    ("raw165",   "labeled", RAW_BLOCK),
    ("raw165",   "all",     RAW_BLOCK),
]

results = {}
for block_name, set_name, BLOCK in CONFIGS:
    key = f"{block_name}|{set_name}"
    samp = SAMPLES[set_name]
    tr_rows = np.array([pos[int(g)] for g in samp["train"]])
    Ztr = BLOCK[tr_rows]

    # z-score with TRAINING-window statistics only
    mu = Ztr.mean(0)
    sd = Ztr.std(0)
    sd[sd < 1e-8] = 1.0
    Ztr_s = (Ztr - mu) / sd

    print(f"\n=== {key}  (train n={Ztr.shape[0]}, d={BLOCK.shape[1]}) ===")
    print(f"{'t':>4} {'n':>6} {'MMD2(med)':>12} {'p_perm':>8} "
          f"{'MMD2(0.5x)':>12} {'MMD2(2x)':>12}")
    rows = []
    for t in test_steps:
        idx = samp[t]
        if idx.size < 50:
            print(f"{t:>4} {idx.size:>6}   skipped (too few nodes)")
            rows.append({"timestep": t, "n_test": int(idx.size),
                         "skipped": True})
            continue
        Zt = (BLOCK[np.array([pos[int(g)] for g in idx])] - mu) / sd
        r = mmd_test(Ztr_s, Zt, rng=np.random.default_rng(1000 + t))
        r["timestep"] = t
        r["skipped"] = False
        rows.append(r)
        print(f"{t:>4} {r['n_test']:>6} {r['mmd2_median']:>12.6f} "
              f"{r['p_perm']:>8.4f} {r['mmd2_half']:>12.6f} "
              f"{r['mmd2_double']:>12.6f}")

    live = [r for r in rows if not r["skipped"]]
    if live:
        adj = holm([r["p_perm"] for r in live])
        for r, a in zip(live, adj):
            r["p_holm"] = float(a)
        mm = np.array([r["mmd2_median"] for r in live])
        f1 = np.array([F1_BY_T[r["timestep"]] for r in live])
        rho, prho = spearmanr(mm, f1)
        pre = np.array([r["timestep"] < 43 for r in live])
        summary = {
            "spearman_rho_mmd_vs_f1": float(rho),
            "spearman_p": float(prho),
            "mean_mmd2_pre_t43": float(mm[pre].mean()) if pre.any() else None,
            "mean_mmd2_post_t43": float(mm[~pre].mean()) if (~pre).any() else None,
            "max_mmd2_pre_t43": float(mm[pre].max()) if pre.any() else None,
            "min_mmd2_post_t43": float(mm[~pre].min()) if (~pre).any() else None,
            "n_significant_holm_05": int(sum(r["p_holm"] < 0.05 for r in live)),
            "n_tested": len(live),
        }
        print(f"  Spearman(MMD2, F1) rho={rho:+.4f}  p={prho:.4g}")
        print(f"  mean MMD2  t<43: {summary['mean_mmd2_pre_t43']:.6f}   "
              f"t>=43: {summary['mean_mmd2_post_t43']:.6f}")
        print(f"  separation: max(pre)={summary['max_mmd2_pre_t43']:.6f} vs "
              f"min(post)={summary['min_mmd2_post_t43']:.6f}  "
              f"({'disjoint' if summary['min_mmd2_post_t43'] > summary['max_mmd2_pre_t43'] else 'overlapping'})")
        print(f"  Holm p<0.05 in {summary['n_significant_holm_05']}"
              f"/{summary['n_tested']} timesteps")
    else:
        summary = {}

    results[key] = {"rows": rows, "summary": summary,
                    "block": block_name, "node_set": set_name,
                    "n_features": int(BLOCK.shape[1])}

meta = {
    "train_max_t": TRAIN_MAX_T, "n_sample": N_SAMPLE, "n_perm": N_PERM,
    "self_loops": SELF_LOOPS, "kernel": "rbf",
    "bandwidth": "median heuristic on pooled squared distances",
    "estimator": "unbiased MMD^2 (Gretton et al. 2012)",
    "standardisation": "z-score using training-window mean/std",
    "f1_source": "GSTE+isotonic per-timestep F1 from results_final.json",
    "n_nodes": int(n_nodes), "n_edges": int(edge_index.shape[1]),
}
path = os.path.join(OUT, "mmd_drift_results.json")
with open(path, "w") as f:
    json.dump({"meta": meta, "results": results}, f, indent=2)
print(f"\nwrote {path}")

# ------------------------------------------------------------- 6. figure

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BLUE, ORANGE, VIOLET = "#74A8E2", "#EC8F60", "#A78FE0"
    INK, MUTED, GRID, EDGE = "#1a1a19", "#5c5b55", "#deddd8", "#4a4a46"
    plt.rcParams.update({
        "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
        "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
        "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "figure.dpi": 300, "savefig.dpi": 300,
    })

    key = "full1158|labeled"
    live = [r for r in results[key]["rows"] if not r["skipped"]]
    tt = [r["timestep"] for r in live]
    mm = [r["mmd2_median"] for r in live]
    ff = [F1_BY_T[t] for t in tt]

    fig, ax = plt.subplots(figsize=(3.4, 1.7))
    ax.plot(tt, mm, marker="o", ms=3, lw=1.5, color=VIOLET,
            markeredgecolor=EDGE, markeredgewidth=0.4, zorder=3,
            label="MMD$^2$ vs train window")
    ax.axvspan(42.5, max(tt) + 0.5, color="#f0efec", zorder=0)
    ax.axvline(43, color=MUTED, ls="--", lw=1.0)
    ax.set_xlabel("Timestep (test period)")
    ax.set_ylabel("MMD$^2$ (1,158-col)", color=VIOLET)
    for s in ("top",):
        ax.spines[s].set_visible(False)
    ax.grid(alpha=.3, lw=.5, color=GRID)
    ax.set_axisbelow(True)

    ax2 = ax.twinx()
    ax2.plot(tt, ff, marker="s", ms=3, lw=1.2, color=BLUE,
             markeredgecolor=EDGE, markeredgewidth=0.4, zorder=3,
             label="GSTE+iso F1")
    ax2.set_ylabel("illicit F1", color=BLUE)
    ax2.spines["top"].set_visible(False)

    rho = results[key]["summary"].get("spearman_rho_mmd_vs_f1")
    if rho is not None:
        ax.set_title(f"Kernel drift vs performance "
                     f"(Spearman $\\rho$ = {rho:+.3f})",
                     loc="left", fontsize=6.8)
    fig.tight_layout(pad=0.3)
    figpath = os.path.join(OUT, "fig_mmd_drift.png")
    fig.savefig(figpath)
    plt.close(fig)
    print(f"wrote {figpath}")
except Exception as e:
    print(f"(figure skipped: {type(e).__name__}: {e})")

# ----------------------------------------------------------- 7. download

try:
    import zipfile
    from IPython.display import Image as IPImage, display, FileLink

    files = [p for p in (path, os.path.join(OUT, "fig_mmd_drift.png"))
             if os.path.isfile(p)]
    zp = os.path.join(OUT, "mmd_drift_outputs.zip")
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, arcname=os.path.basename(p))
    print(f"\nbundled -> {zp} ({os.path.getsize(zp)/1024:.0f} KB)")
    display(FileLink(zp))
    fp = os.path.join(OUT, "fig_mmd_drift.png")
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
