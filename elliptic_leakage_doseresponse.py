"""
Does a random split leak? A direct, interventional test.
========================================================

The paper argues that random splitting inflates F1 because train and test
rows are drawn from the same campaigns, so a time-specific signature can
be memorised rather than generalised. That is an inference. This measures
it.

The intervention: control how much of each TEST timestep's labelled data
leaks into training, and watch what performance on the remaining rows of
that same timestep does.

  Design A -- dose-response.
      For p in a grid, training = all labelled rows with t <= 34, plus a
      fraction p of the labelled rows of EVERY test timestep. Evaluate on
      the (1-p) rows left behind. p = 0 is the chronological split; p near
      0.64 is the composition of the paper's random split (29,894 of
      46,564 labelled nodes fall in t <= 34).
      If leakage is the mechanism, F1 rises monotonically with p.

  Design B -- paired, within-timestep.
      One model, but the leak fraction VARIES by timestep: half get p_hi,
      half get p_lo. Then the assignment is swapped and refit, so every
      timestep is measured at both doses. Comparing a timestep against
      itself removes the fact that timesteps differ in difficulty.
      This is the sentence tested literally: does a given timestep's test
      performance rise with how much of that timestep was in training?

THE CONFOUND, and the control. As p rises the training set also gets
BIGGER, and more data helps on its own. So every configuration is run two
ways:
      GROW  -- training set grows with p (leakage + extra volume)
      FIXED -- total training size held constant by dropping an equal
               number of t <= 34 rows (leakage only)
Only the FIXED arm isolates leakage. If FIXED is flat and GROW rises, the
effect is volume and the paper's claim is wrong.

Instrument: a single LightGBM at a fixed 0.5 threshold, not the full
stacked and calibrated ensemble. The claim under test is about data, not
about the model, and one learner keeps this to a few minutes. Absolute
values are therefore not comparable to the paper's tables; the shape of
the curve and the size of the p=0 to p=0.64 gap are what matter.

Runtime: roughly 10-20 min on Kaggle, most of it the dataset download.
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


def _probe(mod):
    r = subprocess.run([sys.executable, "-c", f"import {mod}"],
                       capture_output=True, text=True)
    return r.returncode == 0, (r.stdout or r.stderr).strip()


def ensure(mod, pipname=None):
    ok, msg = _probe(mod)
    if not ok:
        print(f"installing {pipname or mod} ...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                        pipname or mod], check=True)
        ok, msg = _probe(mod)
        if not ok:
            raise SystemExit(f"{mod} still fails to import:\n{msg}\n\n"
                             "Restart the kernel and run this cell again.")
    try:
        __import__(mod)
    except Exception as e:
        raise SystemExit(
            f"{mod} imports in a clean process but not in this kernel "
            f"({type(e).__name__}: {e}). Restart the kernel and re-run.")


ensure("torch_geometric")
ensure("lightgbm")

import numpy as np                                                  # noqa: E402
import pandas as pd                                                 # noqa: E402
import scipy.sparse as sp                                           # noqa: E402
from scipy.stats import spearmanr, wilcoxon, linregress             # noqa: E402
from sklearn.metrics import f1_score, roc_auc_score                 # noqa: E402
import lightgbm as lgb                                              # noqa: E402
from torch_geometric.datasets import EllipticBitcoinDataset         # noqa: E402

TRAIN_MAX_T = 34
COLLAPSE_T = 43
P_GRID = [0.0, 0.1, 0.2, 0.4, 0.64, 0.8]   # 0.64 = the random split's share
SEEDS = [0, 1, 2]
P_LO, P_HI = 0.05, 0.70                    # Design B doses
SELF_LOOPS = True
USE_SPECTRAL = True        # False -> raw 165 columns, roughly 4x faster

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


def get_timesteps():
    for attr in ("time_step", "t", "ts", "time"):
        v = getattr(data, attr, None)
        if v is not None:
            arr = np.asarray(v).reshape(-1).astype(int)
            if arr.shape[0] == n_nodes:
                return arr
    cands = [p for p in glob.glob(os.path.join(ds.raw_dir, "*"))
             if "features" in os.path.basename(p).lower()]
    if not cands:
        raise SystemExit(f"no raw features file under {ds.raw_dir}")
    df = pd.read_csv(sorted(cands)[0], header=None, usecols=[0, 1])
    arr = df.iloc[:, 1].to_numpy().astype(int)
    if arr.shape[0] != n_nodes:
        raise SystemExit("raw file rows != graph nodes; alignment unsafe")
    return arr


ts = get_timesteps()
labeled = np.flatnonzero(np.isin(y, [0, 1]))
test_steps = sorted(int(t) for t in np.unique(ts[labeled]) if t > TRAIN_MAX_T)
n_pre = int((ts[labeled] <= TRAIN_MAX_T).sum())
print(f"labelled {labeled.size}  of which t<=34: {n_pre} "
      f"({n_pre/labeled.size:.3f} -- the random split's train share)")

# ------------------------------------------- 2. graph operators (scipy)

src, dst = edge_index[0], edge_index[1]
A = sp.coo_matrix((np.ones(src.size, np.float32), (src, dst)),
                  shape=(n_nodes, n_nodes)).tocsr()
A = A + A.T
A.data[:] = 1.0
A.setdiag(0)
A.eliminate_zeros()
deg = np.asarray(A.sum(1)).ravel().astype(np.float32)
A_sl = (A + sp.eye(n_nodes, dtype=np.float32, format="csr")) if SELF_LOOPS else A
d_sl = np.asarray(A_sl.sum(1)).ravel().astype(np.float32)
dis = np.divide(1.0, np.sqrt(d_sl), out=np.zeros_like(d_sl), where=d_sl > 0)
S = (sp.diags(dis) @ A_sl @ sp.diags(dis)).tocsr().astype(np.float32)
dinv = np.divide(1.0, deg, out=np.zeros_like(deg), where=deg > 0)
R = (sp.diags(dinv) @ A).tocsr().astype(np.float32)


def pagerank(Rrs, degrees, alpha=0.85, iters=60, tol=1e-10):
    n = Rrs.shape[0]
    pr = np.full(n, 1.0 / n, dtype=np.float64)
    dangling = degrees == 0
    Rt = Rrs.T.tocsr().astype(np.float64)
    for _ in range(iters):
        nxt = alpha * (Rt @ pr + pr[dangling].sum() / n) + (1 - alpha) / n
        if np.abs(nxt - pr).sum() < tol:
            return nxt.astype(np.float32)
        pr = nxt
    return pr.astype(np.float32)


print("computing pagerank ...")
pr = pagerank(R, deg)

# ---------------------------------------------- 3. feature block builder


def build_block(take):
    """Features for the given node indices: raw 165, or the 1,158-column
    spectral block (7 x 165 + 3)."""
    raw = X_raw[take]
    if not USE_SPECTRAL:
        return raw
    t = time.time()
    parts = [raw]
    X1 = (S @ X_raw).astype(np.float32); parts.append(X1[take])
    X2 = (S @ X1).astype(np.float32);    del X1; parts.append(X2[take])
    X3 = (S @ X2).astype(np.float32);    del X2; parts.append(X3[take])
    del X3
    parts.append(raw - parts[1])
    nm = (R @ X_raw).astype(np.float32)
    nsq = (R @ (X_raw * X_raw)).astype(np.float32)
    nsd = np.sqrt(np.maximum(nsq - nm * nm, 0.0, dtype=np.float32))
    parts.append(nm[take]); parts.append(nsd[take])
    del nm, nsq, nsd
    scal = np.stack([deg[take], np.log1p(deg[take]), pr[take]], 1)
    full = np.concatenate(parts + [scal], 1).astype(np.float32)
    print(f"  feature block {full.shape} ({time.time()-t:.0f}s)")
    return full


FEAT = build_block(labeled)          # rows aligned to `labeled`
Y = y[labeled].astype(int)
T = ts[labeled]
assert FEAT.shape[0] == labeled.size
POS = {int(g): i for i, g in enumerate(labeled)}

# ------------------------------------------------ 4. experiment helpers


def make_split(p_by_step, seed, fixed_size):
    """Return (train_rows, eval_rows_by_step).

    p_by_step[t] of timestep t's labelled rows go into TRAINING; the rest
    are evaluated on. fixed_size=True holds the total training size equal
    to the number of t<=34 rows by dropping that many pre-period rows, so
    only the COMPOSITION changes, not the volume.
    """
    rng = np.random.default_rng(seed)
    pre = np.flatnonzero(T <= TRAIN_MAX_T)
    leaked, ev = [], {}
    for t in test_steps:
        idx = np.flatnonzero(T == t)
        k = int(round(p_by_step[t] * idx.size))
        perm = rng.permutation(idx)
        leaked.append(perm[:k])
        ev[t] = perm[k:]
    leaked = np.concatenate(leaked) if leaked else np.array([], int)
    if fixed_size and leaked.size:
        keep = rng.permutation(pre)[:max(pre.size - leaked.size, 1)]
    else:
        keep = pre
    return np.concatenate([keep, leaked]), ev


def fit_predict(train_rows, seed):
    ytr = Y[train_rows]
    w = np.where(ytr == 1, (ytr == 0).sum() / max((ytr == 1).sum(), 1), 1.0)
    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05,
                           num_leaves=31, random_state=seed, n_jobs=-1,
                           verbose=-1)
    m.fit(FEAT[train_rows], ytr, sample_weight=w)
    return m


def score(model, rows):
    """illicit F1 at 0.5 and ROC-AUC; NaN when a class is absent."""
    if rows.size == 0:
        return np.nan, np.nan
    pr_ = model.predict_proba(FEAT[rows])[:, 1]
    yt = Y[rows]
    f1 = f1_score(yt, (pr_ >= 0.5).astype(int), zero_division=0) \
        if yt.sum() > 0 else np.nan
    auc = roc_auc_score(yt, pr_) if 0 < yt.sum() < yt.size else np.nan
    return f1, auc


def pooled(model, ev, steps):
    rows = np.concatenate([ev[t] for t in steps if ev[t].size])
    return score(model, rows)


PRE = [t for t in test_steps if t < COLLAPSE_T]

# ------------------------------------------- 5. Design A: dose-response

print("\n" + "=" * 70)
print("DESIGN A -- dose-response. p = fraction of each test timestep's")
print("labelled rows moved into training. p=0 is chronological.")
print("=" * 70)

A_rows = []
for fixed in (False, True):
    arm = "FIXED (leakage only)" if fixed else "GROW (leakage + volume)"
    print(f"\n--- {arm} ---")
    print(f"{'p':>6} {'n_train':>8} {'F1 all':>9} {'F1 t<43':>9} {'AUC all':>9}")
    for p in P_GRID:
        f1a, f1p, auca, ntr = [], [], [], []
        for sd in SEEDS:
            tr, ev = make_split({t: p for t in test_steps}, sd, fixed)
            m = fit_predict(tr, sd)
            a, c = pooled(m, ev, test_steps)
            b, _ = pooled(m, ev, PRE)
            f1a.append(a); f1p.append(b); auca.append(c); ntr.append(tr.size)
        row = {"arm": arm, "p": p, "n_train": float(np.mean(ntr)),
               "f1_all": float(np.nanmean(f1a)),
               "f1_all_sd": float(np.nanstd(f1a)),
               "f1_pre43": float(np.nanmean(f1p)),
               "auc_all": float(np.nanmean(auca))}
        A_rows.append(row)
        print(f"{p:>6.2f} {row['n_train']:>8.0f} {row['f1_all']:>9.4f} "
              f"{row['f1_pre43']:>9.4f} {row['auc_all']:>9.4f}")

    sub = [r for r in A_rows if r["arm"] == arm]
    ps = np.array([r["p"] for r in sub]); fs = np.array([r["f1_all"] for r in sub])
    rho, prho = spearmanr(ps, fs)
    lr = linregress(ps, fs)
    g = fs[ps == 0.64][0] - fs[ps == 0.0][0]
    print(f"  Spearman(p, F1) rho={rho:+.3f} p={prho:.4g}; "
          f"slope={lr.slope:+.4f} F1 per unit p")
    print(f"  F1(p=0.64) - F1(p=0) = {g:+.4f}  "
          f"({g*100:+.1f} points; the paper measures +18.1 for the "
          f"protocol swap)")

# --------------------------- 6. Design B: paired, within-timestep doses

print("\n" + "=" * 70)
print("DESIGN B -- same timestep at two doses, so timestep difficulty")
print("cancels. Half the steps get p_hi, half p_lo; then swapped.")
print("=" * 70)

B_rows = []
for sd in SEEDS:
    for fixed in (False, True):
        arm = "FIXED" if fixed else "GROW"
        per = {}
        for half in (0, 1):
            pbs = {t: (P_HI if (i % 2) == half else P_LO)
                   for i, t in enumerate(test_steps)}
            tr, ev = make_split(pbs, sd + 100 * half, fixed)
            m = fit_predict(tr, sd)
            for t in test_steps:
                f1, _ = score(m, ev[t])
                per.setdefault(t, {})[pbs[t]] = f1
        for t, d in per.items():
            B_rows.append({"seed": sd, "arm": arm, "timestep": t,
                           "f1_lo": d.get(P_LO, np.nan),
                           "f1_hi": d.get(P_HI, np.nan)})

print(f"\n{'arm':>6} {'scope':>10} {'n':>4} {'mean F1 lo':>11} "
      f"{'mean F1 hi':>11} {'delta':>8} {'Wilcoxon p':>11}")
B_sum = {}
for arm in ("GROW", "FIXED"):
    for scope, steps in (("all", test_steps), ("t<43", PRE)):
        lo, hi = [], []
        for r in B_rows:
            if r["arm"] == arm and r["timestep"] in steps:
                if np.isfinite(r["f1_lo"]) and np.isfinite(r["f1_hi"]):
                    lo.append(r["f1_lo"]); hi.append(r["f1_hi"])
        lo, hi = np.array(lo), np.array(hi)
        if lo.size >= 6:
            try:
                _, pw = wilcoxon(hi, lo)
            except ValueError:
                pw = np.nan
        else:
            pw = np.nan
        B_sum[f"{arm}|{scope}"] = {
            "n_pairs": int(lo.size), "mean_lo": float(lo.mean()) if lo.size else None,
            "mean_hi": float(hi.mean()) if hi.size else None,
            "delta": float((hi - lo).mean()) if lo.size else None,
            "wilcoxon_p": float(pw) if pw == pw else None}
        if lo.size:
            print(f"{arm:>6} {scope:>10} {lo.size:>4} {lo.mean():>11.4f} "
                  f"{hi.mean():>11.4f} {(hi-lo).mean():>+8.4f} {pw:>11.4g}")

print("""
Reading it:
  FIXED rising with p (Design A) and FIXED delta > 0 (Design B) means
  leakage, not volume, and the paper's inference becomes a measurement.
  FIXED flat while GROW rises means the effect is training-set size and
  the leakage claim does not hold -- say so and drop the claim.
""")

meta = {"p_grid": P_GRID, "seeds": SEEDS, "p_lo": P_LO, "p_hi": P_HI,
        "use_spectral": USE_SPECTRAL, "n_labeled": int(labeled.size),
        "pre_share": float(n_pre / labeled.size),
        "model": "LightGBM 300 trees, class-weighted, threshold 0.5"}
path = os.path.join(OUT, "leakage_doseresponse.json")
with open(path, "w") as f:
    json.dump({"meta": meta, "design_a": A_rows,
               "design_b_rows": B_rows, "design_b_summary": B_sum}, f, indent=2)
print(f"wrote {path}")

# ------------------------------------------------------------- 7. figure

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BLUE, ORANGE = "#74A8E2", "#EC8F60"
    INK, MUTED, GRID, EDGE = "#1a1a19", "#5c5b55", "#deddd8", "#4a4a46"
    plt.rcParams.update({
        "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
        "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "text.color": INK,
        "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "figure.dpi": 300, "savefig.dpi": 300})

    fig, ax = plt.subplots(figsize=(3.4, 1.8))
    for arm, c, lab in ((("GROW (leakage + volume)"), ORANGE, "train set grows"),
                        (("FIXED (leakage only)"), BLUE, "train size held fixed")):
        sub = [r for r in A_rows if r["arm"] == arm]
        xs = [r["p"] for r in sub]; ys = [r["f1_all"] for r in sub]
        es = [r["f1_all_sd"] for r in sub]
        ax.errorbar(xs, ys, yerr=es, marker="o", ms=3, lw=1.4, color=c,
                    markeredgecolor=EDGE, markeredgewidth=0.4, capsize=2,
                    label=lab, zorder=3)
    ax.axvline(0.64, color=MUTED, ls="--", lw=0.9)
    ax.text(0.645, ax.get_ylim()[0], " random-split share", fontsize=5.6,
            color=MUTED, va="bottom")
    ax.set_xlabel("fraction of each test timestep placed in training")
    ax.set_ylabel("illicit F1 on held-out rows")
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.grid(alpha=.3, lw=.5, color=GRID); ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("Leakage dose-response", loc="left", fontsize=6.8)
    fig.tight_layout(pad=0.3)
    fp = os.path.join(OUT, "fig_leakage_doseresponse.png")
    fig.savefig(fp); plt.close(fig)
    print(f"wrote {fp}")
except Exception as e:
    print(f"(figure skipped: {type(e).__name__}: {e})")

try:
    from IPython.display import Image as IPImage, display, FileLink
    display(FileLink(path))
    fp = os.path.join(OUT, "fig_leakage_doseresponse.png")
    if os.path.isfile(fp):
        display(IPImage(filename=fp))
    if not ON_KAGGLE:
        from google.colab import files as colab_files
        colab_files.download(path)
except Exception as e:
    print(f"(download skipped: {type(e).__name__}: {e})")
