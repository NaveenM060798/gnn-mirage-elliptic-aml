# =====================================================================
#  ADAPTIVE-THRESHOLD COMPARISON FOR EVERY MODEL IN TABLE I
#
#  Why this run exists
#  -------------------
#  Table I reports every model at a FIXED 0.5 threshold, because that is
#  the Weber-comparable protocol. The only adaptive-threshold numbers the
#  paper currently has are the four tree ablation configurations in
#  Fig. 2(a) -- there is no adaptive-threshold figure for the GNNs, for
#  the individual base learners, or for the RF-Weber anchor. So the
#  obvious reviewer question -- "do the trees still win once every model
#  is allowed to pick its own operating point?" -- is not answered by
#  anything we have run. This script answers it.
#
#  Design (the paper's statistically tested protocol, Section III)
#  ---------------------------------------------------------------
#      train          t <= 24
#      isotonic fit   24 < t <= 29     (GSTE+isotonic only)
#      threshold      29 < t <= 34     F1 maximised here, then FROZEN
#      test           t >  34
#
#  Every model -- trees and GNNs alike -- gets its threshold chosen on
#  the same held-out window and frozen before any test row is seen. That
#  symmetry is the point: it removes the "trees only win at 0.5"
#  objection, and it gives the GNNs the same freedom the tree side has.
#
#  For each model and seed it records
#      f1_adapt      F1 on test at the frozen adaptive threshold
#      f1_fixed      F1 on test at 0.5, SAME split -- so the
#                    adaptive-vs-fixed delta is within-protocol and clean
#      f1_oracle     best achievable F1 on test (not attainable in
#                    deployment; its distance from f1_adapt is the
#                    threshold TRANSFER GAP, which is what Reviewer #7.7
#                    asked us to measure)
#      pr_auc, roc_auc   threshold-free, for reference
#
#  NOTE ON COMPARABILITY: this protocol trains on t <= 24, not t <= 34,
#  so these absolute values are NOT comparable with Table I's. Internal
#  comparisons within this output are valid; cross-table ones are not.
#  That is exactly why this is a separate table rather than a new column
#  bolted onto Table I.
#
#  Runtime: ~2.5-3.5 h on a free Kaggle T4 at the default seed counts
#  (the stacked fits dominate). Set N_SEEDS_TREE = 5 to roughly halve it.
# =====================================================================

import os
import sys
import json
import time
import importlib.util

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, average_precision_score, roc_auc_score
from sklearn.ensemble import RandomForestClassifier

# ---------------------------------------------------------------------
# CONFIG -- the only lines you may need to touch
# ---------------------------------------------------------------------
# Path to elliptic_tables_regen.py. Leave as "" if that script has
# already been run in this same kernel, or if it is importable.
REGEN_PATH = ""

N_SEEDS_TREE = 10      # 10 matches Table I; 5 matches Section IV-F
N_SEEDS_GNN = 3        # matches Table I
RUN_RAW_BLOCK = False  # also run the raw-165 stack (adds ~20 min)

# ---------------------------------------------------------------------
# Locate the machinery. Reuses the released script so that the models,
# the feature block and the splits are byte-identical to the paper's.
# ---------------------------------------------------------------------
R = None
if "elliptic_tables_regen" in sys.modules:
    R = sys.modules["elliptic_tables_regen"]
if R is None and REGEN_PATH:
    spec = importlib.util.spec_from_file_location("elliptic_tables_regen",
                                                  REGEN_PATH)
    R = importlib.util.module_from_spec(spec)
    sys.modules["elliptic_tables_regen"] = R
    spec.loader.exec_module(R)
if R is None:
    try:
        import elliptic_tables_regen as R
    except ImportError:
        raise SystemExit(
            "Could not find elliptic_tables_regen.py.\n"
            "Set REGEN_PATH at the top of this file to its full path, e.g.\n"
            '  REGEN_PATH = "/kaggle/input/gste-code/elliptic_tables_regen.py"')

OUT = getattr(R, "OUT_DIR", ".")
print(f"[setup] reusing {R.__file__}")
print(f"[setup] device={R.DEVICE}  out={OUT}", flush=True)

# ---------------------------------------------------------------------
# Data, blocks, and the three-way split
# ---------------------------------------------------------------------
t_start = time.perf_counter()
print("Loading Elliptic...", flush=True)
feats, labels, edges = R.load_elliptic()
timesteps = feats["timestep"].to_numpy()
node_ids = feats.index.to_numpy()
A, _ = R.build_global_adjacency(node_ids, edges)
X_raw = feats.drop(columns=["timestep"]).to_numpy(dtype=np.float32)
y = labels.values

labeled = y != -1
train_mask = (timesteps <= R.STAT_TRAIN_MAX_T) & labeled
calib_mask = ((timesteps > R.STAT_TRAIN_MAX_T)
              & (timesteps <= R.STAT_CALIB_MAX_T) & labeled)
thresh_mask = ((timesteps > R.STAT_CALIB_MAX_T)
               & (timesteps <= R.STAT_THRESH_MAX_T) & labeled)
test_mask = (timesteps > R.STAT_THRESH_MAX_T) & labeled
eval_mask = thresh_mask | test_mask

print(f"  nodes={len(y)}  labelled={int(labeled.sum())}")
print(f"  train={int(train_mask.sum())}  calib={int(calib_mask.sum())}  "
      f"thresh={int(thresh_mask.sum())}  test={int(test_mask.sum())}")
print(f"  test illicit rate = {y[test_mask].mean():.4f}", flush=True)

print("Building the 1,158-column spectral block...", flush=True)
spectral = R.build_spectral_block_1158(X_raw, A)
# standardisation fitted on THIS protocol's training rows (t <= 24)
spectral_s = R.standardize_fit_on_train(spectral, train_mask)
raw_s = R.standardize_fit_on_train(X_raw, train_mask)
print(f"  spectral block {spectral_s.shape}", flush=True)


# ---------------------------------------------------------------------
# Scoring: one probability vector in, one record out
# ---------------------------------------------------------------------
def score(prob, tag, seed):
    """prob is a full-length (n_nodes,) probability array."""
    t_adapt, f1_window = R.best_threshold_by_f1(y[thresh_mask],
                                                prob[thresh_mask])
    yt, pt = y[test_mask], prob[test_mask]
    f1_adapt = f1_score(yt, (pt >= t_adapt).astype(int), zero_division=0)
    f1_fixed = f1_score(yt, (pt >= 0.5).astype(int), zero_division=0)
    _, f1_oracle = R.best_threshold_by_f1(yt, pt)
    return dict(model=tag, seed=int(seed),
                threshold=float(t_adapt),
                f1_window=float(f1_window),
                f1_adapt=float(f1_adapt),
                f1_fixed=float(f1_fixed),
                f1_oracle=float(f1_oracle),
                transfer_gap=float(f1_oracle - f1_adapt),
                adapt_minus_fixed=float(f1_adapt - f1_fixed),
                pr_auc=float(average_precision_score(yt, pt)),
                roc_auc=float(roc_auc_score(yt, pt)))


def spread(model, X, calibrated):
    """predict over the threshold+test rows only, into a full-length array"""
    p = np.zeros(len(y), dtype=np.float64)
    p[eval_mask] = model.predict_proba(X[eval_mask], calibrated=calibrated)
    return p


rows = []

# ---------------------------------------------------------------------
# 1. Tree side on the spectral block
#    One stacked fit and one flat fit per seed yields six of the rows.
# ---------------------------------------------------------------------
blocks = [("spectral", spectral_s)]
if RUN_RAW_BLOCK:
    blocks.append(("raw", raw_s))

for block_name, X in blocks:
    sfx = "" if block_name == "spectral" else " [raw]"
    for seed in range(N_SEEDS_TREE):
        t0 = time.perf_counter()
        R.set_seed(seed)

        # --- stacked -> GSTE (uncal.) and GSTE + isotonic -------------
        stacked = R.StackedTreeEnsemble(seed=seed, use_stacking=True)
        stacked.fit(X[train_mask], y[train_mask])
        rows.append(score(spread(stacked, X, False),
                          f"GSTE (uncal.){sfx}", seed))
        stacked.fit_calibration(X[calib_mask], y[calib_mask])
        rows.append(score(spread(stacked, X, True),
                          f"GSTE + isotonic{sfx}", seed))

        # --- flat -> LGBM, RF, CatBoost, ENS (flat average) -----------
        flat = R.StackedTreeEnsemble(seed=seed, use_stacking=False)
        flat.fit(X[train_mask], y[train_mask])
        P = flat._base_probs(X[eval_mask])
        for j, nm in enumerate(["LGBM", "RF", "CatBoost"]):
            p = np.zeros(len(y)); p[eval_mask] = P[:, j]
            rows.append(score(p, nm + sfx, seed))
        p = np.zeros(len(y)); p[eval_mask] = P.mean(axis=1)
        rows.append(score(p, f"ENS (flat average){sfx}", seed))

        print(f"  [{block_name}] tree seed {seed + 1}/{N_SEEDS_TREE} "
              f"({time.perf_counter() - t0:.0f}s)", flush=True)

# ---------------------------------------------------------------------
# 2. RF-Weber anchor (raw features, Weber's own RF configuration)
# ---------------------------------------------------------------------
for seed in range(N_SEEDS_TREE):
    R.set_seed(seed)
    rfw = RandomForestClassifier(random_state=seed, n_jobs=-1,
                                 **R.RF_WEBER_PARAMS)
    rfw.fit(raw_s[train_mask], y[train_mask])
    p = np.zeros(len(y))
    p[eval_mask] = rfw.predict_proba(raw_s[eval_mask])[:, 1]
    rows.append(score(p, "RF-Weber (ref.)", seed))
print("  RF-Weber anchor done", flush=True)

# ---------------------------------------------------------------------
# 3. GNNs on the identical spectral block, same threshold window
# ---------------------------------------------------------------------
print("Building snapshot cache for the GNNs...", flush=True)
cache = R._build_snapshot_cache(spectral_s, timesteps, A)
for conv_type, nm in [("gcn", "GCN"), ("sage", "GraphSAGE"), ("grn", "GRN")]:
    for seed in range(N_SEEDS_GNN):
        t0 = time.perf_counter()
        R.set_seed(seed)
        model, _ = R.train_gnn(conv_type, cache, timesteps, y,
                               train_max_t=R.STAT_TRAIN_MAX_T,
                               params=R.GNN_DEFAULT_PARAMS, seed=seed)
        prob_all, _ = R.predict_gnn(model, cache, timesteps)
        rows.append(score(prob_all.astype(np.float64), nm, seed))
        print(f"  {nm} seed {seed + 1}/{N_SEEDS_GNN} "
              f"({time.perf_counter() - t0:.0f}s)", flush=True)

df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, "adaptive_threshold_per_seed.csv"), index=False)

# ---------------------------------------------------------------------
# 4. Aggregate
# ---------------------------------------------------------------------
agg = (df.groupby("model")
         .agg(n=("seed", "count"),
              f1_adapt=("f1_adapt", "mean"), f1_adapt_sd=("f1_adapt", "std"),
              f1_fixed=("f1_fixed", "mean"), f1_fixed_sd=("f1_fixed", "std"),
              delta=("adapt_minus_fixed", "mean"),
              f1_oracle=("f1_oracle", "mean"),
              gap=("transfer_gap", "mean"),
              thr=("threshold", "mean"),
              pr_auc=("pr_auc", "mean"), roc_auc=("roc_auc", "mean"))
         .reset_index())

ORDER = ["RF-Weber (ref.)", "GCN", "GraphSAGE", "GRN", "LGBM", "RF",
         "CatBoost", "ENS (flat average)", "GSTE (uncal.)",
         "GSTE + isotonic"]
agg["__o"] = agg.model.apply(lambda m: ORDER.index(m) if m in ORDER else 99)
agg = agg.sort_values(["__o", "model"]).drop(columns="__o").reset_index(drop=True)

print("\n" + "=" * 78)
print("ADAPTIVE-THRESHOLD RESULTS  (train t<=24, threshold picked on "
      "29<t<=34, test t>34)")
print("=" * 78)
print(f"{'Model':22s} {'F1adapt':>9} {'F1@0.5':>9} {'delta':>8} "
      f"{'oracle':>8} {'gap':>7} {'thr':>6} {'PR':>7} {'ROC':>7}")
for _, r in agg.iterrows():
    print(f"{r.model:22s} {r.f1_adapt:9.4f} {r.f1_fixed:9.4f} "
          f"{r.delta:+8.4f} {r.f1_oracle:8.4f} {r.gap:7.4f} "
          f"{r.thr:6.3f} {r.pr_auc:7.4f} {r.roc_auc:7.4f}")

# ---------------------------------------------------------------------
# 5. Does the tree side still win when every model picks its own point?
# ---------------------------------------------------------------------
print("\n--- GSTE + isotonic vs. each GNN, adaptive threshold ---")
best_tree = "GSTE + isotonic"
a = df[df.model == best_tree].sort_values("seed").f1_adapt.to_numpy()
sig, pvals, meta = [], [], []
for nm in ["GCN", "GraphSAGE", "GRN"]:
    b = df[df.model == nm].sort_values("seed").f1_adapt.to_numpy()
    p_w, p_mw = R.welch_mannwhitney(a, b)
    d, lo, hi = R.bootstrap_ci_diff(a, b, seed=0)
    pvals.append(p_mw)
    meta.append((nm, a.mean() - b.mean(), lo, hi, p_w, p_mw))
holm = R.holm_correction(pvals)
for (nm, d, lo, hi, p_w, p_mw), p_h in zip(meta, holm):
    print(f"  vs {nm:10s} dF1 = {d:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  "
          f"p_Welch = {p_w:.4f}  p_MW = {p_mw:.4f}  p_Holm = {p_h:.4f}")
    sig.append(dict(vs=nm, delta_f1=float(d), ci_low=float(lo),
                    ci_high=float(hi), p_welch=float(p_w),
                    p_mw=float(p_mw), p_holm=float(p_h)))

print("\n--- adaptive vs. fixed 0.5, paired within model ---")
paired = []
for nm in agg.model:
    sub = df[df.model == nm].sort_values("seed")
    deltas = sub.adapt_minus_fixed.to_numpy()
    if np.allclose(deltas, deltas[0]):
        note = "deterministic across seeds, not tested"
        p = float("nan")
    elif len(sub) < 3:
        note = f"only {len(sub)} seeds, not tested"
        p = float("nan")
    else:
        p = R.paired_wilcoxon(sub.f1_adapt.to_numpy(), sub.f1_fixed.to_numpy())
        note = f"paired Wilcoxon p = {p:.4f}"
    print(f"  {nm:22s} {sub.adapt_minus_fixed.mean():+.4f}   {note}")
    paired.append(dict(model=nm, delta=float(sub.adapt_minus_fixed.mean()),
                       p_wilcoxon=(None if np.isnan(p) else float(p))))

print("\nReading it:")
print("  * delta > 0 means that model GAINED from being allowed to move its")
print("    operating point; a large transfer gap means the threshold chosen")
print("    on 29<t<=34 did not survive into t>34, which is the protocol")
print("    finding showing up inside a single model.")
print("  * If the tree rows still sit above the GNN rows in the F1adapt")
print("    column, the Table I result is not an artefact of the 0.5 cut.")

out = dict(per_seed=df.to_dict(orient="records"),
           aggregate=agg.to_dict(orient="records"),
           gste_vs_gnn_adaptive=sig,
           adaptive_vs_fixed=paired,
           protocol=dict(train_max_t=int(R.STAT_TRAIN_MAX_T),
                         calib_max_t=int(R.STAT_CALIB_MAX_T),
                         thresh_max_t=int(R.STAT_THRESH_MAX_T),
                         n_seeds_tree=N_SEEDS_TREE,
                         n_seeds_gnn=N_SEEDS_GNN,
                         n_train=int(train_mask.sum()),
                         n_calib=int(calib_mask.sum()),
                         n_thresh=int(thresh_mask.sum()),
                         n_test=int(test_mask.sum())),
           wall_clock_s=time.perf_counter() - t_start)
with open(os.path.join(OUT, "adaptive_threshold_results.json"), "w") as f:
    json.dump(out, f, indent=2)

print(f"\nDone in {(time.perf_counter() - t_start) / 60:.1f} min.")
print(f"Wrote {os.path.join(OUT, 'adaptive_threshold_results.json')}")
print("Everything above in the cell output is the complete record -- copy it "
      "and send it back.")
