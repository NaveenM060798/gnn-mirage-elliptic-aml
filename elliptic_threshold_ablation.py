# ---------------------------------------------------------------------
# THRESHOLD-RULE ABLATION  (Reviewer #7, comment 7.7, fourth factor)
#
# The other three ablation factors (spectral block, stacking, isotonic
# calibration) change what is FITTED, so each needs its own refit. The
# threshold rule does not: it is applied to a fitted model's test scores
# after the fact. So the clean design holds the model fixed and varies
# only the rule, which makes the comparison exactly paired -- same fit,
# same seed, same test rows -- and removes the confound that sank the
# earlier attempt (adaptive F1 from the t<=24 protocol compared against
# fixed-0.5 F1 from the t<=34 protocol, mixing the rule with the
# training window).
#
# Three rules on ONE score vector per (config, split, seed):
#   fixed     0.5 throughout, as in Tables I and III
#   adaptive  argmax-F1 on 29 < t <= 34, then frozen (what the paper uses)
#   oracle    argmax-F1 on the test rows -- NOT deployable, reported only
#             as the upper bound the frozen threshold is measured against
#
# PR-AUC and ROC-AUC are invariant across the three by construction
# (one score vector); the script asserts this rather than assuming it,
# because that invariance is the substantive point: threshold selection
# cannot move discrimination, only the operating point.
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
