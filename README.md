# The GNN Mirage — reproducibility package

Code and result artifacts for IEEE AIEI 2027 paper #1699, *"The GNN Mirage: Trees,
Calibration, and Evaluation Protocol in Bitcoin Anti-Money-Laundering Detection"*
(Naveen Prakash M, Priya Singh, Venkataramana B — Dept. of Mathematics, School of
Advanced Sciences, VIT Vellore).

All experiments run on the [Elliptic Bitcoin dataset](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set)
(or its superset release, [Elliptic++](https://github.com/git-disl/EllipticPlusPlus)).
Scripts are written for a free-tier Kaggle/Colab GPU session; each is self-contained
unless noted otherwise.

## What's in `results/`

The four JSON files behind every number in the paper and the response letter:

| File | Contents |
|---|---|
| `results_final.json` | Tables I, III and IV — per-model, per-seed F1/precision/recall/PR-AUC/ROC-AUC, plus the paired-test statistics in Table II |
| `threshold_ablation_summary.json` | The protocol-inflation and threshold-rule results (Sections IV-C through IV-F): `mean_f1_by_rule`, `protocol_gap_by_rule`, `effects`, `mcnemar`, `wilcoxon_floor` |
| `figure_numbers.json` | The numeric series behind Figs. 1-3 |
| `edgelist_disjointness_check.json` | The check behind Comment 7.9's leakage claim: all 234,355 edges in the Elliptic++ edgelist satisfy t(u)=t(v), so zero edges cross the t=34 train/test cutoff |

## Table / figure → producing script

| Paper item | Script | Notes |
|---|---|---|
| Table I (`tab:gstevsgnn`), Table II (`tab:rq1sig`) | `elliptic_tables_regen.py` | The main regeneration script. Ten tree seeds, three GNN seeds, fixed 0.5 threshold, full 1,158-column block. |
| Table III (`tab:weberablation`) | `elliptic_tables_regen.py` | Same script, raw-165-column configuration. |
| Section IV-E/IV-F ablation (spectral / stacking / calibration factors) | `main_comparison/elliptic_reviewer_experiments_kaggle.py` (or the Colab notebook `elliptic_reviewer_experiments_colab.ipynb`) | Experiments A/B/C; includes the Optuna GNN tuning (Comment 7.5/9.1) and the timestep-43 diagnostic. |
| Section IV-F fourth factor — threshold-rule ablation (fixed / adaptive / oracle) | `threshold_ablation/elliptic_threshold_ablation.py` | Holds each fit constant, varies only the threshold rule post hoc. `elliptic_threshold_ablation_standalone.py` / `.ipynb` are drop-in, self-contained versions (Cell 1 is `elliptic_tables_regen.py`'s machinery with the `__main__` guard removed). |
| Adaptive-threshold comparison for every model in Table I | `adaptive_threshold/elliptic_adaptive_threshold.py` (+ standalone / notebook variants) | |
| Section IV-C/VII leakage dose-response (Fig. 2b) | `leakage_doseresponse/elliptic_leakage_doseresponse.py` / `.ipynb` | The interventional test: how much of each test timestep's labelled rows leak into training, and what that does to F1. |
| Section IV-G timestep-43 collapse — population-level drift (MMD) | `drift_analysis/elliptic_mmd_drift.py` / `.ipynb` | Kernel two-sample test, training window vs. each test timestep. |
| Section IV-G — class-conditional drift | `drift_analysis/elliptic_mmd_classconditional.py` / `.ipynb` | Follow-up once population-level drift was ruled insufficient. |
| Section IV-G — matched-sample-size robustness check | `drift_analysis/elliptic_mmd_matchedn.py` / `.ipynb` | Confirms the 2.13×/1.09× illicit-vs-licit drift ratio isn't a sample-size artifact. |
| Two reviewer-requested follow-ups outside the main pipeline (Comments 7.6, 7.8) | `main_comparison/elliptic_followup_experiments.py` | |
| `build_scripts/` | `build_adaptive_notebook.py`, `build_threshold_notebook.py` | The tooling that assembles the self-contained standalone notebooks above from `elliptic_tables_regen.py` plus the experiment cells. Included for transparency; not needed to reproduce results. |

## Figures — what this repo can and can't reproduce

Fig. 1 (`fig_f1_ranked.png`), Fig. 2 (`fig_protocol.png`), and Fig. 3
(`fig_timestep43_diagnostics.png`) are the three figures in the current manuscript.
Their values are fully traceable to the JSON files above and to Tables I-III. The
exact plotting scripts that produced these specific PNG files were not retained
during the Kaggle→local editing handoff; `figures/elliptic_make_figures_kaggle.py`
and `figures/elliptic_make_figures.ipynb` are kept here because they regenerate an
earlier three-figure set (`fig_feature_importance.png`, `fig_dark_market_collapse.png`,
`fig_calibration_composite.png`) from the same underlying data and are a close
starting point for anyone who wants to rebuild the current figures' plotting code —
they are not a byte-for-byte match to the current PNGs. We say this here for the same
reason we say it in the paper and response letter: every number a figure displays is
in the JSON files above and independently checkable against Tables I-III, whether or
not its original plotting script survived.

## Environment

Kaggle free-tier T4 GPU / Google Colab. Python packages: `lightgbm`, `catboost`,
`scikit-learn`, `torch`, `torch-geometric` (or equivalent GNN layer implementations),
`scipy`, `numpy`, `pandas`.

## Citation

If you use this code, please cite the paper (full citation to be added on acceptance).
