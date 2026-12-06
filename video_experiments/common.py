"""Shared helpers for cluster_ballet.py / cluster_surv.py: noise, ARI, and
the solvers calling conventions
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import ttest_ind

SEED = 0                  # every RNG here derives from this
N_FRAMES_LO = 50           # frames per cluster sampled uniformly from LO to HI
N_FRAMES_HI = 100
BDOSC_GAMMA_1, BDOSC_P = 0.01, 1.1   # fixed, as in sbm_experiments

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "solvers"))
from bdosc import bd_qosc                                          # noqa: E402
from dpcuts import cluster_from_C                                  # noqa: E402
from osc import cluster_from_Z, osc_exact                          # noqa: E402
from tkss import tkss_cluster                                      # noqa: E402
from wtv_ssc import sliding_block_diff_matrix, ssc_admm_sparse_block_tv  # noqa: E402


# Noise
def apply_noise(Y01, sigma, rng):
    """Add i.i.d. N(0, sigma^2) in [0,1] pixel units, then column-normalize."""
    Y = Y01 + sigma * rng.standard_normal(Y01.shape)
    norms = np.linalg.norm(Y, axis=0, keepdims=True)
    return Y / np.maximum(norms, 1e-12)

# ari metric
def adjusted_rand_score(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    rows, cols = np.unique(y_true), np.unique(y_pred)
    table = np.zeros((rows.size, cols.size), dtype=np.int64)
    r_idx = {v: i for i, v in enumerate(rows)}
    c_idx = {v: i for i, v in enumerate(cols)}
    for t, p in zip(y_true, y_pred):
        table[r_idx[int(t)], c_idx[int(p)]] += 1
    n = table.sum()
    if n < 2:
        return 1.0

    def _comb2(x):
        x = np.asarray(x, dtype=np.float64)
        return (x * (x - 1.0) / 2.0).sum()

    sum_ij, sum_i, sum_j = _comb2(table), _comb2(table.sum(1)), _comb2(table.sum(0))
    total = n * (n - 1.0) / 2.0
    expected = sum_i * sum_j / total
    maximum = 0.5 * (sum_i + sum_j)
    if maximum == expected:
        return 1.0
    return float((sum_ij - expected) / (maximum - expected))

# test methods, one call per method, matching the hyperparameter names
# in hyperparameters_{ballet,surv}.csv
def run_osc(Y, k, lambda_1, lambda_2, max_iter):
    Z = osc_exact(Y, lambda_1, lambda_2, max_iter=int(max_iter))
    return cluster_from_Z(Z, k=k)


def run_tkss(Y, k, d, lam, s):
    pred, _ = tkss_cluster(Y, k=k, d=int(d), lam=lam, s=int(s), max_iter=30,
                            random_state=SEED)
    return pred


def run_wtv_ssc(Y, k, lambda_1, lambda_2_row_ref, block_size, max_iter):
    """lambda_2 is not searched directly, derived per matrix so
    lambda_2_row_ref so that block_size and TV strength don't confound each
    other (see readme)
    """
    N = Y.shape[1]
    D_raw, _centers, _k_eff = sliding_block_diff_matrix(N, int(block_size),
                                                          normalize=False)
    f_scale = np.linalg.norm(D_raw, 2) / np.linalg.norm(D_raw[len(D_raw) // 2])
    lambda_2 = f_scale * float(lambda_2_row_ref)
    Z, _C, _info = ssc_admm_sparse_block_tv(
        Y, lambda_1=lambda_1, lambda_2=lambda_2, block_size=int(block_size),
        max_iter=int(max_iter))
    return cluster_from_Z(Z, k=k)


def run_bdosc(Y, k, lambda_1, lambda_2, max_iter):
    Z, _, _ = bd_qosc(Y, k, lambda_1, lambda_2, BDOSC_GAMMA_1, BDOSC_P,
                      max_iter=int(max_iter), diagconstraint=True)
    return cluster_from_Z(Z, k=k)


def run_dpncut(Y, k):
    """DP-NCut directly on the Gram matrix Y^T Y (no hyperparameters)."""
    return cluster_from_C(Y.T @ Y, k=k)


def run_row(row, test_mats):
    """Mean test ARI for one hyperparameters.csv row's method + hyperparams."""
    return float(np.mean(run_row_aris(row, test_mats)))


def run_row_aris(row, test_mats):
    """Per-test-matrix ARIs (in test_mats order) for one hyperparameters.csv row."""
    method, k = row["method"], int(row["k"])
    aris = []
    for Y, labels in test_mats:
        if method == "OSC":
            pred = run_osc(Y, k, float(row["lambda_1"]), float(row["lambda_2"]),
                            row["max_iter"])
        elif method == "TKSS":
            pred = run_tkss(Y, k, int(row["d"]), float(row["lam"]), int(row["s"]))
        elif method == "WTV-SSC":
            pred = run_wtv_ssc(Y, k, float(row["lambda_1"]),
                                float(row["lambda_2_row_ref"]),
                                int(row["block_size"]), row["max_iter"])
        elif method == "BD-OSC":
            pred = run_bdosc(Y, k, float(row["lambda_1"]), float(row["lambda_2"]),
                             row["max_iter"])
        elif method == "DP-NCut":
            pred = run_dpncut(Y, k)
        else:
            raise ValueError(f"unknown method: {method!r}")
        aris.append(adjusted_rand_score(labels, pred))
    return aris


def read_hyperparams(csv_path):
    """Rows of a hyperparameters csv, with the column-alignment padding
    (spaces around cells, as in hyperparameters_surv.csv) stripped."""
    with open(csv_path, newline="") as f:
        return [{k.strip(): (v or "").strip() for k, v in row.items() if k}
                for row in csv.DictReader(f, skipinitialspace=True)]


# reproduce from searched hyperparameters
def reproduce(csv_path, test_matrices_fn):
    """test_matrices_fn(k, sigma, fold) -> list of (Y, labels) test matrices.

    Returns one dict per csv row, with the per-test-matrix ARIs under
    "test_aris" and their mean under "reproduced_test_ari".
    """
    rows = read_hyperparams(csv_path)

    cache = {}
    print(f"{'method':10} {'k':>2} {'sigma':>5} {'fold':>4}  "
          f"{'reproduced':>10} {'recorded':>10}  diff", flush=True)
    results = []
    for row in rows:
        k, sigma, fold = int(row["k"]), float(row["sigma"]), int(row["fold"])
        key = (k, sigma, fold)
        if key not in cache:
            cache[key] = test_matrices_fn(k, sigma, fold)
        aris = run_row_aris(row, cache[key])
        reproduced = float(np.mean(aris))
        recorded = float(row["test_ari"])
        print(f"{row['method']:10} {k:>2} {sigma:>5} {fold:>4}  "
              f"{reproduced:>10.4f} {recorded:>10.4f}  {reproduced - recorded:+.4f}",
              flush=True)
        results.append({**row, "test_aris": aris, "reproduced_test_ari": reproduced})
    return results


# std and difference-of-means p-values, per (k, sigma)
def mean_std_pvalues(results, ours="WTV-SSC"):
    """Pool each method's per-matrix test ARIs over folds per (k, sigma) and
    print mean, std (ddof=1, across test matrices) and the two-sided Welch
    t-test p-value (difference of means, unequal variances) of `ours` vs each
    other method."""
    pooled = defaultdict(lambda: defaultdict(list))
    for r in results:
        pooled[(int(r["k"]), float(r["sigma"]))][r["method"]].extend(r["test_aris"])

    print(f"\n{'method':10} {'k':>2} {'sigma':>5} {'n':>3}  "
          f"{'mean':>6} {'std':>6}  p (Welch t vs {ours})", flush=True)
    for (k, sigma), cell in sorted(pooled.items()):
        for method, aris in cell.items():
            p = ("" if method == ours else
                 f"{ttest_ind(cell[ours], aris, equal_var=False).pvalue:.2g}")
            print(f"{method:10} {k:>2} {sigma:>5} {len(aris):>3}  "
                  f"{np.mean(aris):>6.3f} {np.std(aris, ddof=1):>6.3f}  {p}",
                  flush=True)

