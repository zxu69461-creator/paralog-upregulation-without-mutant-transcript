"""Gene-wise calibration of perturbation x gene effect matrices and within-row percentiles (D3x rules,
notes/D_tests_operational_2026-11-30.md). NaN-aware version of the transform lane A wrote (scripts/nuclease/recentre.py)."""
import numpy as np
from scipy.stats import rankdata


def genewise_stats(E, ref, chunk=500):
    """per gene: median and 1.4826 x MAD over the reference rows (standard deviation where the MAD is zero)"""
    idx = np.where(np.asarray(ref))[0]; n = E.shape[1]
    med = np.empty(n, np.float32); sc = np.empty(n, np.float32)
    for s in range(0, n, chunk):
        R = np.asarray(E[idx, s:s + chunk], dtype=np.float32)
        with np.errstate(all='ignore'):
            m = np.nanmedian(R, axis=0); d = np.nanmedian(np.abs(R - m), axis=0) * 1.4826
            flat = ~(d > 0)
            if flat.any(): d[flat] = np.nanstd(R[:, flat], axis=0, ddof=1)
        med[s:s + chunk] = m; sc[s:s + chunk] = d
    return med, sc


def apply_stats(X, med, sc):
    X = np.asarray(X, dtype=np.float32); good = sc > 0
    with np.errstate(all='ignore'):
        Z = (X - med) / np.where(good, sc, 1.0)
    Z[:, ~good & np.isfinite(med)] = np.where(np.isfinite(X[:, ~good & np.isfinite(med)]), 0.0, np.nan)
    return Z


def row_pct(X, mask=None):
    """percentile (0..1, average rank for ties) of each finite entry within its row, among the columns in mask"""
    X = np.asarray(X, dtype=np.float32); P = np.full(X.shape, np.nan, np.float32)
    cols = np.arange(X.shape[1]) if mask is None else np.where(mask)[0]
    for i in range(X.shape[0]):
        x = X[i, cols]; f = np.isfinite(x); n = int(f.sum())
        if n < 100: continue
        P[i, cols[f]] = (rankdata(x[f]) - 1) / (n - 1)
    return P
