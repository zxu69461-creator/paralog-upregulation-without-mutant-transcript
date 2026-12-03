"""Shared statistic for the decisive tests (notes/D_tests_operational_2026-11-30.md, 'common conventions')."""
import numpy as np, pandas as pd

BINS = [50, 70, 101]; LAB = ['50-70', '>=70']


def add_bin(d):
    d = d[d.pid_max >= 50].copy()
    d['bin'] = pd.cut(d.pid_max, BINS, labels=LAB, right=False)
    return d


def group_table(d, group, key='sym'):
    """share of paralogs in the top / bottom 5% per group and identity stratum"""
    g = d.groupby([group, 'bin'], observed=True).agg(n=('pct', 'size'), targets=(key, 'nunique'),
                                                    top5=('pct', lambda x: (x > 0.95).mean()),
                                                    bottom5=('pct', lambda x: (x < 0.05).mean()),
                                                    mean_rank=('pct', 'mean')).reset_index()
    a = d.groupby(group, observed=True).agg(n=('pct', 'size'), targets=(key, 'nunique'),
                                           top5=('pct', lambda x: (x > 0.95).mean()),
                                           bottom5=('pct', lambda x: (x < 0.05).mean()),
                                           mean_rank=('pct', 'mean')).reset_index()
    a['bin'] = 'all>=50'
    return pd.concat([g, a], ignore_index=True)


def _strat_diff(d, group, a, b, col):
    """difference a - b in the share with col True, stratified by identity bin, weights = strata sizes of the smaller group"""
    na, nb = (d[group] == a).sum(), (d[group] == b).sum()
    small = a if na <= nb else b
    w = d[d[group] == small].bin.value_counts(normalize=True)
    tot = 0.0; wsum = 0.0
    for s, ws in w.items():
        xa = d[(d[group] == a) & (d.bin == s)][col]; xb = d[(d[group] == b) & (d.bin == s)][col]
        if len(xa) == 0 or len(xb) == 0: continue
        tot += ws * (xa.mean() - xb.mean()); wsum += ws
    return tot / wsum if wsum > 0 else np.nan


def contrast(d, group, a, b, key='sym', n_boot=2000, seed=20261130):
    """stratified difference in top-5% share (a - b) with a target-clustered bootstrap; same for bottom 5%"""
    d = d[d[group].isin([a, b])].copy()
    d['top'] = d.pct > 0.95; d['bot'] = d.pct < 0.05
    est_top = _strat_diff(d, group, a, b, 'top'); est_bot = _strat_diff(d, group, a, b, 'bot')
    rng = np.random.default_rng(seed)
    keys = d[key].unique(); idx = {k: v for k, v in d.groupby(key).indices.items()}
    arr_top = []; arr_bot = []
    for _ in range(n_boot):
        samp = rng.choice(keys, len(keys), replace=True)
        rows = np.concatenate([idx[k] for k in samp]); x = d.iloc[rows]
        arr_top.append(_strat_diff(x, group, a, b, 'top')); arr_bot.append(_strat_diff(x, group, a, b, 'bot'))
    lo, hi = np.nanpercentile(arr_top, [2.5, 97.5]); lob, hib = np.nanpercentile(arr_bot, [2.5, 97.5])
    return dict(contrast=f'{a} minus {b}', n_a=int((d[group] == a).sum()), n_b=int((d[group] == b).sum()),
                targets_a=int(d[d[group] == a][key].nunique()), targets_b=int(d[d[group] == b][key].nunique()),
                diff_top5=est_top, ci_lo=lo, ci_hi=hi, diff_bottom5=est_bot, bottom_ci_lo=lob, bottom_ci_hi=hib)
