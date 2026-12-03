"""Summaries computed for the figures only (2026-12-02, after the text; all descriptive and post hoc, same definitions as script 13):
(a) share of pairs upregulated in the held-out CRISPRi screen by the number of other screens in which the pair is upregulated
    (pairs measured in at least two other screens; 0, 1, 2, 3, 4 or more), with a target-clustered bootstrap interval;
(b) the same number of other screens used as a score for upregulation in the held-out screen: area under the ROC curve per screen;
(c) number of screens in which each of the pairs measured in at least three screens is upregulated, against the number expected
    if a pair were upregulated in each screen independently at that screen's own rate (20,000 permutations of the hit labels within
    each screen)."""
import sys
import numpy as np, pandas as pd
from rdata.proj import Project

P = Project(__file__); SEED = 20261130; NB = 2000
with P.run(__file__, params={'definitions': 'as script 13 (hit = paralog in the top 5% of any primary row of that target)', 'bootstrap': f'{NB} resamples of targets, seed {SEED}', 'status': 'post hoc, figures only'}) as run:
    con = P.connect(); pairs = con.execute('select target_ens, pg, atlas, hit from crispri_atlas_pairs').df(); con.close()
    W = pairs.pivot_table(index=['target_ens', 'pg'], columns='atlas', values='hit', aggfunc='max').astype(float); atl = list(W.columns)
    long = []
    for a in atl:
        oth = W.drop(columns=a); meas = oth.notna().sum(1); hits = (oth > 0).sum(1); here = W[a]; ok = here.notna() & (meas >= 2)
        long.append(pd.DataFrame({'atlas': a, 'target_ens': here.index.get_level_values(0)[ok], 'pg': here.index.get_level_values(1)[ok], 'k': hits[ok].values, 'hit': (here[ok] > 0).values.astype(int)}))
    L = pd.concat(long, ignore_index=True); L['kc'] = L.k.clip(upper=4)
    rng = np.random.default_rng(SEED); tg = L.target_ens.unique(); idx = {t: g.index.values for t, g in L.groupby('target_ens')}
    dose = []
    for kc, g in L.groupby('kc'):
        st = g.groupby('target_ens').hit.agg(['sum', 'size']); b = []
        for _ in range(NB):
            i = rng.integers(0, len(st), len(st)); b.append(st['sum'].values[i].sum() / st['size'].values[i].sum())
        dose.append(dict(other_screens=('4 or more' if kc == 4 else str(int(kc))), k=int(kc), pair_screens=len(g), hit=int(g.hit.sum()), share=g.hit.mean(), ci_lo=float(np.quantile(b, 0.025)), ci_hi=float(np.quantile(b, 0.975)), targets=g.target_ens.nunique()))
    dose = pd.DataFrame(dose)
    roc = []; curves = []
    for a, g in L.groupby('atlas'):
        pos, neg = g.k[g.hit == 1].values, g.k[g.hit == 0].values
        auc = ((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg))
        roc.append(dict(atlas=a, pairs=len(g), upregulated=len(pos), auc=float(auc)))
        for t in sorted(set(g.k)) + [g.k.max() + 1]:
            curves.append(dict(atlas=a, threshold=int(t), tpr=float((pos >= t).mean()), fpr=float((neg >= t).mean())))
    roc = pd.DataFrame(roc); curves = pd.DataFrame(curves)
    S = W[W.notna().sum(1) >= 3]; obs = (S > 0).sum(1).value_counts().sort_index()
    rate = {a: (W[a] > 0).sum() / W[a].notna().sum() for a in atl}; M = S.notna().values; pr = np.array([rate[a] for a in atl]); sim = np.zeros(9)
    R = 20000
    for _ in range(R):
        h = ((rng.random(M.shape) < pr[None, :]) & M).sum(1); sim += np.bincount(h, minlength=9)[:9]
    dist = pd.DataFrame({'screens_hit': range(9), 'pairs': [int(obs.get(i, 0)) for i in range(9)], 'expected': sim / R})
    run.table('crispri_recurrence_dose', dose, note='figures only, post hoc: share of pairs upregulated in the held-out screen by the number of other screens in which the pair is upregulated (pairs measured in at least two others)')
    run.table('crispri_recurrence_roc', roc, note='figures only, post hoc: AUC of the number of other screens with upregulation as a score for upregulation in the held-out screen')
    run.table('crispri_recurrence_roc_curves', curves, note='figures only: ROC points behind crispri_recurrence_roc')
    run.table('crispri_hit_count_dist', dist, note='figures only, post hoc: pairs measured in >= 3 screens by the number of screens with upregulation, and the number expected if screens were independent')
    print(dose.round(3).to_string(index=False)); print(roc.round(3).to_string(index=False)); print(dist.round(1).to_string(index=False))
    print('check vs text: k>=2', int(L.hit[L.k >= 2].sum()), int((L.k >= 2).sum()), ' k=0', int(L.hit[L.k == 0].sum()), int((L.k == 0).sum()))
