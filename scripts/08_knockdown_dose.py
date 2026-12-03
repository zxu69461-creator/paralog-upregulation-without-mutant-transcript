"""Exploratory (not prespecified, 2026-11-30): in CRISPRi data, which leave no mutant transcript, is paralog upregulation
present at all, and does it grow with the depth of target knockdown? Excess over 5% with target-clustered bootstrap."""
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
import numpy as np, pandas as pd
from rdata.proj import Project
P = Project(__file__)

def excess(d, key, n_boot=2000, seed=1):
    top = (d.pct > 0.95).values.astype(float); keys = d[key].values; uk = np.unique(keys); idx = pd.Series(np.arange(len(d))).groupby(keys).apply(lambda x: x.values)
    rng = np.random.default_rng(seed); bs = []
    for _ in range(n_boot):
        rows = np.concatenate([idx[k] for k in rng.choice(uk, len(uk), replace=True)]); bs.append(top[rows].mean())
    return dict(n=len(d), targets=len(uk), top5=top.mean(), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5), bottom5=(d.pct < 0.05).mean())

with P.run(__file__, params={'status': 'exploratory'}) as run:
    with P.connect(read_only=True) as c:
        k = c.execute("select * from d3_replogle_pairs").df(); t = c.execute("select * from probe_kd_pairs").df(); m = c.execute("select * from probe_ko_pairs where not same_chr").df()
    out = []
    for name, d, key in [('K562 CRISPRi (Replogle)', k, 'target_ens'), ('CD4 T CRISPRi (Zhu)', t, 'sym'), ('knockout mice (compendium)', m, 'sym')]:
        for lab, lo, hi in [('<30', 0, 30), ('30-50', 30, 50), ('50-70', 50, 70), ('>=70', 70, 101), ('>=50', 50, 101)]:
            x = d[(d.pid_max >= lo) & (d.pid_max < hi)]
            if len(x): out.append(dict(dataset=name, identity=lab, **excess(x, key)))
    out = pd.DataFrame(out); run.table('x_excess_by_dataset', out, note='exploratory: top-5% share of paralogs with target-clustered 95% CI, three datasets')
    print(out.round(3).to_string(index=False))
    # dose: depth of knockdown
    dose = []
    kk = k[k.pid_max >= 50].copy(); kk['depth'] = pd.cut(-kk.target_pct_expr, [-1, 0.5, 0.8, 0.9, 1.01], labels=['<50%', '50-80%', '80-90%', '>=90%'])
    for lab, x in kk.groupby('depth', observed=True): dose.append(dict(dataset='K562 CRISPRi (Replogle)', knockdown=str(lab), **excess(x, 'target_ens')))
    tt = t[t.pid_max >= 50].copy(); tt['depth'] = pd.qcut(-tt.ontarget_z, 4, labels=['weakest quarter', 'Q2', 'Q3', 'strongest quarter'])
    for lab, x in tt.groupby('depth', observed=True): dose.append(dict(dataset='CD4 T CRISPRi (Zhu)', knockdown=str(lab), **excess(x, 'sym')))
    dose = pd.DataFrame(dose); run.table('x_knockdown_dose', dose, note='exploratory: paralog top-5% share (identity >= 50%) by depth of CRISPRi knockdown')
    print(dose.round(3).to_string(index=False))
P.manifest()
