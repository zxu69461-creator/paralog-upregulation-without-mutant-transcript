"""Post hoc explorations after D1r (notes/D_tests_operational_2026-11-30.md, 'D1r 之后的事后探索', thresholds fixed before computing):
E1 residual target level within the no-transcript group; E2 transcript-bearing germline knockouts by residual level; E3 leave one target out."""
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
import numpy as np, pandas as pd, importlib.util
from rdata.proj import Project

P = Project(__file__)
SEED = 20261130; NB = 2000


def excess(x, label, key='sym'):
    top = (x.pct > 0.95).values.astype(float); nul = x.null_top5.values
    uk, inv = np.unique(x[key].values, return_inverse=True)
    st = np.zeros(len(uk)); sn = np.zeros(len(uk)); cn = np.zeros(len(uk))
    np.add.at(st, inv, top); np.add.at(sn, inv, nul); np.add.at(cn, inv, 1)
    rng = np.random.default_rng(SEED); bt = []; bs = []
    for _ in range(NB):
        i = rng.integers(0, len(uk), len(uk)); n = cn[i].sum(); bt.append(st[i].sum() / n); bs.append((st[i].sum() - sn[i].sum()) / n)
    return dict(group=label, n=len(x), series=x.gse.nunique(), targets=len(uk), top5=top.mean(), top5_lo=np.percentile(bt, 2.5), top5_hi=np.percentile(bt, 97.5),
                matched_null=nul.mean(), excess=top.mean() - nul.mean(), excess_lo=np.percentile(bs, 2.5), excess_hi=np.percentile(bs, 97.5),
                median_target_log2fc=x.drop_duplicates(['gse', 'sym']).target_logfc.median())


with P.run(__file__, params={'post_hoc': True, 'E1_threshold': 0.03, 'E2_threshold': 0.5, 'n_boot': NB, 'seed': SEED}) as run:
    with P.connect(read_only=True) as c:
        d = c.execute("select o.*, s.gene_ratio from d1r_obs o join d1r_series_groups s using(gse, sym)").df()
    nt = d[d.grp == 'no_transcript']
    out = [excess(nt, 'E1 no-transcript group, all'),
           excess(nt[nt.gene_ratio < 0.03], 'E1 no-transcript, target below 3% of control'),
           excess(nt[nt.gene_ratio >= 0.03], 'E1 no-transcript, target 3-15% of control'),
           excess(nt[(nt.gene_ratio < 0.03) & (nt.loss == 'germline')], 'E1 no-transcript, below 3%, germline only')]
    g = d[d.loss == 'germline']
    out += [excess(g[g.grp == 'no_transcript'], 'E2 germline: no transcript'),
            excess(g[(g.read_class == 'exon_loss') & (g.gene_ratio < 0.5)], 'E2 germline: exon loss, target below half of control'),
            excess(g[(g.read_class == 'exon_loss') & (g.gene_ratio >= 0.5)], 'E2 germline: exon loss, target at least half of control'),
            excess(g[g.read_class == 'intact'], 'E2 germline: transcript intact by reads')]
    out.append(excess(nt[nt.sym != 'Actb'], 'E3 no-transcript group without Actb'))
    loo = []
    for t in nt.sym.unique():
        x = nt[nt.sym != t]; loo.append((t, (x.pct > 0.95).mean() - x.null_top5.mean()))
    loo = pd.DataFrame(loo, columns=['dropped_target', 'excess']).sort_values('excess')
    out = pd.DataFrame(out)
    run.table('d1r_posthoc', out, note='post hoc after D1r: residual target level (E1), transcript-bearing germline knockouts by residual level (E2), no-transcript group without Actb (E3)')
    run.table('d1r_leave_one_target_out', loo, note='post hoc E3: excess of the no-transcript group over the matched null after dropping one target at a time')
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
    print(out.round(3).to_string(index=False)); print('leave-one-out excess: min', loo.head(3).round(3).to_dict('records'), 'max', loo.tail(1).round(3).to_dict('records'))
