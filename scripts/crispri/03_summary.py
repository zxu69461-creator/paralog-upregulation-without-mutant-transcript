#!/usr/bin/env python3
"""Per-dataset QC summary of the CRISPRi matrices (counts behind the filters, on-target knockdown, effect-sign sanity check)
and the cross-dataset ruler table. Reads work/crispri/*/ only; writes work/crispri/ruler/{qc.tsv,ruler_all.tsv}."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

W = Path(__file__).resolve().parents[2] / 'work' / 'crispri'; OUTR = W / 'ruler'
ORDER = ['replogle_k562_gwps', 'replogle_k562_essential', 'replogle_rpe1_essential', 'nadig_hepg2', 'nadig_jurkat', 'xatlas_hct116', 'xatlas_hek293t', 'kolf_ipsc']
names = [n for n in ORDER if (W / n / 'effect_f16.npy').exists()]
qc = []; tabs = []
for n in names:
    d = W / n; rows = pd.read_csv(d / 'rows.tsv', sep='\t'); genes = pd.read_csv(d / 'genes.tsv', sep='\t'); E = np.load(d / 'effect_f16.npy', mmap_mode='r')
    assert E.shape == (len(rows), len(genes))
    man = json.loads((d / 'manifest.json').read_text())
    t = rows[(~rows.is_control.astype(bool)) & rows.target_ensembl.notna()]
    expr = t.control_expr >= 0.1
    qc.append(dict(dataset=n, cell=t.cell_type.iloc[0], perturbations=len(t), targets=t.target_ensembl.nunique(), genes=len(genes), median_cells=float(t.n_cells.median()),
                   target_expressed=int(expr.sum()), residual_le_half_among_expressed=int((expr & (t.on_target_effect <= 0.5)).sum()), cells_ge10=int((t.n_cells >= 10).sum()),
                   primary=int(t.primary.astype(bool).sum()), median_residual_expressed=float(t.on_target_effect[expr].median()),
                   median_residual_primary=float(t.on_target_effect[t.primary.astype(bool)].median()), on_target_z_median_primary=float(t.on_target_z[t.primary.astype(bool)].median()),
                   on_target_z_negative_share_primary=float((t.on_target_z[t.primary.astype(bool)].dropna() < 0).mean()),
                   random_gene_top5=man.get('calibration', {}).get('random_gene_top5_share'), calibration_pass=man.get('calibration', {}).get('pass_4_to_6_percent')))
    f = OUTR / f'{n}.tsv'
    if f.exists(): tabs.append(pd.read_csv(f, sep='\t'))
q = pd.DataFrame(qc); q.to_csv(OUTR / 'qc.tsv', sep='\t', index=False)
if tabs: pd.concat(tabs).to_csv(OUTR / 'ruler_all.tsv', sep='\t', index=False)
pd.set_option('display.width', 250)
print(q.round(4).T.to_string())
if '--check-overlap' in sys.argv:          # sanity check: the same targets in two screens should give more similar profiles than random targets
    def load(n):
        r = pd.read_csv(W / n / 'rows.tsv', sep='\t'); g = pd.read_csv(W / n / 'genes.tsv', sep='\t'); e = np.load(W / n / 'effect_f16.npy', mmap_mode='r')
        return r, g, e
    ref = 'replogle_k562_gwps'; ra, ga, Ea = load(ref); out = []
    first = ra[ra.primary].reset_index().drop_duplicates(subset=['target_ensembl']).set_index('target_ensembl')['index']
    for n in [x for x in names if x != ref]:
        rb, gb, Eb = load(n)
        common = sorted(set(ga.ensembl_gene) & set(gb.ensembl_gene)); ia = pd.Index(ga.ensembl_gene).get_indexer(common); ib = pd.Index(gb.ensembl_gene).get_indexer(common)
        m = [(i, int(first[t])) for i, t in zip(rb.index[rb.primary], rb.target_ensembl[rb.primary]) if t in first.index]
        rng = np.random.default_rng(0)
        if len(m) > 2500: m = [m[k] for k in rng.choice(len(m), 2500, replace=False)]
        pool = [b for _, b in m]; same = []; rand = []
        for i, j in m:
            x = np.asarray(Eb[i], np.float32)[ib]; y = np.asarray(Ea[j], np.float32)[ia]; z = np.asarray(Ea[int(rng.choice(pool))], np.float32)[ia]
            f = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
            same.append(np.corrcoef(x[f], y[f])[0, 1]); rand.append(np.corrcoef(x[f], z[f])[0, 1])
        out.append(dict(dataset=n, versus=ref, shared_primary_targets=len(m), shared_genes=len(common), median_r_same_target=float(np.median(same)),
                        median_r_random_target=float(np.median(rand)), share_same_above_random=float(np.mean(np.array(same) > np.array(rand)))))
    o = pd.DataFrame(out); o.to_csv(OUTR / 'cross_screen_check.tsv', sep='\t', index=False); print(o.round(3).to_string(index=False))
