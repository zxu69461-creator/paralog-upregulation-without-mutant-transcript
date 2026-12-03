"""Matched reference for the CD4+ T cell CRISPRi screen (added 2026-12-03 for Additional file 1, Table S1, where the column was empty).
Same definition as for the other screens and for the mouse series (script 01): for every target-paralog observation, the frequency
with which the paralog gene ranks in the top 5% among the contrasts of unrelated targets (neither that gene nor one of its paralogs,
on any chromosome), averaged over the observations of an identity class. Contrasts, ranks and the observation table are those of
script 01 (table probe_kd_pairs); nothing else is changed."""
import sys
import duckdb, numpy as np, pandas as pd
from rdata.proj import Project

P = Project(__file__); RAW = P.root / 'raw' / 'ensembl_paralogs_jun2026'
FD = 'data/foundations'
BINS = [0, 30, 50, 70, 101]; LAB = ['<30', '30-50', '50-70', '>=70']
with P.run(__file__, params={'reference': 'top-5% share of the same paralog gene under contrasts of unrelated targets', 'status': 'post hoc, table completion'}) as run:
    with P.connect(read_only=True) as c: o = c.execute('select * from probe_kd_pairs').df()
    c2 = duckdb.connect(); c2.execute(f"attach '{FD}/foundations.duckdb' as fd (read_only)")
    genes = c2.execute('select gene_idx, gene_id from fd.cd4t_perturb_genes order by gene_idx').df(); gidx = dict(zip(genes.gene_id, genes.gene_idx))
    ct = c2.execute("select contrast_idx, target_contrast ens, ontarget_effect_size oes, ontarget_significant sig from fd.cd4t_perturb_contrasts").df()
    ct = ct[ct.sig & (ct.oes < 0)].reset_index(drop=True)
    assert set(o.contrast_idx) <= set(ct.contrast_idx), 'observations outside the contrasts of script 01'
    par = pd.read_csv(RAW / 'hsapiens_paralogs_protein_coding.tsv.gz', sep='\t', header=None, names=['g', 'pg', 'id1', 'id2', 'type', 'lca']).dropna(subset=['pg'])
    rel = par.groupby('pg').g.apply(set).to_dict()                          # for a paralog gene: every gene it is a paralog of
    Z = np.load(f'{FD}/arrays/cd4t_perturb_zscore_f16.npy', mmap_mode='r')
    pgs = sorted(set(o.pg)); col = np.array([gidx[g] for g in pgs]); hit = np.zeros((len(ct), len(pgs)), dtype=bool)
    for i, ci in enumerate(ct.contrast_idx.values):
        z = np.asarray(Z[ci], dtype=np.float32); rk = z.argsort().argsort() / (len(z) - 1); hit[i] = rk[col] > 0.95
    tens = ct.ens.values; ref = {}
    for j, g in enumerate(pgs):
        keep = ~np.isin(tens, list(rel.get(g, set()) | {g})); ref[g] = hit[keep, j].mean()
    o['ref'] = o.pg.map(ref); o['identity'] = pd.cut(o.pid_max, BINS, labels=LAB, right=False).astype(str)
    out = []
    for k, x in list(o.groupby('identity')) + [('>=50', o[o.pid_max >= 50])]:
        out.append(dict(dataset='CD4 T CRISPRi (Zhu)', identity=k, n=len(x), targets=x.sym.nunique(), top5=(x.pct > 0.95).mean(), matched_null_top5=x.ref.mean()))
    out = pd.DataFrame(out); run.table('cd4t_matched_reference', out, note='post hoc 2026-12-03: matched reference of the CD4+ T cell CRISPRi screen by identity class (same definition as the other screens)')
    print(out.round(4).to_string(index=False)); print('contrasts', len(ct), 'paralog genes', len(pgs))
