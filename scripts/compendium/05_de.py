"""Differential expression for the analysed contrasts, from ARCHS4 counts (local copy of the 2026-11-06 release).
Per contrast: raw gene counts of the knockout and control samples -> genes kept when CPM >= 1 in at least (smaller group size)
samples -> limma-voom with TMM normalisation, design ~ group -> moderated t, log2 fold change (knockout minus control), P and BH FDR.
The R step runs once over all contrasts (scripts/05_de.R). Results go to the parquet table de_genes (one row per contrast x gene).
Usage: 05_de.py --set pilot [--h5 PATH]"""
import argparse, json, subprocess, sys
from pathlib import Path
import duckdb, h5py, numpy as np, pandas as pd
from rdata.proj import Project
ap = argparse.ArgumentParser(); ap.add_argument('--set', default='pilot')
ap.add_argument('--h5', default='data/raw/ARCHS4_mouse_v2/mouse_gene_v2_20261106.h5')
ap.add_argument('--remote', action='store_true', help='read sample columns from the published file over HTTP (same release) while the local copy downloads'); a = ap.parse_args()
P = Project(__file__); W = P.root / 'work' / 'de' / a.set; W.mkdir(parents=True, exist_ok=True)
with P.run(__file__, params={'set': a.set, 'method': 'limma-voom TMM, CPM>=1 in >= smaller group'}) as run:
    run.input('ARCHS4_mouse_v2', path=a.h5 if not a.remote else None, url='https://s3.k8s.maayanlab.cloud/archs4/files/mouse_gene_v2.latest.h5')
    c = duckdb.connect(str(P.db), read_only=True)
    ct = c.execute('select gse, knockout, control from contrasts where analysed and "set" = ?', [a.set]).df()
    gsm = dict(c.execute("select geo_accession, a4_index from a4_samples").fetchall()); c.close()
    if a.remote:
        sys.path.insert(0, str(P.root / 'scripts')); import a4read; f = a4read.opener()
    else: f = h5py.File(a.h5, 'r')
    X = f['data/expression']; manifest = []
    for r in ct.itertuples():
        ko, wt = json.loads(r.knockout), json.loads(r.control); idx = [gsm[x] for x in ko + wt]; out = W / f'{r.gse}.tsv'
        if out.exists(): manifest.append({'gse': r.gse, 'file': str(out), 'n_ko': len(ko), 'n_ctrl': len(wt)}); continue
        order = np.argsort(idx); M = X[:, sorted(idx)][:, np.argsort(order)]          # h5py needs increasing indices
        pd.DataFrame(M, columns=ko + wt).to_csv(out, sep='\t', index_label='a4_gene_index')
        manifest.append({'gse': r.gse, 'file': str(out), 'n_ko': len(ko), 'n_ctrl': len(wt)})
    pd.DataFrame(manifest).to_csv(W / 'manifest.tsv', sep='\t', index=False)
    r = subprocess.run(['Rscript', str(P.root / 'scripts' / '05_de.R'), str(W / 'manifest.tsv'), str(W / 'de_all.tsv')], capture_output=True, text=True)
    if r.returncode != 0: sys.exit(r.stderr[-2000:])
    de = pd.read_csv(W / 'de_all.tsv', sep='\t'); de['set'] = a.set
    run.parquet(f'de_genes_{a.set}', de, note=f'limma-voom differential expression (knockout minus control) for the analysed contrasts of the {a.set} set, one row per contrast x expressed gene')
    print('contrasts', de.gse.nunique(), '| rows', len(de), '| median genes per contrast', int(de.groupby('gse').size().median()), '| median FDR<0.05 per contrast', int(de[de.fdr < 0.05].groupby('gse').size().reindex(de.gse.unique()).fillna(0).median()))
P.manifest()
