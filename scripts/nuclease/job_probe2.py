"""Colab phase 1b: (a) re-export the merged day-14 Seurat object combining all of its counts layers (the first export only
returned one layer); (b) inspect fields needed to define cell assignment in GSE250558, Memento, Shifrut and Datlinger.
No effect is computed."""
import os, re, json, time, tarfile, subprocess, collections
from pathlib import Path
import numpy as np, pandas as pd, h5py, anndata as ad

W = Path('/content/work'); OUT = Path(os.environ.get('OUT_DIR', './out')); OUT.mkdir(parents=True, exist_ok=True)
def log(*a): print(time.strftime('%H:%M:%S'), *a, flush=True)
def need(c, m):
    if not c: raise RuntimeError(m)

R = r'''source("/content/work/setup.R")
suppressMessages({library(SeuratObject); library(Matrix)})
obj <- readRDS("/content/work/K562_Day14.Rds"); out <- "/content/work/seurat_K562_Day14"
ls <- grep("^counts", Layers(obj[["RNA"]]), value=TRUE); cat("layers:", paste(Layers(obj[["RNA"]]), collapse=","), "\n")
parts <- lapply(ls, function(l) as(LayerData(obj, assay="RNA", layer=l), "CsparseMatrix"))
for (k in seq_along(parts)) cat(" ", ls[k], paste(dim(parts[[k]]), collapse=" x "), "\n")
genes <- sort(unique(unlist(lapply(parts, rownames))))
pad <- function(p) { t <- as(p, "TsparseMatrix"); sparseMatrix(i=match(rownames(p), genes)[t@i + 1L], j=t@j + 1L, x=t@x, dims=c(length(genes), ncol(p)), dimnames=list(genes, colnames(p))) }
m <- do.call(cbind, lapply(parts, pad))
stopifnot(ncol(m) == ncol(obj), !anyDuplicated(colnames(m)), setequal(colnames(m), colnames(obj)), sum(m) == sum(sapply(parts, sum)), all(m@x == round(m@x)))
d <- file.path(out, "RNA")
writeBin(as.integer(m@x), file.path(d, "x.i32"), size=4); writeBin(as.integer(m@i), file.path(d, "i.i32"), size=4); writeBin(as.numeric(m@p), file.path(d, "p.f64"), size=8)
writeLines(rownames(m), file.path(d, "features.txt")); writeLines(colnames(m), file.path(d, "cells.txt"))
writeLines(as.character(c(nrow(m), ncol(m), length(m@x))), file.path(d, "dim.txt"))
cat("exported", nrow(m), ncol(m), length(m@x), "\n")
'''
(W / 'export_day14.R').write_text(R)
r = subprocess.run(['Rscript', str(W / 'export_day14.R')], capture_output=True, text=True)
log(r.stdout[-2000:]); need(r.returncode == 0, 'day14 export failed: ' + r.stderr[-3000:])
out = dict(day14=r.stdout[-2000:])
for d in ['K562_Day4', 'K562_Day7', 'K562_Day10', 'K562_Day14', 'A549_Day7']:
    p = W / f'seurat_{d}'; nf, nc, nnz = (int(x) for x in (p / 'RNA' / 'dim.txt').read_text().split())
    md = pd.read_csv(p / 'meta.tsv.gz', sep='\t', low_memory=False)
    suf = md.cell.astype(str).str.extract(r'_(\d+)$')[0].fillna('none')
    out[d] = dict(features=nf, cells=nc, meta_rows=len(md), suffix=suf.value_counts().to_dict(), orig=md['orig.ident'].value_counts().to_dict(),
                  modality=md['modality'].astype(str).value_counts().to_dict(), guide_na=int(md.Guide.isna().sum()),
                  suffix_by_orig={str(k): v for k, v in pd.crosstab(md['orig.ident'], suf).to_dict().items()})
    need(nc == len(md), f'{d}: exported cells {nc} != metadata rows {len(md)}')
    log(d, {k: out[d][k] for k in ['features', 'cells', 'suffix', 'orig', 'guide_na']})

# GSE250558
G = W / 'gse250558'; G.mkdir(exist_ok=True)
with tarfile.open(W / 'GSE250558_RAW.tar') as t: t.extractall(G, filter='data')
g = {}
for p in sorted(G.iterdir()):
    if p.suffix == '.h5':
        with h5py.File(p, 'r') as h:
            m = h['matrix']; ft = [x.decode() for x in m['features']['feature_type'][:]]; nm = [x.decode() for x in m['features']['name'][:]]
            bc = m['barcodes'][:]; data = m['data'][:]
            g[p.name] = dict(shape=[int(x) for x in m['shape'][:]], types=dict(collections.Counter(ft)), names_head=nm[:5], barcodes_head=[x.decode() for x in bc[:3]],
                             total_umi=float(data.sum()), integer=bool(np.all(data[:200000] == np.round(data[:200000]))))
    else:
        d = pd.read_csv(p); g[p.name] = dict(rows=len(d), columns=list(d.columns), head=d.head(3).astype(str).to_dict('records'),
                                             num_features=d.num_features.value_counts().head(8).to_dict() if 'num_features' in d else {})
    log(p.name, json.dumps(g[p.name])[:300])
out['gse250558'] = g
# Memento
a = ad.read_h5ad(W / 'GSE274751_tfko.sng.guides.full.ct.h5ad', backed='r'); v = a.var; o = a.obs
gid = [c for c in v.columns if c.startswith('gene_ids')]
first = v[gid].bfill(axis=1).iloc[:, 0].astype(str)
agree = [(c, int(((v[c].astype(str) != first) & v[c].notna() & (v[c].astype(str) != 'nan')).sum())) for c in gid]
gu = [f'guide{i}_cov' for i in (1, 2, 3, 4)]
gene_of = lambda s: s.astype(str).str.split('.').str[0].where(s.astype(str) != 'nan', '')
M = pd.DataFrame({c: gene_of(o[c]) for c in gu})
ntar = M.apply(lambda r: len(set(r) - {''}), axis=1)
out['memento'] = dict(gene_id_columns=len(gid), disagreements=agree[:20], ids_are_ensg=float(first.str.startswith('ENSG').mean()), var_head=[[str(i), str(x)] for i, x in zip(v.index[:5], first[:5])],
                      distinct_genes_per_cell=ntar.value_counts().to_dict(), wt_cells=int((o.WT.astype(str) == 'T').sum()),
                      wt_guides=o[o.WT.astype(str) == 'T'].guide1_cov.astype(str).value_counts().head(30).to_dict(),
                      wt_multiplet=o[o.WT.astype(str) == 'T'].guide_multiplet_cov.astype(str).value_counts().to_dict(),
                      wt_distinct_genes=ntar[(o.WT.astype(str) == 'T').values].value_counts().to_dict(),
                      guides_of_wt_also_in_nonwt=int(len(set(o[o.WT.astype(str) == 'T'].guide1_cov.astype(str)) & set(o[o.WT.astype(str) != 'T'].guide1_cov.astype(str)))),
                      wt_by_donor=o[o.WT.astype(str) == 'T'].donor.astype(str).value_counts().to_dict(), wt_guides_n=int(o[o.WT.astype(str) == 'T'].guide1_cov.nunique()))
log('memento', json.dumps(out['memento'])[:900])
# Shifrut
a = ad.read_h5ad(W / 'ShifrutMarson2018.h5ad', backed='r'); o = a.obs
out['shifrut'] = dict(multi_examples=o[o.guide_counts.astype(str).isin(['2', '3'])][['guide_id', 'guide_counts', 'target']].astype(str).head(12).to_dict('records'),
                      by_count_target=pd.crosstab(o.guide_counts.astype(str), o.target.astype(str) == 'nan').to_dict().__str__()[:800],
                      single_by_sample_target=pd.crosstab(o[o.guide_counts.astype(str) == '1'].target.astype(str), o[o.guide_counts.astype(str) == '1']['sample'].astype(str)).to_dict().__str__()[:3000],
                      target_na_with_count1=int(((o.guide_counts.astype(str) == '1') & (o.target.astype(str) == 'nan')).sum()),
                      guide_target=o[o.guide_counts.astype(str) == '1'][['guide_id', 'target']].astype(str).drop_duplicates().head(60).values.tolist())
log('shifrut', json.dumps(out['shifrut'])[:900])
for name in ['DatlingerBock2017', 'DatlingerBock2021']:
    o = ad.read_h5ad(W / f'{name}.h5ad', backed='r').obs
    d = dict(columns=list(o.columns), control_rows=o[o.perturbation.astype(str) == 'control'].astype(str).head(4).to_dict('records'),
             treated_rows=o[o.perturbation.astype(str) != 'control'].astype(str).head(4).to_dict('records'),
             nperts_by_control=pd.crosstab(o.nperts.astype(str), o.perturbation.astype(str) == 'control').to_dict().__str__())
    for c in ['replicate', 'sample', 'guide_id', 'target']:
        if c in o: d[f'{c}_by_stim_nunique'] = o.groupby(o.perturbation_2.astype(str), observed=True)[c].nunique().to_dict()
    if 'replicate' in o: d['replicate_by_stim'] = pd.crosstab(o.replicate.astype(str), o.perturbation_2.astype(str)).to_dict().__str__()
    d['control_by_stim'] = o[o.perturbation.astype(str) == 'control'].perturbation_2.astype(str).value_counts().to_dict()
    if 'target' in o: d['target_of_controls'] = o[o.perturbation.astype(str) == 'control'].target.astype(str).value_counts().head(5).to_dict()
    out[name] = d; log(name, json.dumps(d)[:900])
json.dump(out, open(OUT / 'probe2.json', 'w'), indent=1, default=str)
log('done')
