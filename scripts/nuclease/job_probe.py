"""Colab phase 1 (lane nuclease): download the candidate datasets of notes/nuclease.md section 2 onto the VM, verify them,
report their structure (fields, target and control counts - no effect is computed) and export the Seurat objects to flat files.
Files stay in /content/work for the processing phase. Fails if any download or export fails."""
import os, re, sys, json, time, gzip, hashlib, subprocess, tarfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd

OUT = Path(os.environ.get('OUT_DIR', './out')); OUT.mkdir(parents=True, exist_ok=True)
W = Path(os.environ.get('WORK_DIR', '/content/work')); W.mkdir(parents=True, exist_ok=True)
def log(*a): print(time.strftime('%H:%M:%S'), *a, flush=True)
def need(c, m):
    if not c: raise RuntimeError(m)
def digest(p, algo='md5'):
    h = hashlib.new(algo)
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()

Z1 = 'https://zenodo.org/records/20722064/files/{}?download=1'; Z2 = 'https://zenodo.org/records/13350497/files/{}?download=1'
G = 'https://ftp.ncbi.nlm.nih.gov/geo/series/{}nnn/{}/suppl/{}'
files = []   # (name, url, size or None, md5 or None)
for n, s, m in [('K562_Day14.Rds', 1056169899, '569ee8cbcc912ddc3cf244948d027bd7'), ('K562_Day10.Rds', 859789041, '3757462a23c17466d8ec22600fce3685'),
                ('K562_Day4.Rds', 321226348, '6597672c4b5741afd74d2a2fd9581579'), ('K562_Day7.Rds', 477671755, '488ee1bb006d80e7ef9224a055af1e70'),
                ('A549_Day7.Rds', 1553188852, 'da760a4ea01723a1d460988237de62a0')]:
    files.append((n, Z1.format(n), s, m))
for n, s, m in [('DixitRegev2016_K562_TFs_13_days.h5ad', 121166672, 'b594d224cf17b268cd7e02efc976cea7'), ('DixitRegev2016_K562_TFs_High_MOI.h5ad', 319735470, 'b77c2249b7069b16f91f7384a88c39b1'),
                ('DixitRegev2016_K562_TFs_7_days.h5ad', 256685252, 'b4fb773a3b3857a8ee471d6d2f5221e0'), ('ShifrutMarson2018.h5ad', 871481676, '813253590e31611560045333b7ffb637'),
                ('DatlingerBock2017.h5ad', 39085166, 'c797d8e0320afcc0cc2a94e94805b142'), ('DatlingerBock2021.h5ad', 33600780, '5cfbcb4770e9c859a07b2cc44fd12066')]:
    files.append((n, Z2.format(n), s, m))
for acc, n in [('GSE171677', 'GSE171677_RNA_UMI_dedup_counts.txt.gz'), ('GSE271788', 'GSE271788_dedup_counts.txt.gz'), ('GSE274751', 'GSE274751_tfko.sng.guides.full.ct.h5ad'),
               ('GSE250558', 'GSE250558_RAW.tar'), ('GSE250558', 'GSE250558_all_results_combined.tsv.gz'), ('GSE250558', 'GSE250558_feature_ref.csv.gz')]:
    files.append((n, G.format(acc[:-3], acc, n), None, None))

def server_length(url):
    for i in range(5):
        r = subprocess.run(['curl', '-sSIL', '--max-time', '120', url], capture_output=True, text=True)
        L = re.findall(r'(?im)^content-length:\s*(\d+)', r.stdout)
        if r.returncode == 0 and L: return int(L[-1])
        time.sleep(5 * (i + 1))
    raise RuntimeError('no Content-Length for ' + url)
def fetch(item):
    name, url, size, md5 = item; p = W / name
    n = size if size else server_length(url)
    for i in range(8):
        if p.exists() and p.stat().st_size == n: break
        if p.exists() and p.stat().st_size > n: p.unlink()
        r = subprocess.run(['curl', '-sSL', '--fail', '--retry', '3', '-C', '-', '--max-time', '3000', '-o', str(p), url])
        if not (p.exists() and p.stat().st_size == n): log('retry', name, r.returncode, p.stat().st_size if p.exists() else 0, '/', n); time.sleep(10 * (i + 1))
    need(p.exists() and p.stat().st_size == n, f'{name}: size mismatch (expected {n})')
    got = digest(p)
    if md5: need(got == md5, f'{name}: md5 mismatch {got} != {md5}')
    if name.endswith('.gz'):
        with gzip.open(p, 'rb') as f:
            while f.read(1 << 22): pass
    log('ok', name, n, got)
    return name, dict(url=url, bytes=n, md5=got, sha256=digest(p, 'sha256'), md5_checked_against_source=bool(md5), size_checked_against='source record' if size else 'server Content-Length')
t0 = time.time()
with ThreadPoolExecutor(5) as ex: dl = dict(ex.map(fetch, files))
json.dump(dl, open(W / 'downloads.json', 'w'), indent=1); json.dump(dl, open(OUT / 'downloads.json', 'w'), indent=1)
log('all downloads done', round(time.time() - t0), 's')

probe = {}
# ---------------------------------------------------------------- h5ad structure
import anndata as ad
def summarise_obs(obs):
    out = {}
    for c in obs.columns:
        s = obs[c]; n = s.nunique(dropna=False)
        out[c] = dict(dtype=str(s.dtype), nunique=int(n))
        if n <= 600: out[c]['values'] = {str(k): int(v) for k, v in s.astype(str).value_counts().head(600).items()}
        else: out[c]['head'] = [str(x) for x in s.head(8)]
    return out
for name in [f[0] for f in files if f[0].endswith('.h5ad')]:
    a = ad.read_h5ad(W / name, backed='r')
    x = a.X[:200]; x = x.toarray() if hasattr(x, 'toarray') else np.asarray(x)
    probe[name] = dict(shape=list(a.shape), obs=summarise_obs(a.obs), var_columns=list(a.var.columns), var_index_head=[str(v) for v in a.var_names[:8]], var_head=a.var.head(4).astype(str).to_dict('records'),
                       X_first200_integer=bool(np.all(x == np.round(x))), X_max=float(x.max()), X_row_sums_head=[float(v) for v in x.sum(1)[:5]], layers=list(a.layers.keys()), obsm=list(a.obsm.keys()), uns=list(a.uns.keys()))
    log('probed', name, a.shape); a.file.close()
# ---------------------------------------------------------------- bulk tables, tar listing
for name in ['GSE171677_RNA_UMI_dedup_counts.txt.gz', 'GSE271788_dedup_counts.txt.gz', 'GSE250558_all_results_combined.tsv.gz', 'GSE250558_feature_ref.csv.gz']:
    with gzip.open(W / name, 'rt') as f: head = [f.readline()[:1500] for _ in range(4)]; n = sum(1 for _ in f) + 3
    probe[name] = dict(head=head, lines=n)
with tarfile.open(W / 'GSE250558_RAW.tar') as t: probe['GSE250558_RAW.tar'] = {m.name: m.size for m in t.getmembers()}
json.dump(probe, open(OUT / 'probe.json', 'w'), indent=1)
log('python probe written')
# ---------------------------------------------------------------- R: Seurat objects
def sh(c): log('$', c); need(subprocess.run(c, shell=True).returncode == 0, 'command failed: ' + c)
if subprocess.run('which Rscript', shell=True).returncode != 0:
    sh('apt-get update -qq && apt-get install -y -qq r-base-core r-recommended > /dev/null')
code = open('/etc/os-release').read(); codename = re.search(r'VERSION_CODENAME=(\w+)', code).group(1)
R_SETUP = f'''options(HTTPUserAgent=sprintf("R/%s R (%s)", getRversion(), paste(getRversion(), R.version["platform"], R.version["arch"], R.version["os"])),
  repos=c(CRAN="https://packagemanager.posit.co/cran/__linux__/{codename}/latest"), Ncpus=8)
lib <- "/content/work/Rlib"; dir.create(lib, showWarnings=FALSE); .libPaths(c(lib, .libPaths()))
if (!requireNamespace("SeuratObject", quietly=TRUE)) install.packages("SeuratObject", lib=lib, quiet=TRUE)
stopifnot(requireNamespace("SeuratObject", quietly=TRUE)); cat("R", as.character(getRversion()), "SeuratObject", as.character(packageVersion("SeuratObject")), "\\n")
'''
(W / 'setup.R').write_text(R_SETUP)
EXPORT = r'''source("/content/work/setup.R")
suppressMessages({library(SeuratObject); library(Matrix)})
a <- commandArgs(trailingOnly=TRUE); obj <- readRDS(a[1]); out <- a[2]; dir.create(out, showWarnings=FALSE)
cat("assays:", paste(Assays(obj), collapse=","), " default:", DefaultAssay(obj), "\n")
for (as in Assays(obj)) cat("  assay", as, class(obj[[as]])[1], paste(dim(obj[[as]]), collapse=" x "), "\n")
get_counts <- function(o, assay) {
  v <- tryCatch(LayerData(o, assay=assay, layer="counts"), error=function(e) NULL)
  if (is.null(v) || length(v) == 0 || prod(dim(v)) == 0) {
    ls <- grep("^counts", Layers(o[[assay]]), value=TRUE); stopifnot(length(ls) >= 1)
    parts <- lapply(ls, function(l) LayerData(o, assay=assay, layer=l))
    stopifnot(all(sapply(parts, function(p) identical(rownames(p), rownames(parts[[1]])))))
    v <- do.call(cbind, parts)
  }
  as(v, "CsparseMatrix")
}
for (as in Assays(obj)) {
  m <- get_counts(obj, as); stopifnot(nrow(m) > 0, ncol(m) > 0)
  stopifnot(all(m@x == round(m@x)))
  d <- file.path(out, as); dir.create(d, showWarnings=FALSE)
  writeBin(as.integer(m@x), file.path(d, "x.i32"), size=4); writeBin(as.integer(m@i), file.path(d, "i.i32"), size=4); writeBin(as.numeric(m@p), file.path(d, "p.f64"), size=8)
  writeLines(rownames(m), file.path(d, "features.txt")); writeLines(colnames(m), file.path(d, "cells.txt"))
  writeLines(as.character(c(nrow(m), ncol(m), length(m@x))), file.path(d, "dim.txt"))
  cat("  exported", as, nrow(m), ncol(m), length(m@x), "\n")
}
md <- obj@meta.data
write.table(data.frame(cell=rownames(md), md, check.names=FALSE), gzfile(file.path(out, "meta.tsv.gz")), sep="\t", quote=FALSE, row.names=FALSE)
cat("meta columns:", paste(colnames(md), collapse=" | "), "\n")
'''
(W / 'export.R').write_text(EXPORT)
sh(f'Rscript {W}/setup.R')
def export(name):
    d = W / ('seurat_' + name.replace('.Rds', ''))
    r = subprocess.run(['Rscript', str(W / 'export.R'), str(W / name), str(d)], capture_output=True, text=True)
    log(name, r.stdout[-3000:]); need(r.returncode == 0, f'export failed for {name}: {r.stderr[-3000:]}')
    md = pd.read_csv(d / 'meta.tsv.gz', sep='\t', low_memory=False)
    assays = {p.name: [int(x) for x in (p / 'dim.txt').read_text().split()] for p in d.iterdir() if p.is_dir()}
    feats = {p.name: (p / 'features.txt').read_text().split('\n')[:12] for p in d.iterdir() if p.is_dir()}
    return name, dict(obs=summarise_obs(md), assays=assays, features_head=feats, log=r.stdout[-3000:])
with ThreadPoolExecutor(3) as ex: probe.update(dict(ex.map(export, [f[0] for f in files if f[0].endswith('.Rds')])))
json.dump(probe, open(OUT / 'probe.json', 'w'), indent=1)
log('done')
