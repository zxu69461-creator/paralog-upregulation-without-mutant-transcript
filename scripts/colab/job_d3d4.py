"""Colab job for D3 and D4 inputs (tadapt). Downloads on the VM, returns compact matrices only.
 A  ENCODE perturbation RNA-seq (K562/HepG2): per-experiment group means of log2(TPM+1), perturbation and its listed controls
 B  Replogle 2022 K562 genome-wide CRISPRi Perturb-seq: normalised pseudobulk matrix as float16
 C  ARCHS4 human gene counts: per-unit group means of log2(CPM+1) for the kocheck knockout and control samples
Each part writes its own manifest so that a later failure does not lose earlier parts. PARTS env selects parts (default ABC)."""
import os, sys, json, time, hashlib, subprocess, traceback
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import numpy as np, pandas as pd

IN = os.environ.get('IN_DIR', '.'); OUT = os.environ.get('OUT_DIR', './out'); os.makedirs(OUT, exist_ok=True)
WORK = os.environ.get('WORK_DIR', '/content/work'); os.makedirs(WORK, exist_ok=True)
PARTS = os.environ.get('PARTS', 'ABC'); TEST = int(os.environ.get('TEST_N', '0'))
def find(name):
    for root, _, fs in os.walk(IN):
        if name in fs: return os.path.join(root, name)
    raise FileNotFoundError(name)
def log(*a): print(time.strftime('%H:%M:%S'), *a, flush=True)
def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()
def dl(url, path, tries=4):
    for i in range(tries):
        r = subprocess.run(['curl', '-sL', '--retry', '3', '--max-time', '1800', '-o', path, url])
        if r.returncode == 0 and os.path.exists(path) and os.path.getsize(path) > 0: return True
        time.sleep(5 * (i + 1))
    return False

# ---------------------------------------------------------------- A
def enc_fetch(row):
    p = os.path.join(WORK, 'enc', row.file + '.tsv')
    if not (os.path.exists(p) and md5(p) == row.md5):
        if not dl(row.url, p): return row.file, 'download failed'
        if md5(p) != row.md5: return row.file, 'md5 mismatch'
    return row.file, 'ok'
def enc_parse(path):
    d = pd.read_csv(path, sep='\t', usecols=['gene_id', 'TPM'])
    d = d[d.gene_id.str.startswith('ENSG')]
    return d.gene_id.str.split('.').str[0].values, d.TPM.values.astype(np.float32)
def part_a():
    os.makedirs(os.path.join(WORK, 'enc'), exist_ok=True)
    files = pd.read_csv(find('encode_files.tsv'), sep='\t'); exps = pd.read_csv(find('encode_experiments.tsv'), sep='\t')
    exps = exps[exps.controls.notna()].copy()
    need = set(exps.exp) | {c for s in exps.controls for c in s.split(',')}
    files = files[files.exp.isin(need)]
    if TEST:
        exps = exps.head(TEST); need = set(exps.exp) | {c for s in exps.controls for c in s.split(',')}; files = files[files.exp.isin(need)]
    log('A: experiments', len(exps), 'files', len(files), 'GB', round(files['size'].sum() / 1e9, 1))
    with ThreadPoolExecutor(16) as ex: st = dict(ex.map(enc_fetch, files.itertuples()))
    bad = {k: v for k, v in st.items() if v != 'ok'}; log('A: downloaded', len(st) - len(bad), 'failed', len(bad), list(bad.items())[:5])
    files = files[~files.file.isin(bad)]
    paths = [os.path.join(WORK, 'enc', f + '.tsv') for f in files.file]
    with ProcessPoolExecutor(8) as ex: parsed = list(ex.map(enc_parse, paths, chunksize=16))
    genes = parsed[0][0]
    for g, _ in parsed: assert len(g) == len(genes) and (g == genes).all(), 'gene order differs between files'
    L = np.log2(np.vstack([t for _, t in parsed]) + 1.0)          # files x genes
    T = np.vstack([t for _, t in parsed])
    fidx = {f: i for i, f in enumerate(files.file)}; by_exp = files.groupby('exp').file.apply(list).to_dict()
    rows = []; KO = []; CT = []; KT = []; CTT = []
    for e in exps.itertuples():
        kf = [fidx[f] for f in by_exp.get(e.exp, [])]
        cf = [fidx[f] for c in e.controls.split(',') for f in by_exp.get(c, [])]
        if not kf or not cf: continue
        KO.append(L[kf].mean(0)); CT.append(L[cf].mean(0)); KT.append(T[kf].mean(0)); CTT.append(T[cf].mean(0))
        rows.append(dict(exp=e.exp, modality=e.modality, target=e.target, cell=e.cell, lab=e.lab, controls=e.controls, n_ko_files=len(kf), n_ctrl_files=len(cf)))
    KO = np.vstack(KO); CT = np.vstack(CT); KT = np.vstack(KT); CTT = np.vstack(CTT)
    keep = (np.maximum(KT, CTT) >= 1).any(0)                       # expressed in at least one experiment
    np.save(os.path.join(OUT, 'encode_ko_log2tpm_f16.npy'), KO[:, keep].astype(np.float16))
    np.save(os.path.join(OUT, 'encode_ctrl_log2tpm_f16.npy'), CT[:, keep].astype(np.float16))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'encode_rows.tsv'), sep='\t', index=False)
    pd.DataFrame({'gene_id': genes[keep]}).to_csv(os.path.join(OUT, 'encode_genes.tsv'), sep='\t', index=False)
    json.dump(dict(part='A', experiments=len(rows), genes=int(keep.sum()), files_ok=len(files), files_failed=bad), open(os.path.join(OUT, 'manifest_A.json'), 'w'))
    log('A: done', KO[:, keep].shape)

# ---------------------------------------------------------------- B
def part_b():
    import anndata as ad
    p = os.path.join(WORK, 'K562_gwps_normalized_bulk_01.h5ad')
    assert dl('https://ndownloader.figshare.com/files/35773217', p), 'figshare download failed'
    a = ad.read_h5ad(p); log('B: h5ad', a.shape, 'bytes', os.path.getsize(p))
    X = a.X.toarray() if hasattr(a.X, 'toarray') else np.asarray(a.X)
    np.save(os.path.join(OUT, 'replogle_k562_gwps_z_f16.npy'), X.astype(np.float16))
    a.obs.reset_index().to_csv(os.path.join(OUT, 'replogle_obs.tsv'), sep='\t', index=False)
    a.var.reset_index().to_csv(os.path.join(OUT, 'replogle_var.tsv'), sep='\t', index=False)
    json.dump(dict(part='B', shape=list(X.shape), md5=md5(p), bytes=os.path.getsize(p)), open(os.path.join(OUT, 'manifest_B.json'), 'w'))
    log('B: done')

# ---------------------------------------------------------------- C
def part_c():
    import h5py
    us = pd.read_csv(find('kocheck_unit_samples.tsv'), sep='\t')
    p = os.path.join(WORK, 'human_gene.h5'); used = None
    subprocess.run('apt-get -qq install -y aria2 >/dev/null 2>&1', shell=True)          # single connections are throttled to ~5 MB/s by the server
    have_aria = subprocess.run('which aria2c', shell=True, capture_output=True).returncode == 0
    for url in ['https://s3.dev.maayanlab.cloud/archs4/files/human_gene_v2.latest.h5', 'https://s3.dev.maayanlab.cloud/archs4/files/human_gene_v2.5.h5']:
        if os.path.exists(p): os.remove(p)
        t0 = time.time()
        if have_aria:
            r = subprocess.run(['aria2c', '-x16', '-s16', '-k', '64M', '--file-allocation=none', '--console-log-level=warn', '--summary-interval=120', '-d', WORK, '-o', 'human_gene.h5', url])
        else:
            r = subprocess.run(['curl', '-sL', '--retry', '3', '-o', p, url])
        log('C: download rc', r.returncode, 'aria2' if have_aria else 'curl', round(time.time() - t0), 's')
        if r.returncode == 0 and os.path.exists(p) and os.path.getsize(p) > 10e9:
            used = url; break
    assert used, 'ARCHS4 download failed'
    log('C: ARCHS4', used, round(os.path.getsize(p) / 1e9, 1), 'GB')
    with h5py.File(p, 'r') as h:
        dec = lambda x: np.array([v.decode() if isinstance(v, bytes) else v for v in x])
        gsm = dec(h['meta/samples/geo_accession'][:]); gk = list(h['meta/genes'].keys())
        ens = dec(h['meta/genes/' + ('ensembl_gene' if 'ensembl_gene' in gk else 'ensembl_gene_id')][:]); sym = dec(h['meta/genes/symbol'][:])
        ver = {k: (v.decode() if isinstance(v, bytes) else str(v)) for k, v in h['meta/info'].attrs.items()} if 'meta/info' in h else {}
        pos = {g: i for i, g in enumerate(gsm)}
        us['idx'] = us.gsm.map(pos); cov = us.dropna(subset=['idx']).copy(); cov['idx'] = cov.idx.astype(int)
        log('C: samples wanted', us.gsm.nunique(), 'present', cov.gsm.nunique(), 'h5 samples', len(gsm), 'genes keys', gk)
        E = h['data/expression']; assert E.shape[0] == len(ens), E.shape
        uniq = np.sort(cov.idx.unique()); M = np.zeros((len(ens), len(uniq)), dtype=np.float32)
        for s in range(0, len(uniq), 64):
            M[:, s:s + 64] = E[:, uniq[s:s + 64]]
            if s % 640 == 0: log('C: read', s, 'of', len(uniq))
    col = {u: j for j, u in enumerate(uniq)}
    lib = M.sum(0); Lg = np.log2(M / lib * 1e6 + 1.0)
    rows = []; KO = []; CT = []
    for u, d in cov.groupby('unit_id'):
        k = [col[i] for i in d[d.grp == 'ko'].idx.unique()]; c = [col[i] for i in d[d.grp == 'control'].idx.unique()]
        if not k or not c: continue
        KO.append(Lg[:, k].mean(1)); CT.append(Lg[:, c].mean(1)); rows.append(dict(unit_id=u, n_ko=len(k), n_ctrl=len(c), min_lib=float(lib[k + c].min())))
    KO = np.vstack(KO); CT = np.vstack(CT)
    keep = (np.maximum(KO, CT) >= 1.0).any(0)                      # log2(CPM+1) >= 1, i.e. CPM >= 1, in at least one unit
    np.save(os.path.join(OUT, 'kocheck_ko_log2cpm_f16.npy'), KO[:, keep].astype(np.float16))
    np.save(os.path.join(OUT, 'kocheck_ctrl_log2cpm_f16.npy'), CT[:, keep].astype(np.float16))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'kocheck_rows.tsv'), sep='\t', index=False)
    pd.DataFrame({'ensembl_gene': ens[keep], 'symbol': sym[keep]}).to_csv(os.path.join(OUT, 'kocheck_genes.tsv'), sep='\t', index=False)
    json.dump(dict(part='C', archs4_url=used, archs4_bytes=os.path.getsize(p), archs4_info=ver, samples_wanted=int(us.gsm.nunique()),
                   samples_present=int(cov.gsm.nunique()), units=len(rows), genes=int(keep.sum())), open(os.path.join(OUT, 'manifest_C.json'), 'w'))
    log('C: done', KO[:, keep].shape)

if __name__ == '__main__':
    rc = 0
    for name, fn in [('A', part_a), ('B', part_b), ('C', part_c)]:
        if name not in PARTS: continue
        try: fn()
        except Exception:
            rc = 1; log('PART', name, 'FAILED'); traceback.print_exc(); open(os.path.join(OUT, f'FAILED_{name}.txt'), 'w').write(traceback.format_exc())
    sys.exit(rc)
