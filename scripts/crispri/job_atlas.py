#!/usr/bin/env python3
"""tadapt lane B (crispri): bring large CRISPRi perturbation atlases into one format, on a Colab VM.

Parts (env/arg --parts, comma separated; each writes its own outputs so a later failure keeps earlier ones)
  replogle  Replogle 2022 K562 essential and RPE1 essential, released normalised pseudobulk (used as released)
  repro     recompute K562 essential pseudobulk from raw single cells with our recipe and compare with the release
  nadig     Nadig 2025 HepG2 and Jurkat (GEO GSE264667 raw single cells) -> pseudobulk by the recipe
  orion     X-Atlas/Orion (HuggingFace parquet) HCT116 or HEK293T (--cell) -> pseudobulk by the recipe
Recipe and filters: notes/crispri.md (written before any paralog result of these datasets existed).
Outputs: $OUT_DIR/<dataset>/{effect_f16.npy, rows.tsv, genes.tsv, manifest.json}; fails on zero results."""
import argparse, hashlib, json, os, platform, re, shutil, subprocess, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, FIRST_COMPLETED, wait
from pathlib import Path
import numpy as np, pandas as pd, scipy, scipy.sparse as sp

OUT = Path(os.environ.get('OUT_DIR', './out')); WORK = Path(os.environ.get('WORK_DIR', '/content/work'))
MIN_CTRL = int(os.environ.get('MIN_CTRL', '20'))      # batches with fewer non-targeting cells are dropped
MIN_MEAN_UMI = float(os.environ.get('MIN_MEAN_UMI', '0.1'))
MIN_CELLS = 2
FIG = 'https://ndownloader.figshare.com/files/'
GEO = 'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE264nnn/GSE264667/suppl/'
HF = 'https://huggingface.co/datasets/Xaira-Therapeutics/X-Atlas-Orion'
RECIPE = ('mean over perturbed cells of per-batch z: cell counts scaled to the median total UMI of the batch non-targeting cells; '
          'z = (x - control mean) / control population sd, per batch and gene (sd 0 -> z 0 for that batch); '
          f'batches with < {MIN_CTRL} control cells dropped; genes with mean raw UMI per used cell >= {MIN_MEAN_UMI}')


def log(*a): print(time.strftime('%H:%M:%S'), *a, flush=True)


def digests(path):
    m = hashlib.md5(); s = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            m.update(b); s.update(b)
    return m.hexdigest(), s.hexdigest()


def ensure_aria():
    if subprocess.run('which aria2c', shell=True, capture_output=True).returncode != 0:
        subprocess.run('apt-get -qq update >/dev/null 2>&1; apt-get -qq install -y aria2 >/dev/null 2>&1', shell=True)
    assert subprocess.run('which aria2c', shell=True, capture_output=True).returncode == 0, 'aria2c not available'


def fetch(url, path, size, md5=None, sha256=None, conn=8):
    """download one file with aria2c, verify byte size and the source checksum when there is one"""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        if not (path.exists() and path.stat().st_size == size and not Path(str(path) + '.aria2').exists()):
            if url.startswith(FIG):                                  # figshare answers aria2c with HTTP 403; curl works
                r = subprocess.run(['curl', '-sSL', '--retry', '5', '--retry-delay', '10', '-C', '-', '--max-time', '3600', '-o', str(path), url])
            else:
                r = subprocess.run(['aria2c', f'-x{conn}', f'-s{conn}', '-k', '16M', '-c', '--file-allocation=none', '--max-tries=10',
                                    '--retry-wait=5', '--console-log-level=warn', '--summary-interval=60', '-d', str(path.parent), '-o', path.name, url])
            log('download rc', r.returncode, path.name)
        if path.exists() and path.stat().st_size == size: break
        time.sleep(20 * (attempt + 1))
    assert path.exists() and path.stat().st_size == size, f'size mismatch {path} {path.stat().st_size if path.exists() else None} != {size}'
    m, s = digests(path)
    if md5: assert m == md5, f'md5 mismatch {path.name}: {m} != {md5}'
    if sha256: assert s == sha256, f'sha256 mismatch {path.name}: {s} != {sha256}'
    log('verified', path.name, size, 'bytes', 'md5', m[:10], 'sha256', s[:10])
    return dict(url=url, file=path.name, bytes=size, md5=m, sha256=s, source_checksum='md5' if md5 else ('sha256' if sha256 else 'size only'))


def stage_to_drive(paths, rel):
    """copy raw files to the Colab account Drive (kept there) in the background; returns a Popen"""
    rc = os.environ.get('RCLONE_CONFIG'); root = os.environ.get('DRIVE_ROOT')
    if not (rc and root): log('no Drive remote; skip staging'); return None
    dst = f'{root}/colab_stage/{rel}'
    cmds = ' && '.join(f'rclone --config {rc} copy "{p}" "{dst}/" --retries 5' for p in paths)
    return subprocess.Popen(['bash', '-c', f'{cmds} && rclone --config {rc} md5sum "{dst}/" > /content/stage_{rel.replace("/", "_")}.md5'])


def finish_stage(proc, infos, rel):
    if proc is None: return dict(staged=False)
    rc = proc.wait()
    f = Path(f'/content/stage_{rel.replace("/", "_")}.md5')
    got = dict(l.split(None, 1)[::-1] for l in f.read_text().split('\n') if l.strip()) if f.exists() else {}
    got = {k.strip(): v for k, v in got.items()}
    ok = {i['file']: got.get(i['file']) == i['md5'] for i in infos}
    log('staged to Drive', rel, 'rc', rc, 'md5 ok', ok)
    return dict(staged=True, path=f'ResearchData/colab_stage/{rel}', rclone_rc=rc, md5_ok=ok)


def versions():
    return dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__)


# ------------------------------------------------------------------ core recipe
def batch_stats(X, totals, pert, is_ctrl, min_ctrl=None):
    """X: CSR cells x genes raw counts; totals: total UMI per cell; pert: global perturbation index (-1 = none/control);
    returns per-perturbation sums of scaled counts plus control mean and sd, or None when the batch lacks controls"""
    min_ctrl = MIN_CTRL if min_ctrl is None else min_ctrl
    n_c = int(is_ctrl.sum()); n = X.shape[0]
    if n_c < max(min_ctrl, 2): return None
    C = float(np.median(totals[is_ctrl]))
    Xn = (sp.diags(C / np.asarray(totals, dtype=np.float64)) @ X.astype(np.float64)).tocsr()
    ctrl = Xn[np.flatnonzero(is_ctrl)]
    s1 = np.asarray(ctrl.sum(axis=0)).ravel(); s2 = np.asarray(ctrl.multiply(ctrl).sum(axis=0)).ravel()
    mu = s1 / n_c; var = s2 / n_c - mu ** 2
    var[var <= 1e-12 * mu ** 2 + 1e-20] = 0.0
    sd = np.sqrt(var)
    use = np.flatnonzero((pert >= 0) & ~is_ctrl)
    perts, inv = np.unique(pert[use], return_inverse=True)
    G = sp.csr_matrix((np.ones(len(use)), (inv, np.arange(len(use)))), shape=(len(perts), len(use)))
    S = (G @ Xn[use]).tocsr(); S.sum_duplicates(); S.sort_indices()
    return dict(perts=perts.astype(np.int64), n_p=np.bincount(inv, minlength=len(perts)).astype(np.int64), indptr=S.indptr, indices=S.indices,
                data=S.data.astype(np.float32), mu=mu, sd=sd, n_cells=n, n_ctrl=n_c, raw_sum=np.asarray(X.sum(axis=0)).ravel(), median_ctrl_total=C)


class Accum:
    def __init__(self, n_pert, n_genes, target_col):
        self.G = n_genes; self.Z = np.zeros((n_pert, n_genes), np.float32); self.zf = self.Z.reshape(-1)
        self.ncell = np.zeros(n_pert, np.int64); self.num = np.zeros(n_pert); self.den = np.zeros(n_pert)
        self.tc = np.asarray(target_col, dtype=np.int64)
        self.Nr = []; self.Nc = []; self.Nv = []; self.M = []; self.raw_sum = np.zeros(n_genes); self.n_cells = 0; self.n_ctrl = 0

    def add(self, r):
        sd = r['sd']; inv = np.divide(1.0, sd, out=np.zeros_like(sd), where=sd > 0)
        b = len(self.M); self.M.append((r['mu'] * inv).astype(np.float32))
        p = r['perts']; lens = np.diff(r['indptr'])
        flat = np.repeat(p, lens) * self.G + r['indices']                      # unique (row, gene) within a batch
        self.zf[flat] += (r['data'] * inv[r['indices']]).astype(np.float32)
        self.Nr.append(p); self.Nc.append(np.full(len(p), b)); self.Nv.append(r['n_p'])
        self.ncell[p] += r['n_p']
        has = np.flatnonzero(self.tc[p] >= 0)
        if len(has):
            S = sp.csr_matrix((r['data'], r['indices'], r['indptr']), shape=(len(p), self.G))
            cols = self.tc[p[has]]
            self.num[p[has]] += np.asarray(S[has, cols]).ravel()
            self.den[p[has]] += r['n_p'][has] * r['mu'][cols]
        self.raw_sum += r['raw_sum']; self.n_cells += r['n_cells']; self.n_ctrl += r['n_ctrl']

    def finalize(self):
        assert self.M, 'no usable batch'
        P = len(self.ncell)
        N = sp.csr_matrix((np.concatenate(self.Nv).astype(np.float32), (np.concatenate(self.Nr), np.concatenate(self.Nc))), shape=(P, len(self.M)))
        M = np.vstack(self.M).astype(np.float32)
        for s in range(0, P, 500): self.Z[s:s + 500] -= N[s:s + 500] @ M
        self.Z /= np.maximum(self.ncell, 1)[:, None].astype(np.float32)
        resid = np.divide(self.num, self.den, out=np.full(P, np.nan), where=self.den > 0)
        ctrl_expr = np.where((self.tc >= 0) & (self.ncell > 0), self.den / np.maximum(self.ncell, 1), np.nan)
        return self.Z, resid, ctrl_expr


def primary_flag(rows):
    return (~rows.is_control) & rows.target_ensembl.notna() & (rows.control_expr >= MIN_MEAN_UMI) & (rows.on_target_effect <= 0.5) & (rows.n_cells >= 10)


def save_dataset(name, Z, rows, genes, manifest):
    d = OUT / name; d.mkdir(parents=True, exist_ok=True)
    assert Z.shape == (len(rows), len(genes)) and Z.shape[0] > 0 and Z.shape[1] > 0, (Z.shape, len(rows), len(genes))
    nonfin = int((~np.isfinite(Z)).sum())
    amax = float(np.nanmax(np.abs(np.where(np.isfinite(Z), Z, np.nan))))
    assert amax < 60000, f'effect too large for float16: {amax}'
    Zf = np.where(np.isfinite(Z), Z, np.nan).astype(np.float16)
    np.save(d / 'effect_f16.npy', Zf)
    rows.to_csv(d / 'rows.tsv', sep='\t', index=False); genes.to_csv(d / 'genes.tsv', sep='\t', index=False)
    manifest.update(dataset=name, shape=[int(Z.shape[0]), int(Z.shape[1])], nonfinite_entries_set_nan=nonfin, abs_max_finite=amax,
                    perturbations_targeting=int((~rows.is_control).sum()), primary_perturbations=int(rows.primary.sum()), versions=versions(),
                    outputs={f: dict(bytes=(d / f).stat().st_size, md5=digests(d / f)[0]) for f in ['effect_f16.npy', 'rows.tsv', 'genes.tsv']},
                    finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    (d / 'manifest.json').write_text(json.dumps(manifest, indent=1, default=str))
    log('saved', name, Zf.shape, 'primary', int(rows.primary.sum()), 'nonfinite', nonfin)


ROW_COLS = ['perturbation_id', 'target_symbol', 'target_ensembl', 'modality', 'cell_type', 'n_cells', 'on_target_effect', 'on_target_z', 'control_expr', 'is_control', 'primary']


# ------------------------------------------------------------------ Replogle released pseudobulk
REPLOGLE = {
    'replogle_k562_essential': dict(fid=35780870, file='K562_essential_normalized_bulk_01.h5ad', size=79766954, md5='30496767641cd2e660ee6ecb5baee132', cell='K562'),
    'replogle_rpe1_essential': dict(fid=35775512, file='rpe1_normalized_bulk_01.h5ad', size=95350546, md5='6f1e7d6a09e2f869759e3c4526b7f171', cell='RPE1'),
}


def part_replogle(args):
    import anndata as ad
    ensure_aria()
    for name, c in REPLOGLE.items():
        t0 = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        info = fetch(FIG + str(c['fid']), WORK / 'replogle' / c['file'], c['size'], md5=c['md5'])
        a = ad.read_h5ad(WORK / 'replogle' / c['file'])
        X = np.asarray(a.X.toarray() if hasattr(a.X, 'toarray') else a.X, dtype=np.float32)
        ob = a.obs.copy(); ob.index.name = ob.index.name or 'gene_transcript'; ob = ob.reset_index()
        va = a.var.copy(); va.index.name = va.index.name or 'gene_id'; va = va.reset_index()
        log(name, X.shape, list(ob.columns)[:20], list(va.columns)[:8])
        pid = ob['gene_transcript'].astype(str)
        rows = pd.DataFrame(dict(perturbation_id=pid, target_symbol=pid.str.split('_').str[1], target_ensembl=pid.str.extract(r'(ENSG\d+)')[0],
                                 modality='CRISPRi', cell_type=c['cell'], n_cells=ob['num_cells_filtered'], on_target_effect=ob['fold_expr'],
                                 control_expr=ob['control_expr'], is_control=pid.str.contains('non-targeting')))
        genes = pd.DataFrame(dict(ensembl_gene=va['gene_id'].astype(str), symbol=va['gene_name'].astype(str)))
        gi = {g: i for i, g in enumerate(genes.ensembl_gene)}
        ztv = [float(X[i, gi[t]]) if isinstance(t, str) and t in gi else np.nan for i, t in enumerate(rows.target_ensembl)]
        rows['on_target_z'] = np.where(np.isfinite(ztv), ztv, np.nan)
        rows['primary'] = primary_flag(rows)
        assert rows.primary.sum() > 100, 'almost no primary perturbation'
        save_dataset(name, X, rows[ROW_COLS], genes, dict(
            source='Replogle et al. 2022 Cell (figshare 20029387)', accession='figshare:20029387', raw_files=[info], cell_type=c['cell'], modality='CRISPRi',
            effect_definition='released normalised pseudobulk used as released (z relative to non-targeting control cells within gem group, mean over cells); non-finite -> NaN',
            on_target_effect_definition='fold_expr from the release (= 1 + pct_expr; fraction of target expression remaining)', started_utc=t0))


# ------------------------------------------------------------------ raw single-cell h5ad (dense) helpers
def _dec(a): return np.array([x.decode() if isinstance(x, bytes) else x for x in a])


def _cat(cats, codes):
    out = np.asarray(cats, dtype=object)[np.maximum(codes, 0)]; out[codes < 0] = ''      # code -1 = missing
    return out.astype(str)


def h5_obs(h, name):
    import h5py
    o = h['obs'][name]
    if isinstance(o, h5py.Group):                                    # anndata >= 0.8 categorical
        return _cat(_dec(o['categories'][:]), o['codes'][:])
    cg = h['obs'].get('__categories')
    if cg is not None and name in cg:
        return _cat(_dec(cg[name][:]), o[:])
    v = o[:]
    return _dec(v) if v.dtype.kind in 'OS' else v


def h5_var(h, name):
    import h5py
    key = name
    if name not in h['var']:
        key = h['var'].attrs.get('_index', name)
        key = key.decode() if isinstance(key, bytes) else key
    o = h['var'][key]
    if isinstance(o, h5py.Group): return _dec(o['categories'][:])[o['codes'][:]]
    cg = h['var'].get('__categories')
    if cg is not None and key in cg: return _dec(cg[key][:])[o[:]]
    v = o[:]
    return _dec(v) if v.dtype.kind in 'OS' else v


def load_raw_h5ad(path):
    import h5py
    with h5py.File(path, 'r') as h:
        log('h5 keys', list(h.keys()), 'obs', list(h['obs'].keys()), 'var', list(h['var'].keys()))
        d = dict(gene=h5_obs(h, 'gene'), gene_transcript=h5_obs(h, 'gene_transcript'), gem=h5_obs(h, 'gem_group'), umi=h5_obs(h, 'UMI_count').astype(np.float64))
        gid_obs = h5_obs(h, 'gene_id') if 'gene_id' in h['obs'] else None
        ens = h5_var(h, 'gene_id'); sym = h5_var(h, 'gene_name')
        X = h['X'][:]
    X = np.asarray(X, dtype=np.float32)
    assert X.shape == (len(d['gene']), len(ens)), (X.shape, len(d['gene']), len(ens))
    assert np.allclose(X[:3000], np.round(X[:3000])) and X[:3000].min() >= 0, 'X is not raw counts'
    d['gene_id_obs'] = gid_obs
    return X, d, pd.DataFrame(dict(ensembl_gene=ens, symbol=sym))


def pseudobulk_dense(X, d, genes, totals_mode, min_ctrl):
    """run the recipe over the gem groups of one dense raw matrix; returns Accum results and the row table"""
    gt = d['gene_transcript']; is_ctrl = d['gene'] == 'non-targeting'
    assert is_ctrl.sum() > 500, 'control cells not found'
    perts = np.unique(gt[~is_ctrl]); pmap = {p: i for i, p in enumerate(perts)}
    pidx = np.array([-1 if c else pmap[p] for p, c in zip(gt, is_ctrl)], dtype=np.int64)
    first = pd.DataFrame(dict(p=gt, g=d['gene'], gid=d['gene_id_obs'] if d['gene_id_obs'] is not None else '')).drop_duplicates('p').set_index('p').loc[perts]
    ens = pd.Series(perts).str.extract(r'(ENSG\d+)')[0]
    ens = ens.where(ens.notna(), pd.Series(first.gid.values).where(pd.Series(first.gid.values).str.startswith('ENSG')))
    gi = {g: i for i, g in enumerate(genes.ensembl_gene)}
    tcol = np.array([gi.get(e, -1) if isinstance(e, str) else -1 for e in ens], dtype=np.int64)
    acc = Accum(len(perts), len(genes), tcol)
    batches = np.unique(d['gem']); dropped = []
    row_sum = X.sum(axis=1, dtype=np.float64)
    totals_all = d['umi'] if totals_mode == 'umi_count' else row_sum
    for b in batches:
        ix = np.flatnonzero(d['gem'] == b)
        r = batch_stats(sp.csr_matrix(X[ix]), totals_all[ix], pidx[ix], is_ctrl[ix], min_ctrl)
        if r is None: dropped.append(dict(batch=int(b), cells=len(ix), controls=int(is_ctrl[ix].sum()))); continue
        acc.add(r)
    Z, resid, ctrl_expr = acc.finalize()
    rows = pd.DataFrame(dict(perturbation_id=perts, target_symbol=first.g.values, target_ensembl=ens.values, modality='CRISPRi',
                             n_cells=acc.ncell, on_target_effect=resid, control_expr=ctrl_expr, is_control=False))
    ok = tcol >= 0
    rows['on_target_z'] = np.where(ok, Z[np.arange(len(perts)), np.where(ok, tcol, 0)], np.nan)
    meta = dict(batches_total=len(batches), batches_dropped=dropped, cells_total=int(len(pidx)), cells_used=int(acc.n_cells),
                control_cells_used=int(acc.n_ctrl), totals_mode=totals_mode,
                umi_count_over_matrix_sum_median=float(np.median(d['umi'] / row_sum)))
    return Z, rows, acc, meta


# ------------------------------------------------------------------ reproduction check against the release
def part_repro(args):
    import anndata as ad
    ensure_aria()
    raw = fetch(FIG + '35773219', WORK / 'replogle' / 'K562_essential_raw_singlecell_01.h5ad', 10661879995, md5='4f1122ce1c7f13299a68df6459a266d3')
    c = REPLOGLE['replogle_k562_essential']
    bulk_info = fetch(FIG + str(c['fid']), WORK / 'replogle' / c['file'], c['size'], md5=c['md5'])
    a = ad.read_h5ad(WORK / 'replogle' / c['file'])
    B = np.asarray(a.X.toarray() if hasattr(a.X, 'toarray') else a.X, dtype=np.float32)
    bids = np.array(a.obs.index.astype(str)); bgenes = np.array(a.var.index.astype(str))
    X, d, genes = load_raw_h5ad(WORK / 'replogle' / 'K562_essential_raw_singlecell_01.h5ad')
    out = dict(raw_files=[raw, bulk_info], variants=[])
    gi = {g: i for i, g in enumerate(genes.ensembl_gene)}
    gcommon = [g for g in bgenes if g in gi]; gc_a = np.array([gi[g] for g in gcommon]); gc_b = np.array([i for i, g in enumerate(bgenes) if g in gi])
    for totals_mode, min_ctrl in [('umi_count', 0), ('matrix_sum', 0), ('umi_count', MIN_CTRL), ('matrix_sum', MIN_CTRL)]:
        Z, rows, acc, meta = pseudobulk_dense(X, d, genes, totals_mode, min_ctrl)
        pm = {p: i for i, p in enumerate(rows.perturbation_id)}
        rb = np.array([i for i, p in enumerate(bids) if p in pm]); ra = np.array([pm[bids[i]] for i in rb])
        A = Z[np.ix_(ra, gc_a)].astype(np.float64); Bm = B[np.ix_(rb, gc_b)].astype(np.float64)
        fin = np.isfinite(Bm) & np.isfinite(A)
        x = A[fin]; y = Bm[fin]; r = float(np.corrcoef(x, y)[0, 1]); slope = float(np.dot(x, y) / np.dot(x, x))
        per_row = []; overlap = []
        for i in range(len(ra)):
            f = fin[i]
            per_row.append(np.corrcoef(A[i, f], Bm[i, f])[0, 1])
            k = int(round(0.05 * f.sum()))
            ta = set(np.argsort(A[i, f])[-k:]); tb = set(np.argsort(Bm[i, f])[-k:]); overlap.append(len(ta & tb) / k)
        res = dict(totals_mode=totals_mode, min_ctrl=min_ctrl, perturbations_matched=int(len(rb)), perturbations_release=int(len(bids)), genes_matched=len(gcommon),
                   pearson_all=r, slope_release_on_ours=slope, median_abs_diff=float(np.median(np.abs(x - y))),
                   pearson_per_perturbation_median=float(np.nanmedian(per_row)), pearson_per_perturbation_p05=float(np.nanpercentile(per_row, 5)),
                   top5_overlap_median=float(np.median(overlap)), top5_overlap_p05=float(np.percentile(overlap, 5)), batches_dropped=len(meta['batches_dropped']))
        log('repro', json.dumps(res)); out['variants'].append(res)
        del Z
    assert max(v['pearson_all'] for v in out['variants']) > 0.5, 'recipe does not reproduce the release at all'
    OUT.mkdir(parents=True, exist_ok=True); (OUT / 'repro_check.json').write_text(json.dumps(out, indent=1))


# ------------------------------------------------------------------ Nadig 2025
NADIG = {'nadig_hepg2': dict(file='GSE264667_hepg2_raw_singlecell_01.h5ad', size=5614460941, cell='HepG2'),
         'nadig_jurkat': dict(file='GSE264667_jurkat_raw_singlecell_01.h5ad', size=9366490264, cell='Jurkat')}


def part_nadig(args):
    ensure_aria()
    mode = 'umi_count'
    rp = OUT / 'repro_check.json'
    if rp.exists():                                                   # use the normalisation total that reproduces the release best
        v = [x for x in json.loads(rp.read_text())['variants'] if x['min_ctrl'] == 0]
        mode = max(v, key=lambda x: x['pearson_all'])['totals_mode']
    log('nadig: totals mode', mode)
    infos = []
    for name, c in NADIG.items():
        infos.append(fetch(GEO + c['file'], WORK / 'nadig' / c['file'], c['size'], conn=8))
    proc = stage_to_drive([str(WORK / 'nadig' / c['file']) for c in NADIG.values()], 'tadapt_crispri/GSE264667')
    for (name, c), info in zip(NADIG.items(), infos):
        t0 = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        X, d, genes = load_raw_h5ad(WORK / 'nadig' / c['file'])
        mean_umi = X.sum(axis=0, dtype=np.float64) / len(X)
        Z, rows, acc, meta = pseudobulk_dense(X, d, genes, mode, MIN_CTRL)
        del X
        keepg = acc.raw_sum / acc.n_cells >= MIN_MEAN_UMI
        meta.update(genes_in_release=len(genes), genes_kept=int(keepg.sum()), release_min_mean_umi=float(mean_umi.min()))
        keepr = rows.n_cells >= MIN_CELLS
        meta['perturbations_below_min_cells'] = int((~keepr).sum())
        gi = {g: i for i, g in enumerate(genes.ensembl_gene[keepg])}
        Z = Z[np.ix_(keepr.values, keepg)]
        rows = rows[keepr].reset_index(drop=True); g2 = genes[keepg].reset_index(drop=True)
        rows['cell_type'] = c['cell']
        rows['on_target_z'] = [float(Z[i, gi[t]]) if isinstance(t, str) and t in gi else np.nan for i, t in enumerate(rows.target_ensembl)]
        rows['primary'] = primary_flag(rows)
        assert rows.primary.sum() > 100, 'almost no primary perturbation'
        save_dataset(name, Z, rows[ROW_COLS], g2, dict(
            source='Nadig et al. 2025 Nat Genet; GEO GSE264667', accession='GSE264667', raw_files=[info], cell_type=c['cell'], modality='CRISPRi',
            effect_definition=RECIPE, on_target_effect_definition='perturbed mean / batch-matched control mean of the target gene (scaled counts)', processing=meta, started_utc=t0))
    st = finish_stage(proc, infos, 'tadapt_crispri/GSE264667')
    for name in NADIG:
        m = json.loads((OUT / name / 'manifest.json').read_text()); m['raw_copy_on_drive'] = st
        (OUT / name / 'manifest.json').write_text(json.dumps(m, indent=1))


# ------------------------------------------------------------------ X-Atlas/Orion
def hf_tree():
    import requests
    out = []; url = 'https://huggingface.co/api/datasets/Xaira-Therapeutics/X-Atlas-Orion/tree/main?recursive=true'
    while url:
        r = requests.get(url, timeout=120); r.raise_for_status(); out += r.json()
        url = r.links.get('next', {}).get('url')
    sha = requests.get('https://huggingface.co/api/datasets/Xaira-Therapeutics/X-Atlas-Orion', timeout=120).json().get('sha')
    return [f for f in out if f['type'] == 'file'], sha


def scan_one(path):
    import pyarrow.parquet as pq
    t = pq.read_table(path, columns=['sample', 'gene_target', 'pass_guide_filter'])
    d = t.to_pandas(); d = d[d.pass_guide_filter == 1]
    return Path(path).name, int(t.num_rows), d.groupby(['sample', 'gene_target']).size().reset_index(name='n')


_PMAP = None


def _init_worker(pmap):
    global _PMAP
    _PMAP = pmap


def orion_batch(task):
    sample, paths, n_genes = task
    import pyarrow as pa, pyarrow.parquet as pq
    Xs = []; tot = []; tg = []
    for p in paths:
        t = pq.read_table(p, columns=['gene_token_id', 'gene_expression', 'sample', 'gene_target', 'total_counts', 'pass_guide_filter'])
        samp = t.column('sample').to_pandas().values; flt = t.column('pass_guide_filter').to_pandas().values
        keep = np.flatnonzero((samp == sample) & (flt == 1))
        if len(keep) == 0: continue
        ids = t.column('gene_token_id').combine_chunks(); val = t.column('gene_expression').combine_chunks()
        lens = ids.value_lengths().to_numpy(zero_copy_only=False).astype(np.int64)
        assert (lens == val.value_lengths().to_numpy(zero_copy_only=False)).all()
        idx = ids.flatten().to_numpy(zero_copy_only=False).astype(np.int32); v = val.flatten().to_numpy(zero_copy_only=False).astype(np.float32)
        assert idx.size == 0 or (idx.min() >= 0 and idx.max() < n_genes)
        X = sp.csr_matrix((v, idx, np.concatenate([[0], np.cumsum(lens)])), shape=(len(lens), n_genes))
        tot.append(t.column('total_counts').to_numpy().astype(np.float64)[keep]); tg.append(t.column('gene_target').to_pandas().values.astype(str)[keep])
        del t, ids, val, idx, v
        X = X[keep]; X.sum_duplicates(); Xs.append(X)
    X = sp.vstack(Xs).tocsr() if len(Xs) > 1 else Xs[0]
    tot = np.concatenate(tot); tg = np.concatenate(tg)
    rs = np.asarray(X.sum(axis=1)).ravel()
    assert np.allclose(rs[:200], tot[:200], rtol=1e-3), 'total_counts differs from the matrix row sum'
    is_ctrl = tg == 'Non-Targeting'
    pert = np.array([-1 if c else _PMAP[g] for g, c in zip(tg, is_ctrl)], dtype=np.int64)
    r = batch_stats(X, tot, pert, is_ctrl)
    if r is None: return sample, None, dict(batch=sample, cells=int(len(tg)), controls=int(is_ctrl.sum()))
    return sample, r, None


def part_orion(args):
    ensure_aria()
    cell = args.cell; name = 'xatlas_' + cell.lower(); t0 = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    files, commit = hf_tree()
    byp = {f['path']: f for f in files}
    pq_files = sorted((f for f in files if re.fullmatch(rf'data/{cell}_Batch\d+\.parquet', f['path'])), key=lambda f: f['path'])
    assert len(pq_files) > 50, f'only {len(pq_files)} parquet files'
    if args.limit: pq_files = pq_files[:args.limit]                  # test only
    log(name, 'files', len(pq_files), 'GB', round(sum(f['size'] for f in pq_files) / 1e9, 1), 'repo commit', commit)
    rawd = WORK / 'orion' / cell; rawd.mkdir(parents=True, exist_ok=True)
    urls = [(f'{HF}/resolve/{commit}/{f["path"]}', Path(f['path']).name, f['size'], f['lfs']['oid']) for f in pq_files]
    listfile = WORK / f'{cell}_urls.txt'
    listfile.write_text(''.join(f'{u}\n  out={n}\n' for u, n, _, _ in urls))
    for attempt in range(5):
        todo = [u for u in urls if not ((rawd / u[1]).exists() and (rawd / u[1]).stat().st_size == u[2] and not (rawd / (u[1] + '.aria2')).exists())]
        if not todo: break
        listfile.write_text(''.join(f'{u}\n  out={n}\n' for u, n, _, _ in todo))
        t = time.time()
        r = subprocess.run(['aria2c', '-i', str(listfile), '-d', str(rawd), '-j', '12', '-x', '4', '-s', '4', '-k', '16M', '-c', '--file-allocation=none',
                            '--max-tries=20', '--retry-wait=10', '--console-log-level=warn', '--summary-interval=60'])
        log('download pass', attempt, 'rc', r.returncode, 'files', len(todo), round(time.time() - t), 's')
        time.sleep(15)
    assert all((rawd / n).exists() and (rawd / n).stat().st_size == s for _, n, s, _ in urls), 'incomplete download'
    with ProcessPoolExecutor(8) as ex: shas = list(ex.map(digests, [str(rawd / u[1]) for u in urls]))
    bad = [u[1] for u, (m, s) in zip(urls, shas) if s != u[3]]
    assert not bad, f'sha256 mismatch against HuggingFace LFS: {bad[:5]}'
    log('all', len(urls), 'files sha256 verified')
    raw_files = [dict(url=u, file=n, bytes=s, sha256=o, source_checksum='sha256 (HuggingFace LFS oid)') for u, n, s, o in urls]
    gm_f = byp['metadata/gene_metadata.parquet']
    raw_files.append(fetch(f'{HF}/resolve/{commit}/metadata/gene_metadata.parquet', rawd.parent / 'gene_metadata.parquet', gm_f['size'], sha256=gm_f['lfs']['oid']))
    raw_files.append(fetch(FIG + '57368587', rawd.parent / 'guide_library.csv', _fig_size(57368587), md5='bf1181127b314affe95e5b5ca97bdbf0'))
    import pyarrow.parquet as pq
    gm = pq.read_table(rawd.parent / 'gene_metadata.parquet').to_pandas().sort_values('gene_token_id').reset_index(drop=True)
    assert (gm.gene_token_id.values == np.arange(len(gm))).all()
    lib = pd.read_csv(rawd.parent / 'guide_library.csv'); log('guide library columns', list(lib.columns))
    with ProcessPoolExecutor(8) as ex: scans = list(ex.map(scan_one, [str(rawd / u[1]) for u in urls]))
    rows_total = sum(n for _, n, _ in scans)
    cnt = pd.concat([d.assign(file=f) for f, _, d in scans])
    batches = cnt.groupby('sample').file.apply(lambda x: sorted(set(x))).to_dict()
    multi = {s: f for s, f in batches.items() if len(f) > 1}
    log('cells', rows_total, 'passing', int(cnt.n.sum()), 'batches', len(batches), 'batches spanning several files', len(multi))
    ctrl_per_batch = cnt[cnt.gene_target == 'Non-Targeting'].groupby('sample').n.sum().reindex(list(batches)).fillna(0)
    log('control cells per batch: ', ctrl_per_batch.describe().round(1).to_dict())
    assert ctrl_per_batch.sum() > 1000, 'non-targeting cells not found'
    perts = np.array(sorted(set(cnt.gene_target) - {'Non-Targeting'}))
    pmap = {p: i for i, p in enumerate(perts)}
    # perturbation -> Ensembl id: guide library first, then the gene table of the dataset
    sym_col = 'target_gene' if 'target_gene' in lib.columns else lib.columns[0]
    id_col = 'target_gene_id' if 'target_gene_id' in lib.columns else None
    lm = lib.dropna(subset=[id_col]).drop_duplicates(sym_col).set_index(sym_col)[id_col].to_dict() if id_col else {}
    gsym = gm.drop_duplicates('gene_name').set_index('gene_name').ensembl_id.to_dict()
    ens = pd.Series([lm.get(p) or gsym.get(p) for p in perts], dtype=object)
    ens = ens.where(ens.astype(str).str.startswith('ENSG'), pd.Series([gsym.get(p) for p in perts], dtype=object))
    gi_full = {g: i for i, g in enumerate(gm.ensembl_id)}
    tcol = np.array([gi_full.get(e, gi_full.get(gsym.get(p), -1)) for e, p in zip(ens, perts)], dtype=np.int64)
    log('perturbations', len(perts), 'with Ensembl id', int(ens.notna().sum()), 'target in gene table', int((tcol >= 0).sum()))
    acc = Accum(len(perts), len(gm), tcol); dropped = []
    tasks = [(s, [str(rawd / f) for f in fs], len(gm)) for s, fs in sorted(batches.items())]
    t = time.time(); done = 0
    with ProcessPoolExecutor(args.workers, initializer=_init_worker, initargs=(pmap,)) as ex:
        pending = set(); it = iter(tasks)
        while True:
            while len(pending) < args.workers + 1:
                nx = next(it, None)
                if nx is None: break
                pending.add(ex.submit(orion_batch, nx))
            if not pending: break
            fin, pending = wait(pending, return_when=FIRST_COMPLETED)
            for f in fin:
                sample, r, drop = f.result()
                if r is None: dropped.append(drop)
                else: acc.add(r)
                done += 1
                if done % 10 == 0 or done == len(tasks): log('batches', done, '/', len(tasks), 'elapsed', round(time.time() - t), 's')
    assert done == len(tasks)
    Z, resid, ctrl_expr = acc.finalize()
    keepg = acc.raw_sum / acc.n_cells >= MIN_MEAN_UMI
    keepr = acc.ncell >= MIN_CELLS
    g2 = pd.DataFrame(dict(ensembl_gene=gm.ensembl_id.values[keepg], symbol=gm.gene_name.values[keepg]))
    Z2 = Z[np.ix_(keepr, keepg)]
    rows = pd.DataFrame(dict(perturbation_id=perts, target_symbol=perts, target_ensembl=ens.values, modality='CRISPRi', cell_type=cell, n_cells=acc.ncell,
                             on_target_effect=resid, control_expr=ctrl_expr, is_control=False))[keepr].reset_index(drop=True)
    gi = {g: i for i, g in enumerate(g2.ensembl_gene)}
    rows['on_target_z'] = [float(Z2[i, gi[t]]) if isinstance(t, str) and t in gi else np.nan for i, t in enumerate(rows.target_ensembl)]
    rows['primary'] = primary_flag(rows)
    assert rows.primary.sum() > 1000 or args.limit, 'almost no primary perturbation'
    meta = dict(repo_commit=commit, cells_total=rows_total, cells_passing_guide_filter=int(cnt.n.sum()), cells_used=int(acc.n_cells), control_cells_used=int(acc.n_ctrl),
                batches_total=len(batches), batches_dropped=dropped, batches_spanning_several_files=len(multi), genes_total=len(gm), genes_kept=int(keepg.sum()),
                perturbations_total=len(perts), perturbations_below_min_cells=int((~keepr).sum()))
    save_dataset(name, Z2, rows[ROW_COLS], g2, dict(
        source='Huang et al. 2025 bioRxiv (X-Atlas/Orion); HuggingFace Xaira-Therapeutics/X-Atlas-Orion, figshare 29190726 (guide library)',
        accession='HF:Xaira-Therapeutics/X-Atlas-Orion', license='CC BY-NC-SA 4.0', raw_files=raw_files, cell_type=cell, modality='CRISPRi', effect_definition=RECIPE,
        on_target_effect_definition='perturbed mean / batch-matched control mean of the target gene (scaled counts)', processing=meta, started_utc=t0))


def _fig_size(fid):
    import requests
    r = requests.get('https://api.figshare.com/v2/articles/29190726', timeout=120).json()
    return [f['size'] for f in r['files'] if f['id'] == fid][0]


# ------------------------------------------------------------------ KOLF2.1J iPSC genome-scale atlas (counts stored by gene, CSC)
KOLF = dict(url=FIG + '64650261', file='KOLF_Pan_Genome_QC_Filtered.h5ad', size=None, md5='afd30fde1e6ad32969c29868394385d1')


def parallel_download(url, path, size, threads=16, chunk=1 << 29):
    """ranged download with one fresh redirect per request (figshare presigned links expire within seconds)"""
    import requests
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644); os.ftruncate(fd, size)
    ranges = [(a, min(a + chunk, size) - 1) for a in range(0, size, chunk)]
    done = [0]; t0 = time.time()

    def get(rg):
        a, b = rg; pos = a; fails = 0
        while pos <= b:
            try:
                with requests.get(url, headers={'Range': f'bytes={pos}-{b}', 'User-Agent': 'curl/8.5.0'}, stream=True, timeout=(30, 120)) as r:
                    assert r.status_code == 206, f'HTTP {r.status_code}'
                    assert r.headers.get('Content-Range', '').startswith(f'bytes {pos}-'), r.headers.get('Content-Range')
                    for blk in r.iter_content(1 << 22):
                        blk = blk[:b + 1 - pos]; os.pwrite(fd, blk, pos); pos += len(blk)
            except Exception as e:
                fails += 1; log('retry', a // chunk, fails, repr(e)[:120])
                assert fails < 40, f'range {a}-{b} keeps failing'
                time.sleep(min(60, 3 * fails))
        done[0] += 1
        if done[0] % 25 == 0 or done[0] == len(ranges):
            log('downloaded', done[0], '/', len(ranges), 'ranges;', round(done[0] * chunk / 1e9), 'GB in', round(time.time() - t0), 's')

    with ThreadPoolExecutor(threads) as ex: list(ex.map(get, ranges))
    os.close(fd)


def csc_blocks(indptr, genes_wanted, block):
    """groups of consecutive gene columns whose non-zeros fit in one read"""
    g = 0; n = len(indptr) - 1
    wanted = np.zeros(n, bool); wanted[genes_wanted] = True
    while g < n:
        h = g + 1
        while h < n and indptr[h + 1] - indptr[g] <= block: h += 1
        if wanted[g:h].any(): yield g, h
        g = h


def csc_effects(counts, totals, batch, pert, is_ctrl, n_batch, n_pert, tcol, keep_cols, block=100_000_000):
    """the same recipe as batch_stats + Accum, gene by gene over a CSC count matrix; tcol = target gene column per perturbation"""
    indptr = counts['indptr'][:].astype(np.int64); n_cells = len(totals); n_genes = len(indptr) - 1
    nc = np.bincount(batch[is_ctrl], minlength=n_batch)
    good = nc >= MIN_CTRL
    dropped = [dict(batch=int(b), controls=int(nc[b])) for b in np.flatnonzero(~good)]
    C = np.array([np.median(totals[is_ctrl & (batch == b)]) if good[b] else 1.0 for b in range(n_batch)])
    f = C[batch] / totals
    ctrl = is_ctrl & good[batch]; use = (pert >= 0) & ~is_ctrl & good[batch]
    N = sp.csr_matrix((np.ones(int(use.sum())), (pert[use], batch[use])), shape=(n_pert, n_batch))
    ncell = np.asarray(N.sum(axis=1)).ravel(); div = np.maximum(ncell, 1)
    nc_safe = np.maximum(nc, 1)
    keep_pos = np.full(n_genes, -1); keep_pos[keep_cols] = np.arange(len(keep_cols))
    by_target = {}
    for i, t in enumerate(tcol):
        if t >= 0: by_target.setdefault(int(t), []).append(i)
    wanted = np.union1d(keep_cols, np.array(sorted(by_target), dtype=np.int64))
    Z = np.zeros((n_pert, len(keep_cols)), np.float32); num = np.full(n_pert, np.nan); den = np.full(n_pert, np.nan)
    done = 0; t0 = time.time()
    for g0, g1 in csc_blocks(indptr, wanted, block):
        s0, s1_ = int(indptr[g0]), int(indptr[g1])
        data = counts['data'][s0:s1_].astype(np.float64); ind = counts['indices'][s0:s1_].astype(np.int64)
        for j in wanted[(wanted >= g0) & (wanted < g1)]:
            a, b_ = int(indptr[j] - s0), int(indptr[j + 1] - s0)
            r = ind[a:b_]; x = data[a:b_] * f[r]; b = batch[r]
            c = ctrl[r]
            m1 = np.bincount(b[c], weights=x[c], minlength=n_batch) / nc_safe; m2 = np.bincount(b[c], weights=x[c] ** 2, minlength=n_batch) / nc_safe
            var = m2 - m1 ** 2; var[var <= 1e-12 * m1 ** 2 + 1e-20] = 0.0; sd = np.sqrt(var)
            inv = np.divide(1.0, sd, out=np.zeros_like(sd), where=(sd > 0) & good)
            u = use[r]; p = pert[r][u]; xu = x[u]
            if keep_pos[j] >= 0:
                Z[:, keep_pos[j]] = (np.bincount(p, weights=xu * inv[b[u]], minlength=n_pert) - N @ (m1 * inv)) / div
            ts = by_target.get(int(j))
            if ts:
                raw = np.bincount(p, weights=xu, minlength=n_pert)
                num[ts] = raw[ts]; den[ts] = N[ts] @ m1
        done = g1
        log('genes', done, '/', n_genes, 'elapsed', round(time.time() - t0), 's')
    resid = np.divide(num, den, out=np.full(n_pert, np.nan), where=den > 0)
    ctrl_expr = np.where((tcol >= 0) & (ncell > 0), den / div, np.nan)
    return Z, resid, ctrl_expr, ncell.astype(np.int64), dict(batches_total=int(n_batch), batches_dropped=dropped, cells_used=int(use.sum() + ctrl.sum()),
                                                             control_cells_used=int(ctrl.sum()))


def csc_totals(counts, n_cells, block=100_000_000):
    indptr = counts['indptr'][:].astype(np.int64); n_genes = len(indptr) - 1
    tot = np.zeros(n_cells); gsum = np.zeros(n_genes); ok_int = True; t0 = time.time()
    for g0, g1 in csc_blocks(indptr, np.arange(n_genes), block):
        s0, s1_ = int(indptr[g0]), int(indptr[g1])
        data = counts['data'][s0:s1_].astype(np.float64); ind = counts['indices'][s0:s1_]
        ok_int &= bool(np.all(data[::97] == np.round(data[::97]))) and bool((data >= 0).all())
        tot += np.bincount(ind, weights=data, minlength=n_cells)
        cs = np.concatenate([[0.0], np.cumsum(data)])
        gsum[g0:g1] = cs[indptr[g0 + 1:g1 + 1] - s0] - cs[indptr[g0:g1] - s0]
        log('pass 1: genes', g1, '/', n_genes, 'elapsed', round(time.time() - t0), 's')
    assert ok_int, 'counts layer is not raw counts'
    return tot, gsum


def part_kolf(args):
    import h5py, requests
    name = 'kolf_ipsc'; t0 = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    meta_f = [f for f in requests.get('https://api.figshare.com/v2/articles/27261219', timeout=120).json()['files'] if f['id'] == 64650261][0]
    size = int(meta_f['size']); assert meta_f['computed_md5'] == KOLF['md5']
    path = WORK / 'kolf' / KOLF['file']; path.parent.mkdir(parents=True, exist_ok=True)
    log('disk', shutil.disk_usage(str(WORK)), 'file bytes', size)
    assert shutil.disk_usage(str(WORK)).free > size + 5e9 or (path.exists() and path.stat().st_size == size), 'not enough disk'
    if not (path.exists() and (path.parent / 'download.done').exists()):
        parallel_download(KOLF['url'], path, size, threads=args.threads)
        (path.parent / 'download.done').write_text('ok')
    log('computing md5')
    m, sh = digests(path); assert m == KOLF['md5'], f'md5 mismatch {m}'
    log('verified md5', m, 'sha256', sh[:12])
    info = dict(url=KOLF['url'], file=KOLF['file'], bytes=size, md5=m, sha256=sh, source_checksum='md5 (figshare)')
    with h5py.File(path, 'r') as h:
        o = h['obs']
        cat = lambda k: (_dec(o[k]['categories'][:]).astype(str), o[k]['codes'][:].astype(np.int64))
        tc_n, tc = cat('gene_target'); ec_n, ec = cat('gene_target_ensembl_id'); ch_n, ch = cat('channel')
        assert (tc >= 0).all() and (ch >= 0).all() and (ec >= 0).all()
        assert (o['n_gRNA'][:] == 1).all() and not o['outlier'][:].any()
        total_obs = o['total_counts'][:].astype(np.float64)
        gene = tc_n[tc]; ensc = ec_n[ec]; is_ctrl = gene == 'NTC'; n_cells = len(gene)
        var = h['var']; ens = _dec(var['gene_ids'][:]).astype(str); sym = _dec(var[var.attrs['_index']][:]).astype(str)
        counts = h['layers/counts']
        assert tuple(counts.attrs['shape']) == (n_cells, len(ens)) and counts.attrs['encoding-type'] == 'csc_matrix'
        totals, gsum = csc_totals(counts, n_cells)
        match = float(np.mean(np.abs(totals - total_obs) < 0.5))
        log('share of cells whose matrix row sum equals total_counts', match)
        assert totals.min() > 0
        perts = np.unique(gene[~is_ctrl]); pm = {g: i for i, g in enumerate(perts)}
        pert = np.array([-1 if c else pm[g] for g, c in zip(gene, is_ctrl)], dtype=np.int64)
        pe = pd.DataFrame(dict(g=gene[~is_ctrl], e=ensc[~is_ctrl])).drop_duplicates()
        assert not pe.g.duplicated().any(), 'a target symbol maps to two Ensembl ids'
        ensp = pe.set_index('g').loc[perts].e.values
        gi = {g: i for i, g in enumerate(ens)}
        tcol = np.array([gi.get(e, -1) for e in ensp], dtype=np.int64)
        keep = np.flatnonzero(gsum / n_cells >= MIN_MEAN_UMI)
        log('cells', n_cells, 'perturbations', len(perts), 'targets in gene table', int((tcol >= 0).sum()), 'genes kept', len(keep))
        Z, resid, ctrl_expr, ncell, meta = csc_effects(counts, totals, ch, pert, is_ctrl, len(ch_n), len(perts), tcol, keep)
    keepr = ncell >= MIN_CELLS
    g2 = pd.DataFrame(dict(ensembl_gene=ens[keep], symbol=sym[keep])); gi2 = {g: i for i, g in enumerate(g2.ensembl_gene)}
    Z = Z[keepr]
    rows = pd.DataFrame(dict(perturbation_id=perts, target_symbol=perts, target_ensembl=np.where(pd.Series(ensp).str.startswith('ENSG'), ensp, None), modality='CRISPRi',
                             cell_type='KOLF2.1J iPSC', n_cells=ncell, on_target_effect=resid, control_expr=ctrl_expr, is_control=False))[keepr].reset_index(drop=True)
    rows['on_target_z'] = [float(Z[i, gi2[t]]) if isinstance(t, str) and t in gi2 else np.nan for i, t in enumerate(rows.target_ensembl)]
    rows['primary'] = primary_flag(rows)
    assert rows.primary.sum() > 1000, 'almost no primary perturbation'
    meta.update(cells_total=n_cells, share_row_sum_equals_total_counts=match, genes_total=len(ens), genes_kept=len(keep), perturbations_total=len(perts),
                perturbations_below_min_cells=int((~keepr).sum()))
    save_dataset(name, Z, rows[ROW_COLS], g2, dict(
        source='KOLF2.1J iPSC genome-scale CRISPRi atlas, Nat Biotechnol 2026 (s41587-026-03199-w); figshare+ 27261219', accession='figshare:27261219', license='CC BY 4.0',
        raw_files=[info], cell_type='KOLF2.1J iPSC', modality='CRISPRi', effect_definition=RECIPE,
        on_target_effect_definition='perturbed mean / batch-matched control mean of the target gene (scaled counts)', processing=meta, started_utc=t0))


PARTS = dict(replogle=part_replogle, repro=part_repro, nadig=part_nadig, orion=part_orion, kolf=part_kolf)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--parts', required=True); ap.add_argument('--cell', choices=['HCT116', 'HEK293T']); ap.add_argument('--workers', type=int, default=5)
    ap.add_argument('--limit', type=int, default=0, help='test only: first N parquet files')
    ap.add_argument('--threads', type=int, default=16, help='parallel ranges for the large iPSC file')
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True); rc = 0
    for part in args.parts.split(','):
        try:
            log('PART', part, 'start'); PARTS[part](args); log('PART', part, 'done')
        except Exception:
            rc = 1; log('PART', part, 'FAILED'); traceback.print_exc(); (OUT / f'FAILED_{part}.txt').write_text(traceback.format_exc())
    log('exit', rc); sys.exit(rc)
