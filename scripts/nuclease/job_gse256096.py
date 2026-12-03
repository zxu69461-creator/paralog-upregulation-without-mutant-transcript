"""Colab job (lane nuclease, tadapt): El-Brolosy ... Weissman 2026 Science K562 Cas9 Perturb-seq, wild-type arm (GEO GSE256096).
Definitions: notes/nuclease.md sections 1.2-1.6 (written before this ran).
Outputs in $OUT_DIR: effect_f16.npy (perturbation x gene, mean gemgroup z against non-targeting cells), rows.tsv, genes.tsv,
manifest_job.json (files with bytes/md5/sha256, QC counts, lane mapping, self-test). Any failed check or empty result raises.
LOCAL_DIR=<dir> skips the download and reads the files there (used for the local synthetic test)."""
import os, re, sys, json, time, gzip, hashlib, subprocess, collections
from pathlib import Path
import numpy as np, pandas as pd, h5py
import scipy, scipy.sparse as sp

BASE = 'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE256nnn/GSE256096/suppl/'
H5 = 'GSE256096_WT_filtered_feature_bc_matrix.h5'
LANES = ['MB1', 'MB2', 'MB3']
CALLS = {l: f'GSE256096_WT_{l}_protospacer_calls_per_cell.csv.gz' for l in LANES}
AGG = 'GSE256096_WT_aggregation.csv.gz'
CUTTING = {'MAGEA5', 'FOLH1B', 'TBC1D3B', 'SPATA31C2', 'ZNF806', 'OR4F29', 'OR1F1', 'OR2C1', 'OR3A1', 'OR3A2'}
MIN_GENES, MIN_CELLS, PAPER_MIN_CELLS, MIN_MEAN = 200, int(os.environ.get('MIN_CELLS', 25)), 40, 0.05

IN = Path(os.environ.get('IN_DIR', '.')); OUT = Path(os.environ.get('OUT_DIR', './out')); OUT.mkdir(parents=True, exist_ok=True)
WORK = Path(os.environ.get('LOCAL_DIR') or os.environ.get('WORK_DIR', '/content/work')); WORK.mkdir(parents=True, exist_ok=True)
man = dict(job='job_gse256096', accession='GSE256096', arm='WT', started=time.strftime('%F %T %Z'), files={}, qc={})
def log(*a): print(time.strftime('%H:%M:%S'), *a, flush=True)
def need(cond, msg):
    if not cond: raise RuntimeError(msg)
def find_in(name):
    for p in IN.rglob(name): return p
    raise FileNotFoundError(name)

def digest(p):
    m, s = hashlib.md5(), hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): m.update(b); s.update(b)
    return m.hexdigest(), s.hexdigest()

def server_length(url):
    for i in range(5):
        r = subprocess.run(['curl', '-sSIL', '--max-time', '120', url], capture_output=True, text=True)
        L = re.findall(r'(?im)^content-length:\s*(\d+)', r.stdout)
        if r.returncode == 0 and L: return int(L[-1])
        time.sleep(5 * (i + 1))
    raise RuntimeError('no Content-Length for ' + url)

def fetch(name):
    p = WORK / name; rec = {'url': BASE + name}
    if not os.environ.get('LOCAL_DIR'):
        n = server_length(BASE + name)
        for i in range(6):
            r = subprocess.run(['curl', '-sSL', '--retry', '3', '-C', '-', '--max-time', '1800', '-o', str(p), BASE + name])
            if p.exists() and p.stat().st_size == n: break
            log('retry', name, 'rc', r.returncode, 'size', p.stat().st_size if p.exists() else 0, 'of', n); time.sleep(5 * (i + 1))
        need(p.exists() and p.stat().st_size == n, f'{name}: size mismatch against server Content-Length {n}')
        rec['content_length'] = n
    need(p.exists() and p.stat().st_size > 0, f'{name}: missing or empty')
    if name.endswith('.gz'):
        with gzip.open(p, 'rb') as f:
            while f.read(1 << 22): pass                                   # CRC / truncation check
        rec['gzip_ok'] = True
    rec['bytes'] = p.stat().st_size; rec['md5'], rec['sha256'] = digest(p)
    man['files'][name] = rec; log('file', name, rec['bytes'], rec['md5'])
    return p

paths = {n: fetch(n) for n in [H5, AGG] + list(CALLS.values())}

# ---------------------------------------------------------------- matrix
with h5py.File(paths[H5], 'r') as h:
    m = h['matrix']; nf, nc = (int(x) for x in m['shape'][:])
    data, indices, indptr = m['data'][:], m['indices'][:], m['indptr'][:]
    dec = lambda a: np.array([x.decode() for x in a])
    barcodes = dec(m['barcodes'][:]); fid = dec(m['features']['id'][:]); fname = dec(m['features']['name'][:]); ftype = dec(m['features']['feature_type'][:])
need(len(barcodes) == nc and len(fid) == nf and indptr[-1] == len(data), 'h5 dimensions inconsistent')
need(np.all(data[: 10_000_000] == np.round(data[: 10_000_000])) and data.min() >= 0, 'matrix is not raw counts')
X = sp.csc_matrix((data.astype(np.float64), indices, indptr), shape=(nf, nc))
gex = np.where(ftype == 'Gene Expression')[0]
Xg = X[gex, :].T.tocsr(); del X
gid, gsym = fid[gex], fname[gex]
need(len(set(gid)) == len(gid), 'duplicate gene ids')
n_genes = np.diff((Xg > 0).tocsr().indptr); total = np.asarray(Xg.sum(1)).ravel()
man['qc']['matrix'] = dict(features=nf, barcodes=nc, gene_features=len(gex), guide_features=int((ftype == 'CRISPR Guide Capture').sum()),
                           median_umi_all=float(np.median(total)), median_genes_all=float(np.median(n_genes)), cells_ge200_genes=int((n_genes >= MIN_GENES).sum()))
log('matrix', man['qc']['matrix'])

# ---------------------------------------------------------------- lanes and guide calls
core = np.array([b.rsplit('-', 1)[0] for b in barcodes]); suffix = np.array([b.rsplit('-', 1)[1] for b in barcodes])
sufs = sorted(set(suffix)); need(len(sufs) == len(LANES), f'barcode suffixes {sufs} do not match {len(LANES)} lanes')
calls = {l: pd.read_csv(paths[CALLS[l]]) for l in LANES}
ov = {}
for l, d in calls.items():
    c = d.cell_barcode.str.rsplit('-', n=1).str[0]; need(c.is_unique, l + ': duplicated barcodes in calls')
    ov[l] = {s: float(c.isin(set(core[suffix == s])).mean()) for s in sufs}
lane_suffix = {l: max(ov[l], key=ov[l].get) for l in LANES}
need(len(set(lane_suffix.values())) == len(LANES), f'lane mapping not one-to-one: {ov}')
for l in LANES:
    other = max(v for s, v in ov[l].items() if s != lane_suffix[l])
    need(ov[l][lane_suffix[l]] >= 0.95 and other <= 0.5, f'ambiguous lane mapping for {l}: {ov[l]}')
agg = pd.read_csv(paths[AGG]); agg_order = [re.sub(r'_fixed$', '', s) for s in agg.iloc[:, 0]]
man['qc']['lanes'] = dict(overlap=ov, assigned=lane_suffix, aggregation_csv_order=agg_order,
                          agrees_with_aggregation=bool(all(lane_suffix[l] == str(agg_order.index(l) + 1) for l in LANES)))
log('lanes', man['qc']['lanes'])

bidx = {b: i for i, b in enumerate(barcodes)}
cell_target = np.full(nc, None, dtype=object); cell_lane = np.array([{v: k for k, v in lane_suffix.items()}[s] for s in suffix])
cat = collections.Counter()
for l, d in calls.items():
    for bc, feats in zip(d.cell_barcode, d.feature_call):
        i = bidx.get(bc.rsplit('-', 1)[0] + '-' + lane_suffix[l])
        if i is None: cat['call_without_matrix_cell'] += 1; continue
        g = set(str(feats).split('|')); t = {re.sub(r'-[12]$', '', x) for x in g}
        if len(t) == 1:
            t = t.pop()
            if g == {t + '-1', t + '-2'}: cell_target[i] = t; cat['both_guides_one_target'] += 1
            else: cat['single_guide_only'] += 1
        else: cat['guides_of_two_or_more_targets'] += 1
keep = np.array([t is not None for t in cell_target]) & (n_genes >= MIN_GENES)
cat['cells_in_matrix_without_call'] = nc - sum(cat[k] for k in ['both_guides_one_target', 'single_guide_only', 'guides_of_two_or_more_targets'])
cat['assigned_and_ge200_genes'] = int(keep.sum())
man['qc']['guide_calls'] = dict(cat); log('guides', dict(cat))
need(keep.sum() > 5000, 'implausibly few assigned cells')

is_ctrl = np.array([bool(t) and str(t).startswith('non-targeting') for t in cell_target]) & keep
M = float(np.median(total[is_ctrl]))
man['qc']['controls'] = dict(cells=int(is_ctrl.sum()), median_umi_M=M, per_pair=dict(collections.Counter(cell_target[is_ctrl])),
                             per_lane=dict(collections.Counter(cell_lane[is_ctrl])))
log('controls', man['qc']['controls'])
need(is_ctrl.sum() >= 300 and all(((cell_lane == l) & is_ctrl).sum() >= 50 for l in LANES), 'too few non-targeting control cells')
Xn = (sp.diags(np.where(total > 0, M / np.maximum(total, 1), 0.0)) @ Xg).tocsr()

# ---------------------------------------------------------------- per-lane control statistics
mu = {}; sd = {}
for l in LANES:
    C = Xn[np.where(is_ctrl & (cell_lane == l))[0]]; n = C.shape[0]
    mu[l] = np.asarray(C.sum(0)).ravel() / n
    ss = np.asarray(C.multiply(C).sum(0)).ravel()
    sd[l] = np.sqrt(np.clip((ss - n * mu[l] ** 2) / (n - 1), 0, None))
C = Xn[np.where(is_ctrl)[0]]
mean_ctrl = np.asarray(C.mean(0)).ravel(); frac_ctrl = np.asarray((C > 0).mean(0)).ravel(); del C
repl = set(find_in('replogle_k562_genes.txt').read_text().split())
in_repl = np.array([g in repl for g in gid])
sd_ok = np.logical_and.reduce([sd[l] > 1e-12 for l in LANES])
uni = ((mean_ctrl >= MIN_MEAN) | in_repl) & sd_ok
man['qc']['genes'] = dict(universe=int(uni.sum()), mean_ge_threshold=int(((mean_ctrl >= MIN_MEAN) & sd_ok).sum()), replogle_listed_in_reference=int(in_repl.sum()),
                          replogle_in_universe=int((in_repl & uni).sum()), replogle_dropped_zero_sd=int((in_repl & ~sd_ok).sum()), replogle_total=len(repl))
log('genes', man['qc']['genes']); need(uni.sum() > 5000, 'gene universe too small')

# ---------------------------------------------------------------- effects: mean over cells of (x - mu_lane) / sd_lane
targets = sorted(t for t, n in collections.Counter(cell_target[keep]).items() if n >= MIN_CELLS)
dropped = {t: n for t, n in collections.Counter(cell_target[keep]).items() if n < MIN_CELLS}
nt_pairs = [t for t in targets if t.startswith('non-targeting')]; targets = [t for t in targets if t not in nt_pairs] + nt_pairs
need(len(targets) - len(nt_pairs) >= 20, 'fewer than 20 perturbations pass the cell threshold')
tix = {t: i for i, t in enumerate(targets)}
cells = np.where(keep)[0]; cells = cells[[cell_target[c] in tix for c in cells]]
nP = np.zeros((len(targets), len(LANES)))
effect = np.zeros((len(targets), int(uni.sum()))); S = {}
for k, l in enumerate(LANES):
    cl = cells[cell_lane[cells] == l]
    A = sp.csr_matrix((np.ones(len(cl)), ([tix[cell_target[c]] for c in cl], np.arange(len(cl)))), shape=(len(targets), len(cl)))
    S[l] = (A @ Xn[cl]).tocsr(); nP[:, k] = np.asarray(A.sum(1)).ravel()
    Sd = S[l][:, np.where(uni)[0]].toarray()
    effect += (Sd - nP[:, [k]] * mu[l][uni][None, :]) / sd[l][uni][None, :]
n_cells = nP.sum(1); effect /= n_cells[:, None]
need(np.isfinite(effect).all() and np.abs(effect).max() < 6e4, 'non-finite or float16-overflow effects')

# self-test: direct per-cell z mean for the first, middle and last perturbation must equal the matrix formula
err = 0.0
for p in [0, len(targets) // 2, len(targets) - 1]:
    cp = cells[cell_target[cells] == targets[p]]
    Z = np.vstack([(Xn[c][:, np.where(uni)[0]].toarray()[0] - mu[cell_lane[c]][uni]) / sd[cell_lane[c]][uni] for c in cp])
    err = max(err, float(np.abs(Z.mean(0) - effect[p]).max()))
need(err < 1e-8, f'self-test failed: {err}')
man['qc']['self_test_max_abs_difference'] = err
ctrl_z_mean = float(np.abs(sum(((np.asarray(Xn[np.where(is_ctrl & (cell_lane == l))[0]][:, np.where(uni)[0]].sum(0)).ravel() - ((is_ctrl & (cell_lane == l)).sum()) * mu[l][uni]) / sd[l][uni]) for l in LANES) / is_ctrl.sum()).max())
man['qc']['pooled_control_mean_z_max_abs'] = ctrl_z_mean; need(ctrl_z_mean < 1e-8, 'pooled controls are not centred on zero')

# ---------------------------------------------------------------- target ids and on-target effect
hg = pd.read_csv(find_in('hgnc_symbol_map.tsv'), sep='\t', dtype=str)
sym2idx = collections.defaultdict(list)
for i, s in enumerate(gsym): sym2idx[s].append(i)
id2idx = {g: i for i, g in enumerate(gid)}
def locate(sym):
    if len(sym2idx.get(sym, [])) == 1: return sym2idx[sym][0], 'reference_symbol'
    q = hg[hg['query'] == sym]; q = q[q['how'] == 'approved'] if (q['how'] == 'approved').any() else q
    hits = sorted({id2idx[e] for e in q.ensembl_gene if e in id2idx} | {sym2idx[s][0] for s in q.symbol_current if len(sym2idx.get(s, [])) == 1})
    if len(hits) == 1: return hits[0], 'hgnc_' + '/'.join(sorted(set(q['how'])))
    return None, 'unmapped'

ufull = np.where(uni)[0]; upos = {g: j for j, g in enumerate(ufull)}
rows = []
for p, t in enumerate(targets):
    ntg = t.startswith('non-targeting')
    gi, how = (None, 'non_targeting') if ntg else locate(t)
    r = dict(perturbation_id=f'GSE256096_WT_{t}', target_symbol=t, target_ensembl=(gid[gi] if gi is not None else ''), modality='nuclease', cell_type='K562',
             n_cells=int(n_cells[p]), on_target_effect=np.nan, on_target_z=np.nan, on_target_ctrl_mean_umi=np.nan, on_target_pert_mean_umi=np.nan,
             on_target_frac_cells_detected=np.nan, control_class=('non_targeting' if ntg else 'cutting_nonexpressed' if t in CUTTING else 'targeting'),
             ge40_cells=bool(n_cells[p] >= PAPER_MIN_CELLS), reference_symbol=(gsym[gi] if gi is not None else ''), id_mapping=how, background='WT')
    for k, l in enumerate(LANES): r[f'n_cells_{l}'] = int(nP[p, k])
    if gi is not None:
        pm = sum(S[l][p, gi] for l in LANES) / n_cells[p]
        cm = sum(nP[p, k] * mu[l][gi] for k, l in enumerate(LANES)) / n_cells[p]
        cp = cells[cell_target[cells] == t]
        r['on_target_ctrl_mean_umi'] = float(cm); r['on_target_pert_mean_umi'] = float(pm)
        r['on_target_frac_cells_detected'] = float((Xg[cp][:, [gi]].toarray() > 0).mean())
        if mean_ctrl[gi] >= MIN_MEAN: r['on_target_effect'] = float(pm / cm)
        if all(sd[l][gi] > 1e-12 for l in LANES):
            r['on_target_z'] = float(sum((S[l][p, gi] - nP[p, k] * mu[l][gi]) / sd[l][gi] for k, l in enumerate(LANES)) / n_cells[p])
            if gi in upos: need(abs(r['on_target_z'] - effect[p, upos[gi]]) < 1e-8, 'on-target z disagrees with matrix for ' + t)
    rows.append(r)
rows = pd.DataFrame(rows)
tg = rows[rows.control_class == 'targeting']
man['qc']['perturbations'] = dict(rows=len(rows), targeting=len(tg), cutting_nonexpressed=int((rows.control_class == 'cutting_nonexpressed').sum()),
    non_targeting_rows=len(nt_pairs), targeting_ge40=int(tg.ge40_cells.sum()), unmapped_targets=rows[(rows.id_mapping == 'unmapped')].target_symbol.tolist(),
    dropped_below_min_cells={k: int(v) for k, v in dropped.items()}, median_cells=float(tg.n_cells.median()),
    on_target_remaining_median=float(tg.on_target_effect.median()), on_target_remaining_quartiles=[float(x) for x in tg.on_target_effect.quantile([.25, .75])],
    on_target_z_negative_share=float((tg.on_target_z.dropna() < 0).mean()), targeting_with_on_target_ratio=int(tg.on_target_effect.notna().sum()))
log('perturbations', man['qc']['perturbations'])

genes = pd.DataFrame(dict(ensembl_gene=gid[uni], symbol=gsym[uni], mean_umi_ctrl=mean_ctrl[uni], frac_ctrl_cells_detected=frac_ctrl[uni], in_replogle_k562=in_repl[uni]))
E = effect.astype(np.float16)
np.save(OUT / 'effect_f16.npy', E); rows.to_csv(OUT / 'rows.tsv', sep='\t', index=False); genes.to_csv(OUT / 'genes.tsv', sep='\t', index=False)
man['outputs'] = {n: dict(bytes=(OUT / n).stat().st_size, md5=digest(OUT / n)[0], sha256=digest(OUT / n)[1]) for n in ['effect_f16.npy', 'rows.tsv', 'genes.tsv']}
man['shape'] = list(E.shape)
man['params'] = dict(min_genes=MIN_GENES, min_cells=MIN_CELLS, paper_min_cells=PAPER_MIN_CELLS, min_mean_ctrl_umi=MIN_MEAN, control='all non-targeting cells (both guides of one pair)', ddof=1, clipping=None)
man['versions'] = dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__, h5py=h5py.__version__)
man['finished'] = time.strftime('%F %T %Z')
json.dump(man, open(OUT / 'manifest_job.json', 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
log('done', E.shape)
