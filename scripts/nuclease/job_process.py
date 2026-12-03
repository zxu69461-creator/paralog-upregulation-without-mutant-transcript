"""Colab phase 2 (lane nuclease): process the datasets downloaded by job_probe.py into the output contract.
Definitions: notes/nuclease.md 1.3-1.7, 1.9, 2.1. PARTS env (comma list) selects datasets. Each dataset writes out/<name>/;
a failure in one part is recorded and the job exits non-zero at the end."""
import os, sys, json, time, traceback, subprocess
from pathlib import Path
import numpy as np, pandas as pd
import scipy, scipy.sparse as sp

IN = Path(os.environ.get('IN_DIR', '.')); OUT = Path(os.environ.get('OUT_DIR', './out')); W = Path(os.environ.get('WORK_DIR', '/content/work'))
SCRIPTS = next(IN.rglob('sc_effects.py')).parent; sys.path.insert(0, str(SCRIPTS))
import sc_effects
from sc_effects import need
import loaders

def log(*a): print(time.strftime('%H:%M:%S'), *a, flush=True)
def inp(name):
    p = next(IN.rglob(name), None); need(p is not None, 'missing input ' + name); return p

DL = json.load(open(W / 'downloads.json'))
GM = loaders.GeneMap(inp('replogle_k562_gene_names.tsv').parent)
REPL = set(inp('replogle_k562_genes.txt').read_text().split())
VERS = dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__)
STARTED = time.strftime('%F %T %Z')

def finish(man, outdir, raw):
    man.update(files={n: DL[n] for n in raw}, versions=VERS, started=STARTED)
    json.dump(man, open(Path(outdir) / 'manifest_job.json', 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))

def sc_run(name, X, genes, cells, ref_class, cell_type, modality, targets, raw, extra=None):
    ids = GM.many(genes); tmap = {t: GM.one(t) for t in targets}
    extra = dict(extra or {}, gene_symbols=int(len(genes)), gene_symbols_mapped=int(sum(bool(i) for i in ids)), target_symbols_without_id=sorted(t for t, e in tmap.items() if not e))
    man = sc_effects.run(X, ids, genes, cells, ref_class, OUT / name, name, cell_type, modality, tmap, REPL, log=log, extra_qc=extra)
    finish(man, OUT / name, raw)

# ---------------------------------------------------------------- Drepanos 2026 head-to-head (Seurat exports)
def drepanos(cell_line, days):
    g = pd.read_csv(inp('drepanos_guides.csv'))
    g['target'] = g.guide_id_long.str.replace(r'_[ACGT]+$', '', regex=True)
    g = g.drop_duplicates(['guide_id_long'])
    g.loc[g.guide_id_long.str.contains('CONTROL'), 'modality'] = 'negative_control'
    info = g.set_index('guide_id_long')[['guide_id_short', 'target', 'modality']]
    blocks, seen = [], {}
    for day in days:
        X, genes, meta = loaders.read_seurat_export(W / f'seurat_{cell_line}_{day}')
        need('Guide' in meta, f'{day}: no Guide column ({list(meta.columns)})')
        unknown = sorted(set(meta.Guide.dropna()) - set(info.index)); need(not unknown, f'{day}: guides not in the guide table: {unknown[:5]}')
        gm = info.reindex(meta.Guide)
        meta = meta.assign(guide_short=gm.guide_id_short.values, target_gene=gm.target.values, guide_modality=gm.modality.values)
        if day == 'Day14':
            run = meta['orig.ident'].astype(str)
            meta['run_modality'] = np.where(run.str.contains('CRISPRi'), 'CRISPRi', np.where(run.str.contains('CRISPRko'), 'CRISPRko', ''))
            need((meta.run_modality != '').all(), f'Day14: cannot tell the run of some cells from orig.ident: {run.value_counts().to_dict()}')
            meta['replicate'] = 'run'
        else:
            suf = meta.cell.astype(str).str.extract(r'_([12])$')[0]
            meta['replicate'] = suf.fillna('single').map(lambda s: 'rep' + s if s != 'single' else 'single')
        seen[day] = dict(cells=int(len(meta)), orig_ident=meta['orig.ident'].astype(str).value_counts().to_dict() if 'orig.ident' in meta else {},
                         replicates=meta.replicate.value_counts().to_dict(), metadata_modality=meta['modality'].astype(str).value_counts().to_dict() if 'modality' in meta else {},
                         guide_table_modality=meta.guide_modality.astype(str).value_counts().to_dict())
        blocks.append((day, X, genes, meta))
    log('drepanos', cell_line, json.dumps(seen)[:1500])
    for mod, label in [('CRISPRko', 'nuclease'), ('CRISPRi', 'CRISPRi')]:
        parts, excluded = [], {}
        for day, X, genes, meta in blocks:
            ctrl = (meta.guide_modality == 'negative_control').values
            if day == 'Day14':                                       # separate runs: modality known from the run
                inrun = (meta.run_modality == mod).values
                tgt = inrun & ~ctrl & meta.guide_modality.isin([mod, 'either']).values
                ctl = inrun & ctrl
            else:                                                    # pooled run: modality known only from guides unique to one library
                tgt = (meta.guide_modality == mod).values
                ctl = ctrl
                excluded[day] = int((meta.guide_modality == 'either').sum())
            sel = np.where(tgt | ctl)[0]
            c = pd.DataFrame(dict(target=np.where(ctl[sel], meta.guide_short.values[sel], meta.target_gene.values[sel]),
                                  cclass=np.where(ctl[sel], 'intergenic_control', 'targeting'), batch=meta.replicate.values[sel], condition=day))
            parts.append((X[sel], genes, c))
        X, genes, cells = loaders.stack_by_gene(parts); del parts
        targets = sorted(set(cells.target[cells.cclass == 'targeting']))
        sc_run(f'Drepanos2026_{cell_line}_{label}', X, genes, cells, 'intergenic_control', cell_type=cell_line, modality=label, targets=targets,
               raw=[f'{cell_line}_{d}.Rds' for d in days],
               extra=dict(per_day=seen, cells_with_guides_shared_by_both_libraries_excluded_in_pooled_runs=excluded,
                          control_note='days other than 14 pool both modalities in one run, so intergenic control cells are a mixture of the Cas9 and dCas9-KRAB lines; day 14 runs and controls are modality-specific'))

# ---------------------------------------------------------------- harmonised h5ad files (scPerturb, GEO)
def h5ad_run(name, fname, build, cell_type, extra=None, ids_from_var=None):
    import anndata as ad
    a = ad.read_h5ad(W / fname); X = a.X.tocsr() if sp.issparse(a.X) else sp.csr_matrix(a.X)
    o = a.obs; genes = np.array(a.var_names, dtype=object)
    cells, ref, info = build(o)                       # cells: target, cclass, batch, condition ('' target = excluded)
    total = np.asarray(X.sum(1)).ravel()
    keep = np.where((cells.target.values != '') & (cells.cclass.values != 'excluded'))[0]
    X, cells, total = X[keep], cells.iloc[keep].reset_index(drop=True), total[keep]
    targets = sorted(set(cells.target[cells.cclass == 'targeting']))
    if ids_from_var is None:
        ids = GM.many(genes); tmap = {t: GM.one(t) for t in targets}
    else:
        ids = ids_from_var(a.var); s2i = {g: i for g, i in zip(genes, ids) if i}
        tmap = {t: s2i.get(t) or GM.one(t) for t in targets}
    ex = dict(extra or {}, **info, gene_symbols=int(len(genes)), gene_symbols_mapped=int(sum(bool(i) for i in ids)), target_symbols_without_id=sorted(t for t, e in tmap.items() if not e),
              source_cells=int(len(o)))
    man = sc_effects.run(X, ids, genes, cells, ref, OUT / name, name, cell_type, 'nuclease', tmap, REPL, log=log, extra_qc=ex, total=total)
    finish(man, OUT / name, [fname])

def cells_frame(target, cclass, batch, condition):
    return pd.DataFrame(dict(target=np.asarray(target, dtype=object), cclass=np.asarray(cclass, dtype=object), batch=np.asarray(batch, dtype=object), condition=np.asarray(condition, dtype=object)))

def shifrut():
    def build(o):
        single = (o.guide_counts.astype(str) == '1').values; t = o.target.astype(str).values; ok = single & (t != 'nan')
        ctrl = ok & (t == 'NonTarget')
        cond = o['sample'].astype(str).str.split('_').str[1].values; donor = o['sample'].astype(str).str.split('_').str[0].values
        need(set(cond) == {'stim', 'nostim'}, f'unexpected samples {sorted(set(o["sample"].astype(str)))}')
        c = cells_frame(np.where(ok, np.where(ctrl, 'NonTarget', t), ''), np.where(ctrl, 'non_targeting', np.where(ok, 'targeting', 'excluded')), donor, cond)
        return c, 'non_targeting', dict(cells_with_one_guide=int(single.sum()), cells_with_no_or_several_guides_excluded=int((~single).sum()))
    h5ad_run('Shifrut2018_CD8T', 'ShifrutMarson2018.h5ad', build, 'primary human CD8+ T cells')

def datlinger2017():
    def build(o):
        p = o.perturbation.astype(str).values; ctrl = p == 'control'; t = o.target.astype(str).values
        need(((t != 'nan') | ctrl).all(), 'perturbed cells without a target')
        c = cells_frame(np.where(ctrl, 'control', t), np.where(ctrl, 'non_targeting', 'targeting'), o.replicate.astype(str).values, o.perturbation_2.astype(str).values)
        return c, 'non_targeting', dict(control_cells=int(ctrl.sum()))
    h5ad_run('Datlinger2017_Jurkat', 'DatlingerBock2017.h5ad', build, 'Jurkat')

def datlinger2021():
    def build(o):
        p = o.perturbation.astype(str); ctrl = (p == 'control').values; gene = p.str.replace(r'_\d+$', '', regex=True).values
        need(ctrl.sum() > 0 and p[~ctrl].str.match(r'^[A-Z0-9-]+_\d+$').all(), f'unexpected perturbation labels {sorted(set(p))[:10]}')
        c = cells_frame(np.where(ctrl, 'control', gene), np.where(ctrl, 'non_targeting', 'targeting'), np.repeat('all', len(o)), o.perturbation_2.astype(str).values)
        return c, 'non_targeting', dict(control_cells=int(ctrl.sum()))
    h5ad_run('Datlinger2021_Jurkat', 'DatlingerBock2021.h5ad', build, 'Jurkat', ids_from_var=lambda v: np.array([str(x) if str(x).startswith('ENSG') else '' for x in v.ensembl_id], dtype=object))

def memento():
    def ids(v):
        cols = [c for c in v.columns if c.startswith('gene_ids')]
        first = v[cols].astype(object).where(lambda d: d.notna() & (d.astype(str) != 'nan')).bfill(axis=1).iloc[:, 0].astype(str)
        for c in cols:
            x = v[c].astype(str); need(((x == first) | (x == 'nan')).all(), f'gene id columns disagree: {c}')
        out = np.array([x if x.startswith('ENSG') else '' for x in first], dtype=object)
        dup = pd.Series(out).duplicated().values & (out != ''); out[dup] = ''
        return out
    def build(o):
        g = pd.DataFrame({i: o[f'guide{i}_cov'].astype(str).str.split('.').str[0] for i in (1, 2, 3, 4)}).replace('nan', '')
        genes = g.apply(lambda r: sorted(set(r) - {''}), axis=1)
        one = (genes.str.len() == 1).values; gene = np.array([x[0] if len(x) == 1 else '' for x in genes], dtype=object)
        wt = (o.WT.astype(str) == 'T').values
        G = o[[f'guide{i}_cov' for i in (1, 2, 3, 4)]].astype(str)
        uncut = set(G.guide1_cov[wt]); need(len(uncut) == 14, f'expected the 14 uncut guides, found {len(uncut)}')
        has_uncut = G.isin(uncut).any(axis=1).values
        tg = one & ~wt & ~has_uncut
        c = cells_frame(np.where(wt, 'uncut_control', np.where(tg, gene, '')), np.where(wt, 'uncut_control', np.where(tg, 'targeting', 'excluded')),
                        o.donor.astype(str).values, np.repeat('activated', len(o)))
        return c, 'uncut_control', dict(uncut_control_cells=int(wt.sum()), uncut_definition='authors: cells carrying sgRNAs with cutting efficiency < 2% (obs column WT)',
                                        uncut_guides=sorted(uncut), cells_with_guides_for_two_or_more_genes_excluded=int((~one & ~wt).sum()),
                                        other_cells_carrying_an_uncut_guide_excluded=int((one & ~wt & has_uncut).sum()))
    h5ad_run('Memento2024_CD4T', 'GSE274751_tfko.sng.guides.full.ct.h5ad', build, 'primary human CD4+ T cells', ids_from_var=ids)

# ---------------------------------------------------------------- GSE250558 (10x h5 + protospacer calls, standard libraries only)
def gse250558():
    import h5py, re
    G = W / 'gse250558'
    ref = pd.read_csv(W / 'GSE250558_feature_ref.csv.gz'); g2t = dict(zip(ref['id'], ref.target_gene_name))
    blocks, qc, raw = [], {}, ['GSE250558_RAW.tar', 'GSE250558_feature_ref.csv.gz']
    h5s = sorted(p for p in G.glob('GSM*_untargeted.count_matrix.h5')); need(len(h5s) == 6, f'expected 6 untargeted matrices, found {len(h5s)}')
    ids = names = None
    for p in h5s:
        key = re.match(r'GSM\d+_(Hek\d+h(?:_R2)?)_untargeted', p.name).group(1)
        calls_p = list(G.glob(f'GSM*_{key}_untargeted.protospacer_calls_per_cell.csv.gz')); need(len(calls_p) == 1, f'{key}: guide call file not unique')
        with h5py.File(p, 'r') as h:
            m = h['matrix']; nf, nc = (int(x) for x in m['shape'][:])
            X = sp.csc_matrix((m['data'][:].astype(np.float64), m['indices'][:], m['indptr'][:]), shape=(nf, nc))
            bc = np.array([x.decode() for x in m['barcodes'][:]]); ft = np.array([x.decode() for x in m['features']['feature_type'][:]])
            fid = np.array([x.decode() for x in m['features']['id'][:]], dtype=object); fnm = np.array([x.decode() for x in m['features']['name'][:]], dtype=object)
        gex = ft == 'Gene Expression'; X = X[np.where(gex)[0]].T.tocsr()
        if ids is None: ids, names = fid[gex], fnm[gex]
        need(np.array_equal(ids, fid[gex]), 'gene order differs between samples')
        d = pd.read_csv(calls_p[0]); cmap = {}
        unknown = {x for s in d.feature_call for x in s.split('|')} - set(g2t); need(not unknown, f'guides missing from feature_ref: {sorted(unknown)[:5]}')
        for b, s in zip(d.cell_barcode, d.feature_call): cmap[b] = {g2t[x] for x in s.split('|')}
        ov = float(np.isin(d.cell_barcode.values, bc).mean()); need(ov > 0.95, f'{key}: only {ov:.2f} of guide-called barcodes are in the matrix')
        tgt, cls = [], []
        for b in bc:
            s = cmap.get(b)
            if s is None or len(s) != 1 or 'RAF1' in s: tgt.append(''); cls.append('excluded'); continue
            t = next(iter(s))
            if t == 'Non-Targeting': tgt.append('NTC'); cls.append('non_targeting')
            elif t == 'Safe_Cutter': tgt.append('SAFE_CUTTER'); cls.append('cutting_control')
            else: tgt.append(t); cls.append('targeting')
        tm = re.match(r'Hek(\d+h)(_R2)?', key)
        c = cells_frame(tgt, cls, np.repeat('R2' if tm.group(2) else 'R1', len(bc)), np.repeat(tm.group(1), len(bc)))
        qc[key] = dict(barcodes=int(len(bc)), barcode_overlap_with_calls=ov, classes=c.cclass.value_counts().to_dict())
        keep = np.where(c.cclass.values != 'excluded')[0]
        tot = np.asarray(X.sum(1)).ravel()
        blocks.append((X[keep], c.iloc[keep], tot[keep]))
    X = sp.vstack([b[0] for b in blocks]).tocsr(); cells = pd.concat([b[1] for b in blocks], ignore_index=True); total = np.concatenate([b[2] for b in blocks])
    log('GSE250558', qc)
    targets = sorted(set(cells.target[cells.cclass == 'targeting']))
    refmap = dict(zip(ref.target_gene_name, ref.target_gene_id)); tmap = {t: refmap[t] for t in targets}
    need(all(tmap[t] in set(ids) for t in targets), 'a feature_ref gene id is not in the matrix')
    name = 'GSE250558_HEKRAFER'
    man = sc_effects.run(X, np.array(ids, dtype=object), np.array(names, dtype=object), cells, 'non_targeting', OUT / name, name, 'HEK-RAF-ER (HEK293-derived)', 'nuclease', tmap, REPL,
                         log=log, extra_qc=dict(per_sample=qc), total=total)
    finish(man, OUT / name, raw)

# ---------------------------------------------------------------- bulk arrayed knockouts
def bulk():
    import process_bulk
    process_bulk.install_r(W, log)
    for acc, f in [('GSE171677', 'GSE171677_RNA_UMI_dedup_counts.txt.gz'), ('GSE271788', 'GSE271788_dedup_counts.txt.gz')]:
        name = acc + '_CD4T'
        man = process_bulk.run(W / f, inp(acc + '_samples.tsv'), OUT / name, name, SCRIPTS, W, GM.hgnc, REPL, log)
        finish(man, OUT / name, [f])

PARTS = {'bulk': bulk, 'drepanos_K562': lambda: drepanos('K562', ['Day4', 'Day7', 'Day10', 'Day14']), 'drepanos_A549': lambda: drepanos('A549', ['Day7']),
         'memento': memento, 'shifrut': shifrut, 'datlinger2017': datlinger2017, 'datlinger2021': datlinger2021, 'gse250558': gse250558}

if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    wanted = [p for p in os.environ.get('PARTS', ','.join(PARTS)).split(',') if p]
    failed = []
    for p in wanted:
        log('=== part', p)
        try: PARTS[p]()
        except Exception:
            failed.append(p); log('PART', p, 'FAILED'); traceback.print_exc(); (OUT / f'FAILED_{p}.txt').write_text(traceback.format_exc())
    log('parts done', wanted, 'failed', failed)
    sys.exit(1 if failed else 0)
