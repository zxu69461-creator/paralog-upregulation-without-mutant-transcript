"""Generic single-cell perturbation effects (notes/nuclease.md 1.3, 1.6, 2.1): per condition, counts are normalised to the
median total of the reference control cells, standardised gene-wise per batch against those cells (z = (x - mu) / sd) and
averaged over the cells of each perturbation. Same construction as job_gse256096.py / the Replogle normalised pseudobulk."""
import hashlib, json, time, collections
from pathlib import Path
import numpy as np, pandas as pd
import scipy.sparse as sp

MIN_CELLS, PAPER_MIN_CELLS, MIN_MEAN, MIN_REF_PER_BATCH, MIN_REF_TOTAL = 25, 40, 0.05, 30, 50

def need(c, m):
    if not c: raise RuntimeError(m)

def digest(p):
    m, s = hashlib.md5(), hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): m.update(b); s.update(b)
    return m.hexdigest(), s.hexdigest()

def run(X, gene_ens, gene_sym, cells, ref_class, outdir, dataset, cell_type, modality, target_ens_of, replogle, log=print, extra_qc=None, total=None):
    """X: cells x genes raw counts (CSR). cells: DataFrame with columns target (str, '' = excluded), cclass, batch, condition.
    ref_class: the cclass used as the z reference. target_ens_of: dict target label -> Ensembl id. replogle: set of ids.
    total: per-cell total counts over all measured genes (defaults to the row sums of X)."""
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    X = X.tocsr(); gene_ens = np.asarray(gene_ens, dtype=object); gene_sym = np.asarray(gene_sym, dtype=object)
    need(X.shape == (len(cells), len(gene_ens)), 'matrix shape does not match cell and gene tables')
    need(X.nnz > 0 and X.data.min() >= 0 and np.all(X.data[:5_000_000] == np.round(X.data[:5_000_000])), 'X is not a non-empty raw count matrix')
    mapped = np.array([bool(e) for e in gene_ens]); need(len(set(gene_ens[mapped])) == int(mapped.sum()), 'duplicate Ensembl ids among genes')
    total = np.asarray(X.sum(1)).ravel() if total is None else np.asarray(total, dtype=float)
    cells = cells.reset_index(drop=True)
    use = (cells.target.astype(str) != '') & (cells.cclass != 'excluded') & (total > 0)
    conds = sorted(cells[use].condition.astype(str).unique())
    qc = dict(cells_input=int(len(cells)), cells_used=int(use.sum()), conditions={}, extra=extra_qc or {})
    state, dropped = {}, {}
    ref_sum = np.zeros(X.shape[1]); ref_det = np.zeros(X.shape[1]); ref_n = 0; sd_ok = np.ones(X.shape[1], bool)
    for c in conds:
        idx = np.where(use.values & (cells.condition.astype(str).values == c))[0]
        ref = idx[cells.cclass.values[idx] == ref_class]
        need(len(ref) >= MIN_REF_TOTAL, f'{dataset} {c}: only {len(ref)} reference control cells')
        M = float(np.median(total[ref]))
        batch = cells.batch.astype(str).values.copy()
        per_batch = collections.Counter(batch[ref]); pooled = any(per_batch.get(b, 0) < MIN_REF_PER_BATCH for b in set(batch[idx]))
        if pooled: batch[idx] = 'all'
        Xn = (sp.diags(M / total[idx]) @ X[idx]).tocsr()
        pos = {g: i for i, g in enumerate(idx)}; mu, sd = {}, {}
        for b in sorted(set(batch[idx])):
            r = np.array([pos[i] for i in ref[batch[ref] == b]]); R = Xn[r]; n = len(r)
            mu[b] = np.asarray(R.sum(0)).ravel() / n; ss = np.asarray(R.multiply(R).sum(0)).ravel()
            sd[b] = np.sqrt(np.clip((ss - n * mu[b] ** 2) / (n - 1), 0, None)); sd_ok &= sd[b] > 1e-12
        R = Xn[np.array([pos[i] for i in ref])]; ref_sum += np.asarray(R.sum(0)).ravel(); ref_det += np.asarray((R > 0).sum(0)).ravel(); ref_n += len(ref); del R
        # per-perturbation, per-batch sums over all genes; z means follow from them because z is linear within a batch
        bat = batch[idx]; tgt = cells.target.astype(str).values[idx]; cls = cells.cclass.values[idx]
        cnt = collections.Counter(tgt); keys = sorted(t for t, n in cnt.items() if n >= MIN_CELLS)
        need(len(keys) > 0, f'{dataset} {c}: no perturbation with at least {MIN_CELLS} cells')
        dropped[c] = {t: int(n) for t, n in cnt.items() if n < MIN_CELLS}
        tix = {t: i for i, t in enumerate(keys)}; sel = np.array([t in tix for t in tgt]); bs = sorted(mu)
        S = {}; Ef = np.zeros((len(keys), X.shape[1])); nPB = np.zeros((len(keys), len(bs)))
        valid = np.logical_and.reduce([sd[b] > 1e-12 for b in bs]); safe = {b: np.where(valid, sd[b], 1.0) for b in bs}
        for k, b in enumerate(bs):
            cl = np.where(sel & (bat == b))[0]
            A = sp.csr_matrix((np.ones(len(cl)), ([tix[t] for t in tgt[cl]], np.arange(len(cl)))), shape=(len(keys), len(cl)))
            S[b] = (A @ Xn[cl]).tocsr(); nPB[:, k] = np.asarray(A.sum(1)).ravel()
            Ef += (S[b].toarray() - nPB[:, [k]] * mu[b][None, :]) / safe[b][None, :]
        n = nPB.sum(1); Ef /= n[:, None]; Ef[:, ~valid] = np.nan
        # self-test on one perturbation: direct per-cell mean of z must equal the aggregated formula
        p = len(keys) // 2; cp = np.where(sel & (tgt == keys[p]))[0]; vc = np.where(valid)[0]
        Z = np.vstack([(Xn[i][:, vc].toarray()[0] - mu[bat[i]][vc]) / sd[bat[i]][vc] for i in cp])
        err = float(np.abs(Z.mean(0) - Ef[p, vc]).max()); need(err < 1e-8, f'{dataset} {c}: self-test failed {err}')
        state[c] = dict(idx=idx, mu=mu, sd=sd, M=M, tgt=tgt, cls=cls, keys=keys, sel=sel, bs=bs, S=S, nPB=nPB, n=n, E=Ef)
        qc['conditions'][c] = dict(cells=int(len(idx)), reference_cells=int(len(ref)), reference_per_batch={str(k): int(v) for k, v in per_batch.items()},
                                   batches_pooled=bool(pooled), batches=sorted(set(bat)), median_total_reference=M, self_test_max_abs_difference=err)
        del Xn, Z
    mean_ref = ref_sum / ref_n; frac_ref = ref_det / ref_n
    in_repl = np.array([e in replogle for e in gene_ens])
    uni = mapped & ((mean_ref >= MIN_MEAN) | in_repl) & sd_ok
    qc['genes'] = dict(input=int(X.shape[1]), mapped=int(mapped.sum()), universe=int(uni.sum()), mean_ge_threshold=int((mapped & sd_ok & (mean_ref >= MIN_MEAN)).sum()),
                       replogle_listed=int(in_repl.sum()), replogle_in_universe=int((in_repl & uni).sum()), dropped_zero_sd=int((mapped & ~sd_ok & ((mean_ref >= MIN_MEAN) | in_repl)).sum()))
    need(uni.sum() >= 3000, f'{dataset}: gene universe too small ({int(uni.sum())})')
    ucol = np.where(uni)[0]; upos = {g: j for j, g in enumerate(ucol)}; id2col = {e: i for i, e in enumerate(gene_ens) if e}
    effects, rows = [], []
    for c in conds:
        s = state[c]; mu, sd, keys, tgt, cls, sel, bs, S, nPB, n = (s[k] for k in ['mu', 'sd', 'keys', 'tgt', 'cls', 'sel', 'bs', 'S', 'nPB', 'n'])
        E = s['E'][:, ucol]
        need(np.isfinite(E).all() and np.abs(E).max() < 6e4, f'{dataset} {c}: empty or non-finite effects')
        for i, t in enumerate(keys):
            m = sel & (tgt == t); cl = collections.Counter(cls[m]); need(len(cl) == 1, f'{dataset} {c} {t}: mixed control classes {cl}'); cclass = next(iter(cl))
            e = target_ens_of.get(t, '') if cclass in ('targeting', 'cutting_nonexpressed') else ''
            r = dict(perturbation_id=f'{dataset}|{c}|{t}', target_symbol=t, target_ensembl=e, modality=modality, cell_type=cell_type, condition=c, n_cells=int(n[i]),
                     on_target_effect=np.nan, on_target_z=np.nan, on_target_ctrl_mean_umi=np.nan, on_target_pert_mean_umi=np.nan, control_class=cclass, ge40_cells=bool(n[i] >= PAPER_MIN_CELLS),
                     reference_control=ref_class)
            g = id2col.get(e) if e else None
            if g is not None:
                pm = sum(S[b][i, g] for b in bs) / n[i]; cm = sum(nPB[i, k] * mu[b][g] for k, b in enumerate(bs)) / n[i]
                r['on_target_pert_mean_umi'], r['on_target_ctrl_mean_umi'] = float(pm), float(cm)
                if cm >= MIN_MEAN: r['on_target_effect'] = float(pm / cm)
                if all(sd[b][g] > 1e-12 for b in bs):
                    r['on_target_z'] = float(sum((S[b][i, g] - nPB[i, k] * mu[b][g]) / sd[b][g] for k, b in enumerate(bs)) / n[i])
                    if g in upos: need(abs(r['on_target_z'] - E[i, upos[g]]) < 1e-8, f'on-target z disagrees for {t}')
            rows.append(r)
        effects.append(E)
    rows = pd.DataFrame(rows); E = np.vstack(effects).astype(np.float16)
    genes = pd.DataFrame(dict(ensembl_gene=gene_ens[uni], symbol=gene_sym[uni], mean_umi_ctrl=mean_ref[uni], frac_ctrl_cells_detected=frac_ref[uni], in_replogle_k562=in_repl[uni]))
    np.save(outdir / 'effect_f16.npy', E); rows.to_csv(outdir / 'rows.tsv', sep='\t', index=False); genes.to_csv(outdir / 'genes.tsv', sep='\t', index=False)
    tg = rows[rows.control_class == 'targeting']
    qc['perturbations'] = dict(rows=int(len(rows)), targeting=int(len(tg)), targets=int(tg.target_symbol.nunique()), rows_by_class={str(k): int(v) for k, v in rows.control_class.value_counts().items()},
                               targeting_ge40=int(tg.ge40_cells.sum()), median_cells=float(tg.n_cells.median()), dropped_below_min_cells=dropped,
                               unmapped_targets=sorted(set(tg[tg.target_ensembl == ''].target_symbol)),
                               on_target_remaining_median=float(tg.on_target_effect.median()), on_target_remaining_quartiles=[float(x) for x in tg.on_target_effect.quantile([.25, .75])],
                               on_target_z_negative_share=float((tg.on_target_z.dropna() < 0).mean()))
    man = dict(job='sc_effects', dataset=dataset, finished=time.strftime('%F %T %Z'), qc=qc, shape=list(E.shape),
               params=dict(min_cells=MIN_CELLS, paper_min_cells=PAPER_MIN_CELLS, min_mean_ctrl_umi=MIN_MEAN, min_ref_cells_per_batch=MIN_REF_PER_BATCH, min_ref_cells=MIN_REF_TOTAL, ref_class=ref_class, ddof=1, clipping=None),
               outputs={f: dict(bytes=(outdir / f).stat().st_size, md5=digest(outdir / f)[0], sha256=digest(outdir / f)[1]) for f in ['effect_f16.npy', 'rows.tsv', 'genes.tsv']})
    log(dataset, 'shape', E.shape, json.dumps(qc['perturbations'])[:900]); log(dataset, 'genes', qc['genes'])
    return man
