"""Build target -> paralog observations from a pair of group-mean matrices (perturbed, control) on a log2 scale."""
import numpy as np, pandas as pd

def load_human_paralogs(raw):
    p = pd.read_csv(raw / 'hsapiens_paralogs_protein_coding.tsv.gz', sep='\t', header=None, names=['g', 'pg', 'id1', 'id2', 'type', 'lca']).dropna(subset=['pg'])
    p['pid_max'] = p[['id1', 'id2']].astype(float).max(axis=1)
    gc = pd.read_csv(raw / 'hsapiens_gene_coords.tsv', sep='\t', header=None, names=['ens', 'chr', 'start', 'name', 'biotype'])
    chrom = dict(zip(gc.ens, gc.chr.astype(str)))
    p = p[[(a in chrom) and (b in chrom) and chrom[a] != chrom[b] for a, b in zip(p.g, p.pg)]]   # both located, other chromosome only
    sym2ens = gc.dropna(subset=['name']).drop_duplicates('name').set_index('name').ens.to_dict()
    return p[['g', 'pg', 'pid_max']], sym2ens, chrom

def matched_rank(lfc, level, expr, n_bins=20):
    """percentile of the log2 change among expressed genes of similar average level (n_bins quantile bins of the level);
    raw log ratios from two replicates put low-expressed genes in both tails, so the unstratified rank is not calibrated"""
    pct = np.full(lfc.shape, np.nan, dtype=np.float32)
    idx = np.where(expr)[0]
    order = idx[np.argsort(level[idx], kind='stable')]
    for chunk in np.array_split(order, n_bins):
        v = lfc[chunk]; srt = np.sort(v)
        pct[chunk] = (np.searchsorted(srt, v, side='left') + np.searchsorted(srt, v, side='right')) / 2 / len(v)
    return pct

def observations(KO, CT, genes, rows, target_ens, par, min_level=1.0, extra=()):
    """KO, CT: units x genes (log2 of level+1); genes: Ensembl ids; rows: DataFrame aligned with matrix rows;
    target_ens: Ensembl id of the target per row (None to skip). pct = expression-matched percentile of (KO-CT) among genes
    with level >= min_level in either group; pct_raw = unstratified percentile (the rule first written, kept for the record)."""
    gi = {g: i for i, g in enumerate(genes)}
    grp = {k: v for k, v in par[par.pg.isin(gi)].groupby('g')}
    out = []; meta = []
    thr = np.log2(min_level + 1.0)
    for r, (idx, row) in enumerate(rows.iterrows()):
        te = target_ens[r]
        k = KO[r].astype(np.float32); c = CT[r].astype(np.float32)
        expr = (k >= thr) | (c >= thr)
        t_ctrl = float(c[gi[te]]) if te in gi else np.nan; t_lfc = float(k[gi[te]] - c[gi[te]]) if te in gi else np.nan
        meta.append((t_ctrl, t_lfc, int(expr.sum())))
        if te is None or te not in grp or te not in gi or t_ctrl < thr: continue
        lfc = k - c; pm = matched_rank(lfc, (k + c) / 2, expr); order = np.sort(lfc[expr]); n = len(order)
        for pg, pid in zip(grp[te].pg, grp[te].pid_max):
            j = gi[pg]
            if not expr[j]: continue
            raw = (np.searchsorted(order, lfc[j], side='left') + np.searchsorted(order, lfc[j], side='right')) / 2 / n
            out.append((r, te, pg, pid, float(lfc[j]), float(pm[j]), float(raw), t_lfc))
    o = pd.DataFrame(out, columns=['row', 'target_ens', 'pg', 'pid_max', 'lfc', 'pct', 'pct_raw', 'target_lfc'])
    m = pd.DataFrame(meta, columns=['target_ctrl_level', 'target_lfc', 'n_expressed'])
    return o, m

def null_top5(KO, CT, genes, rows_mask, pgs, min_level=1.0, exclude_rows=None):
    """share of (experiment, gene) pairs in the top 5% (expression-matched rank) for the given genes across the given rows"""
    gi = {g: i for i, g in enumerate(genes)}; thr = np.log2(min_level + 1.0); cols = [gi[g] for g in pgs if g in gi]
    hit = 0; tot = 0; hit_raw = 0
    for r in np.where(rows_mask)[0]:
        k = KO[r].astype(np.float32); c = CT[r].astype(np.float32); expr = (k >= thr) | (c >= thr); lfc = k - c
        pm = matched_rank(lfc, (k + c) / 2, expr); cut = np.quantile(lfc[expr], 0.95)
        e = expr[cols]; hit += int((pm[cols][e] > 0.95).sum()); hit_raw += int((lfc[cols][e] > cut).sum()); tot += int(e.sum())
    return hit / max(tot, 1), hit_raw / max(tot, 1), tot
