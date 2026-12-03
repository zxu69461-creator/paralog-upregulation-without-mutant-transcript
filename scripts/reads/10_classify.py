"""Mac: collect the VM outputs, normalise, and classify every series x target from the target gene's coverage.
Rules: notes/reads.md section "Classification rules" (RULES below mirrors it; change both together, never after looking at paralogues).
Usage: 10_classify.py --in DIR [DIR...] --tag NAME [--null] [--thin FRACTION --seed N]
  --null   calibration: for every series with >= 4 usable controls, split the controls at random into a pseudo-knockout half and a
           pseudo-control half and classify (any "no_transcript"/"exon_loss" is a false call)
Outputs (work/reads/): <tag>_series_transcript_status.tsv, <tag>_exon_coverage.parquet, <tag>_segment_coverage.parquet, <tag>_sample_qc.tsv
No paralogue expression is read anywhere (normalisers are genes without paralogues; only the target's exons are examined)."""
import argparse, glob, json
from pathlib import Path
import numpy as np, pandas as pd, duckdb
ROOT = Path(__file__).resolve().parents[2]; W = ROOT / 'work' / 'reads'
RULES = dict(
    # normalisation and sample quality
    min_samples=2, min_norm_genes=300, min_norm_reads=1e5, min_chrom_ratio=0.5,
    # thresholds on the knockout/control ratio
    lost=0.15, kept=0.30,
    # exon level
    min_ctrl_exon_reads=20, min_ctrl_exon_mean=3.0, min_expected_ko_reads=10, min_expected_ko_reads_loss=20,
    # segment level (exons cut into pieces of <= seg_len bp); amounts are aligned bases (100 bases = about one read)
    seg_len=150, min_ctrl_seg_bases=1500, min_expected_ko_bases=1000, max_multi_fraction=0.5,
    notx_min_assessable_fraction=0.25, block_min_bp=60, block_min_expected=2000, notx_kept_max=0.10, retained_min=0.10, tolerated_lost=0.05, intact_kept_min=0.80,
    exon_notx_lost_fraction=0.80,
    # an exon or segment is assessable only when the controls agree: every control within [median x min, median x max] of the control median
    min_ctrl_consistency=0.20, max_ctrl_consistency=5.0,
    # exon-skipping junctions
    skip_min_reads=8, skip_min_psi=0.20, skip_max_ctrl_psi=0.05,
)


def load(dirs):
    recs, norm, cov = [], {}, {}
    for d in dirs:
        out = Path(d) / 'out' if (Path(d) / 'out').is_dir() else Path(d)
        for f in sorted(glob.glob(str(out / 'res' / '*.json'))):
            r = json.load(open(f)); g = r['gsm']
            recs.append(r); norm[g] = np.load(out / 'norm' / f'{g}.npy')
            z = np.load(out / 'cov' / f'{g}.npz'); cov[g] = (z['unique'].astype(np.int64), z['multi'].astype(np.int64))
    assert recs, 'no sample results found'
    seen = {}
    for r in recs: seen[r['gsm']] = r          # a GSM processed twice (retry on another machine): keep the last
    return list(seen.values()), norm, cov


def size_factors(M):
    """DESeq median-of-ratios on normaliser genes with >= 10 reads in at least 80% of the samples of the series."""
    use = (M >= 10).mean(axis=0) >= 0.8
    if use.sum() == 0: return np.full(M.shape[0], np.nan), 0
    lg = np.log(M[:, use].astype(float) + 0.5); gm = lg.mean(axis=0)
    return np.exp(np.median(lg - gm, axis=1)), int(use.sum())


class Target:
    """Static description of one target gene: exons in genomic order, segments, overlaps with other genes."""
    def __init__(self, x, others):
        x = x.sort_values('start').reset_index(drop=True); self.x = x
        self.off = np.concatenate([[0], np.cumsum((x.end - x.start + 1).to_numpy())])
        oth = others[(others.chr == x.chr.iloc[0]) & (others.gene != x.gene.iloc[0]) & (others.end >= x.start.min()) & (others.start <= x.end.max())]
        os_, oe = oth.start.to_numpy(), oth.end.to_numpy()
        seg = []
        for k, e in enumerate(x.itertuples()):
            L = e.end - e.start + 1; n = int(np.ceil(L / RULES['seg_len'])); cuts = np.linspace(0, L, n + 1).round().astype(int)
            for j in range(n):
                s, t = e.start + cuts[j], e.start + cuts[j + 1] - 1
                seg.append(dict(exon_i=k, exon=e.exon, rank=e.rank, seg=j + 1, start=int(s), end=int(t), a=int(self.off[k] + cuts[j]), b=int(self.off[k] + cuts[j + 1]),
                                overlaps_other_gene=bool(((os_ <= t) & (oe >= s)).any())))
        self.seg = pd.DataFrame(seg)
        self.exon_overlap = [bool(((os_ <= e.end) & (oe >= e.start)).any()) for e in x.itertuples()]
        order = x.sort_values('rank'); self.minus = bool(x.strand.iloc[0] == -1)


def skip_psi(T, juncs_by_sample, idx, weight):
    """Exon-skipping evidence from spliced reads: for every pair of canonical exons that are not neighbours, skipping reads S and the two
    inclusion junctions around the skipped block; psi = S / (S + mean of the inclusion junctions). Returns {(a, b): (S, psi)} pooled over idx."""
    ex = [(int(s), int(e)) for s, e in zip(T.x.start, T.x.end)]
    donors = {e: k for k, (_, e) in enumerate(ex)}; accept = {s: k for k, (s, _) in enumerate(ex)}
    def snap(pos, table):
        for d in range(0, 4):
            for q in (pos - d, pos + d):
                if q in table: return table[q]
        return None
    pooled = {}
    for i in idx:
        for _, s, e, n in juncs_by_sample[i]:
            a, b = snap(s - 1, donors), snap(e + 1, accept)
            if a is None or b is None or b <= a: continue
            pooled[(a, b)] = pooled.get((a, b), 0.0) + n / weight[i]
    out = {}
    for (a, b), S in pooled.items():
        if b - a < 2: continue
        inc = (pooled.get((a, a + 1), 0.0) + pooled.get((b - 1, b), 0.0)) / 2
        out[(a, b)] = (S, S / (S + inc))
    return out, pooled


def classify(T, ko, ct, C, N_ex, base_u, base_m, sf_rel, recs):
    """ko, ct: sample indices. C: raw exon counts (samples x exons); N_ex: normalised exon counts; base_u/base_m: raw per-base depth
    (samples x bp); sf_rel: size factor relative to the series median sample."""
    x = T.x; E_rows = []
    enough = len(ko) >= RULES['min_samples'] and len(ct) >= RULES['min_samples']
    for j, e in enumerate(x.itertuples()):
        c_pool = int(C[ct, j].sum()) if ct else 0; k_pool = int(C[ko, j].sum()) if ko else 0
        cm = float(N_ex[ct, j].mean()) if ct else np.nan; km = float(N_ex[ko, j].mean()) if ko else np.nan
        expected = cm * float(sf_rel[ko].sum()) if ko and ct else 0.0
        ass = (not T.exon_overlap[j]) and enough and c_pool >= RULES['min_ctrl_exon_reads'] and cm >= RULES['min_ctrl_exon_mean'] and expected >= RULES['min_expected_ko_reads']
        sep = bool(ko and ct and N_ex[ko, j].max() < N_ex[ct, j].min())          # every knockout sample below every control sample
        cons = bool(ct and N_ex[ct, j].min() >= RULES['min_ctrl_consistency'] * np.median(N_ex[ct, j]) and N_ex[ct, j].max() <= RULES['max_ctrl_consistency'] * np.median(N_ex[ct, j]))
        ass = ass and cons
        E_rows.append(dict(separated=sep, controls_consistent=cons, exon=e.exon, rank=e.rank, chr=e.chr, start=e.start, end=e.end, length=e.end - e.start + 1, overlaps_other_gene=T.exon_overlap[j], assessable=bool(ass),
                           ko_mean=km, ctrl_mean=cm, ratio=km / cm if cm and cm > 0 else np.nan, ko_reads=k_pool, ctrl_reads=c_pool, expected_ko_reads=expected,
                           ko_multi=int(sum(recs[i]['exon_multi'].get(e.exon, 0) for i in ko)), ctrl_multi=int(sum(recs[i]['exon_multi'].get(e.exon, 0) for i in ct)), n_ko=len(ko), n_ctrl=len(ct)))
    E = pd.DataFrame(E_rows)
    # ---- segment level
    cum_u = np.concatenate([np.zeros((base_u.shape[0], 1), np.int64), np.cumsum(base_u, axis=1)], axis=1)
    cum_m = np.concatenate([np.zeros((base_m.shape[0], 1), np.int64), np.cumsum(base_m, axis=1)], axis=1)
    S = T.seg.copy(); U = (cum_u[:, S.b.to_numpy()] - cum_u[:, S.a.to_numpy()]).astype(float); Mu = (cum_m[:, S.b.to_numpy()] - cum_m[:, S.a.to_numpy()]).astype(float)
    NU = U / sf_rel[:, None]
    S['ctrl_bases'] = U[ct].sum(0) if ct else 0.0; S['ko_bases'] = U[ko].sum(0) if ko else 0.0
    S['ctrl_mean'] = NU[ct].mean(0) / (S.b - S.a).to_numpy() if ct else np.nan; S['ko_mean'] = NU[ko].mean(0) / (S.b - S.a).to_numpy() if ko else np.nan
    S['expected_ko_bases'] = S.ctrl_mean * (S.b - S.a) * float(sf_rel[ko].sum()) if ko and ct else 0.0
    cm_multi = Mu[ct].sum(0) if ct else np.zeros(len(S))
    S['multi_fraction'] = cm_multi / np.maximum(cm_multi + S.ctrl_bases.to_numpy(), 1)
    S['separated'] = (NU[ko].max(0) < NU[ct].min(0)) if ko and ct else False
    S['controls_consistent'] = ((NU[ct].min(0) >= RULES['min_ctrl_consistency'] * np.median(NU[ct], axis=0)) & (NU[ct].max(0) <= RULES['max_ctrl_consistency'] * np.median(NU[ct], axis=0))) if ct else False
    S['assessable'] = enough & S.controls_consistent & (~S.overlaps_other_gene) & (S.ctrl_bases >= RULES['min_ctrl_seg_bases']) & (S.expected_ko_bases >= RULES['min_expected_ko_bases']) & (S.multi_fraction <= RULES['max_multi_fraction'])
    S['ratio'] = S.ko_mean / S.ctrl_mean.where(S.ctrl_mean > 0)
    # ---- exon-level rule (reads per exon; "lost" needs the ratio and complete separation of the two groups)
    A = E[E.assessable]; n_ass = len(A); need = 1 if len(E) == 1 else 2
    lost = A[(A.ratio < RULES['lost']) & A.separated]; kept = A[A.ratio > RULES['kept']]
    if not enough or n_ass < need: exon_cls = 'not_assessable'
    elif len(lost) / n_ass >= RULES['exon_notx_lost_fraction'] and len(kept) == 0: exon_cls = 'no_transcript'
    elif len(lost) >= 1 and len(kept) >= 1: exon_cls = 'exon_loss'
    elif (A.ratio < RULES['lost']).sum() == 0 and len(kept) / n_ass >= RULES['intact_kept_min']: exon_cls = 'intact'
    elif (A.ratio < RULES['lost']).sum() == 0: exon_cls = 'reduced'
    else: exon_cls = 'not_assessable'
    strong_exons = lost[lost.expected_ko_reads >= RULES['min_expected_ko_reads_loss']]
    # ---- segment-level quantities
    Q = S[S.assessable].reset_index(drop=True); L = (Q.b - Q.a).to_numpy(float); tot = L.sum(); total_bp = float((S.b - S.a).sum())
    blocks = []; seg_ok = enough and len(Q) > 0 and (tot >= 150 or tot >= 0.9 * total_bp)
    f_lost = f_kept = med = gene_ratio = np.nan; gene_sep = gene_consistent = False
    if seg_ok:
        isl = ((Q.ratio < RULES['lost']) & Q.separated).to_numpy(); isk = (Q.ratio > RULES['kept']).to_numpy()
        f_lost = float(L[isl].sum() / tot); f_kept = float(L[isk].sum() / tot)
        order = np.argsort(Q.ratio.to_numpy()); cw = np.cumsum(L[order]); med = float(Q.ratio.to_numpy()[order][np.searchsorted(cw, tot / 2)])
        w_ = (Q.b - Q.a).to_numpy(float)
        g_ko = (NU[np.ix_(ko, np.flatnonzero(S.assessable.to_numpy()))]).sum(1) if ko else np.array([]); g_ct = (NU[np.ix_(ct, np.flatnonzero(S.assessable.to_numpy()))]).sum(1)
        gene_ratio = float(g_ko.mean() / g_ct.mean()) if g_ct.mean() > 0 else np.nan; gene_sep = bool(g_ko.max() < g_ct.min())
        w_all = np.flatnonzero((~S.overlaps_other_gene).to_numpy()); a_ct = NU[np.ix_(ct, w_all)].sum(1)          # whole transcript, no assessability filter
        gene_consistent = bool(a_ct.min() >= RULES['min_ctrl_consistency'] * np.median(a_ct) and a_ct.max() <= RULES['max_ctrl_consistency'] * np.median(a_ct) and tot >= RULES['notx_min_assessable_fraction'] * total_bp)
        i = 0
        while i < len(Q):          # runs of consecutive assessable segments that are all lost
            if isl[i]:
                j = i
                while j + 1 < len(Q) and isl[j + 1]: j += 1
                bp = float(L[i:j + 1].sum()); exp_ = float(Q.expected_ko_bases.iloc[i:j + 1].sum())
                if bp >= RULES['block_min_bp'] and exp_ >= RULES['block_min_expected']: blocks.append((i, j, bp, exp_))
                i = j + 1
            else: i += 1
    # ---- junction evidence
    juncs = [r['junctions'] for r in recs]
    ko_skip, _ = skip_psi(T, juncs, ko, sf_rel); ct_skip, _ = skip_psi(T, juncs, ct, sf_rel)
    hits = []
    for key, (Sk, psi) in ko_skip.items():
        ctrl_psi = ct_skip.get(key, (0.0, 0.0))[1]
        raw = Sk * float(np.mean(sf_rel[ko])) if ko else 0.0
        if raw >= RULES['skip_min_reads'] and psi >= RULES['skip_min_psi'] and ctrl_psi <= RULES['skip_max_ctrl_psi']:
            ranks = [int(T.x['rank'].iloc[k]) for k in range(key[0] + 1, key[1])]
            hits.append((min(ranks), max(ranks), round(Sk, 1), round(psi, 2), round(ctrl_psi, 2)))
    hits.sort(key=lambda z: -z[2])
    # ---- segment-level class, then the final call
    if not seg_ok: seg_cls = 'not_assessable'
    elif gene_ratio < RULES['lost'] and f_kept <= RULES['notx_kept_max'] and gene_sep and gene_consistent: seg_cls = 'no_transcript'
    elif blocks and f_kept >= RULES['retained_min']: seg_cls = 'exon_loss'
    elif f_lost <= RULES['tolerated_lost'] and f_kept >= RULES['intact_kept_min']: seg_cls = 'intact'
    elif f_lost == 0: seg_cls = 'reduced'
    else: seg_cls = 'not_assessable'
    sources = []
    if blocks: sources.append('coverage_block')
    if len(strong_exons): sources.append('lost_exon')
    if hits: sources.append('junction')
    retained = (seg_ok and f_kept >= RULES['retained_min']) or len(kept) >= 1
    if not enough: final = 'not_assessable'
    elif seg_cls == 'no_transcript': final = 'no_transcript'; sources = ['coverage']
    elif sources and retained: final = 'exon_loss'
    elif seg_cls in ('intact', 'reduced'): final = seg_cls; sources = ['coverage']
    elif not seg_ok and exon_cls in ('intact', 'reduced'): final = exon_cls; sources = ['coverage']
    else: final = 'not_assessable'
    evidence = '+'.join(sources) if sources else 'none'
    lost_txt = ';'.join(f'exon{Q["rank"].iloc[i]}.{Q.seg.iloc[i]}-exon{Q["rank"].iloc[j]}.{Q.seg.iloc[j]}({int(bp)}bp)' for i, j, bp, _ in blocks[:6])
    summary = dict(read_class=final, evidence=evidence, segment_class=seg_cls, exon_class=exon_cls, n_exons=len(E), n_assessable_exons=n_ass, lowest_exon_ratio=float(A.ratio.min()) if n_ass else np.nan,
                   median_exon_ratio=float(A.ratio.median()) if n_ass else np.nan, lost_exons=','.join(map(str, sorted(lost['rank']))), n_segments=len(S), n_assessable_segments=len(Q), assessable_bp=int(tot), total_bp=int(total_bp),
                   lost_bp_fraction=f_lost, kept_bp_fraction=f_kept, median_segment_ratio=med, gene_ratio=gene_ratio, controls_consistent_gene=gene_consistent, lost_blocks=lost_txt,
                   skip_junctions=';'.join(f'ex{a_}-{b_}:ko={s_},psi={p_},ctrl_psi={c_}' for a_, b_, s_, p_, c_ in hits[:4]),
                   ctrl_reads_assessable=int(A.ctrl_reads.sum()), ko_reads_assessable=int(A.ko_reads.sum()), ctrl_median_exon_mean=float(A.ctrl_mean.median()) if n_ass else np.nan, n_ko=len(ko), n_ctrl=len(ct))
    return summary, E, S.drop(columns=['a', 'b', 'exon_i'])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='dirs', nargs='+', required=True); ap.add_argument('--tag', required=True); ap.add_argument('--null', action='store_true')
    ap.add_argument('--thin-cap', type=float, default=0.0, help='depth sensitivity: binomial thinning of every sample down to this many spots (exon counts, per-base depth and normaliser counts)'); ap.add_argument('--seed', type=int, default=1)
    a = ap.parse_args()
    recs_all, norm, cov = load(a.dirs); rng = np.random.default_rng(a.seed)
    ex = pd.read_csv(W / 'ref' / 'exons_ref.tsv', sep='\t', dtype={'chr': str})
    genes = pd.read_csv(W / 'ref' / 'genes.tsv', sep='\t', dtype={'chr': str}); ng = genes[genes.set == 'N'].sort_values('idx')
    allx = pd.read_csv(W / 'ref' / 'biomart' / 'exons_canonical.tsv.gz', sep='\t', dtype={'chromosome_name': str}).rename(columns={'ensembl_gene_id': 'gene', 'exon_chrom_start': 'start', 'exon_chrom_end': 'end', 'chromosome_name': 'chr'})
    todo = pd.read_csv(W / 'series_todo.tsv', sep='\t'); smp = pd.read_csv(W / 'samples.tsv', sep='\t')
    chroms = ng.chr.to_numpy(); autos = [str(k) for k in range(1, 20)]
    TX = {}; by = {}
    for r in recs_all: by.setdefault(r['gse'], []).append(r)
    series_rows, exon_rows, seg_rows, qc_rows = [], [], [], []
    for gse, rr in sorted(by.items()):
        t = todo[todo.gse == gse].iloc[0]; want = smp[smp.gse == gse]; rr = sorted(rr, key=lambda r: r['gsm'])
        tidx = rr[0]['tidx']
        if tidx not in TX: TX[tidx] = Target(ex[(ex.set == 'T') & (ex.idx == tidx)], allx)
        T = TX[tidx]
        M = np.vstack([norm[r['gsm']] for r in rr]).astype(np.int64)
        base_u = np.vstack([cov[r['gsm']][0] for r in rr]); base_m = np.vstack([cov[r['gsm']][1] for r in rr])
        C = np.array([[r['exon_unique'].get(e, 0) for e in T.x.exon] for r in rr], dtype=np.int64)
        if a.thin_cap:          # per-sample fraction; per-base thinning is approximate (a read covers neighbouring bases together)
            fr = np.array([min(1.0, a.thin_cap / sum(q['take'] for q in r['runs'])) for r in rr])
            M = rng.binomial(M, fr[:, None]); C = rng.binomial(C, fr[:, None]); base_u = rng.binomial(base_u, fr[:, None]); base_m = rng.binomial(base_m, fr[:, None])
        sf, ngenes = size_factors(M)
        share = np.array([[M[i][chroms == c].sum() for c in autos] for i in range(len(rr))], float); share /= share.sum(axis=1, keepdims=True).clip(1)
        med = np.median(share, axis=0); chrom_min = np.nanmin(share / np.where(med > 0, med, np.nan), axis=1)
        good = []
        for i, r in enumerate(rr):
            flag = []
            if chrom_min[i] < RULES['min_chrom_ratio']: flag.append('chrom_skew')
            if M[i].sum() < RULES['min_norm_reads']: flag.append('few_norm_reads')
            if not np.isfinite(sf[i]) or ngenes < RULES['min_norm_genes']: flag.append('no_size_factor')
            if not flag: good.append(i)
            capped = any(q['capped'] for q in r['runs'])
            qc_rows.append(dict(gse=gse, gsm=r['gsm'], group=r['group'], reads=r['reads'], bases=r['bases'], norm_reads=int(M[i].sum()), target_hits=r['target_hits'], gene_unique_reads=r['gene_unique_reads'], size_factor=sf[i], norm_genes=ngenes,
                                chrom_min_ratio=round(float(chrom_min[i]), 3), capped=capped, src='|'.join(sorted({q['src'] for q in r['runs']})), seconds=r['sec']['total'], qc_flag='|'.join(flag + r['flags'])))
        sfm = np.median(sf[good]) if good else np.nan; rel = sf / sfm
        N_ex = C / rel[:, None]
        ko = [i for i in good if rr[i]['group'] == 'knockout']; ct = [i for i in good if rr[i]['group'] == 'control']
        if a.null:
            if len(ct) < 4: continue
            perm = rng.permutation(ct); ko, ct = list(perm[:len(perm) // 2]), list(perm[len(perm) // 2:])
        summ, E, S = classify(T, ko, ct, C, N_ex, base_u, base_m, rel, rr)
        flags = []
        if t.loss == 'conditional': flags.append('conditional')
        if len(good) < len(rr): flags.append(f'samples_failed_qc_{len(rr) - len(good)}')
        if len(rr) < len(want): flags.append(f'samples_missing_{len(want) - len(rr)}')
        if any(any(q['capped'] for q in r['runs']) for r in rr): flags.append('subsampled')
        if any(T.exon_overlap): flags.append(f'exons_overlap_other_gene_{sum(T.exon_overlap)}')
        if len(ko) < RULES['min_samples'] or len(ct) < RULES['min_samples']: flags.append('too_few_samples')
        if ngenes < RULES['min_norm_genes']: flags.append('few_normaliser_genes')
        if summ['read_class'] == 'not_assessable' and not np.isfinite(summ['lost_bp_fraction']): flags.append('low_coverage')
        series_rows.append(dict(gse=gse, sym=t.sym, ensembl_gene=t.ensembl_gene, loss=t.loss, tissue=t.tissue, series_class=t.series_class, **summ, reads_used=int(sum(rr[i]['reads'] for i in good)), norm_genes=ngenes, flags='|'.join(flags)))
        E.insert(0, 'sym', t.sym); E.insert(0, 'gse', gse); exon_rows.append(E)
        S.insert(0, 'sym', t.sym); S.insert(0, 'gse', gse); seg_rows.append(S)
    if a.tag == 'final':          # every series of the input table gets a row, also those without any processed sample
        have = {r['gse'] for r in series_rows}
        for t in todo[~todo.gse.isin(have)].itertuples():
            series_rows.append(dict(gse=t.gse, sym=t.sym, ensembl_gene=t.ensembl_gene, loss=t.loss, tissue=t.tissue, series_class=t.series_class, read_class='not_assessable', evidence='none', reads_used=0, flags='no_samples_processed'))
    out = pd.DataFrame(series_rows).sort_values(['gse', 'sym']).reset_index(drop=True); E = pd.concat(exon_rows, ignore_index=True); G = pd.concat(seg_rows, ignore_index=True); Q = pd.DataFrame(qc_rows)
    pre = '' if a.tag == 'final' else f'{a.tag}_'          # the deliverables carry no prefix
    out.to_csv(W / f'{pre}series_transcript_status.tsv', sep='\t', index=False); Q.to_csv(W / f'{pre}sample_qc.tsv', sep='\t', index=False)
    duckdb.sql(f"copy (select * from E order by gse, rank) to '{W / (pre + 'exon_coverage.parquet')}' (format parquet, compression zstd)")
    duckdb.sql(f"copy (select * from G order by gse, start) to '{W / (pre + 'segment_coverage.parquet')}' (format parquet, compression zstd)")
    print('series', len(out), 'samples', len(Q), 'samples failing QC', int((Q.qc_flag.str.contains('chrom_skew|few_norm|no_size')).sum()))
    print(out.read_class.value_counts().to_string())
    if not a.null: print(pd.crosstab(out.series_class, out.read_class).to_string())


if __name__ == '__main__': main()
