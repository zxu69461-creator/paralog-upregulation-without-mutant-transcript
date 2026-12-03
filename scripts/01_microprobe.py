"""Micro-probe (2026-11-30): do paralogs of a knocked-out gene rise, and does the rise depend on sequence identity
and on whether a mutant transcript exists?

Knockout arm : flankko confirmation set (public mouse knockout-versus-control bulk RNA-seq series, ARCHS4 counts,
               one contrast per series, limma statistics) -> rank of each paralog's t statistic within its experiment.
Knockdown arm: genome-wide CRISPRi Perturb-seq in primary human CD4 T cells (foundations.cd4t_perturb_*), which lowers
               transcription and leaves no mutant transcript -> rank of each paralog's z score within its contrast.
Paralogs on the same chromosome as the target are excluded (flanking donor-strain DNA, tandem duplicates, cis effects).
"""
import sys
import duckdb, numpy as np, pandas as pd
from rdata.proj import Project

P = Project(__file__)
RAW = P.root / 'raw' / 'ensembl_paralogs_jun2026'
FK = 'data/knockout_compendium'
FD = 'data/foundations'
BINS = [0, 30, 50, 70, 101]; LAB = ['<30', '30-50', '50-70', '>=70']


def load_par(sp):
    # merged per-chromosome BioMart exports (each checked for the completion stamp before merging; fetch.sh)
    p = pd.read_csv(RAW / f'{sp}_paralogs_protein_coding.tsv.gz', sep='\t', header=None,
                    names=['g', 'pg', 'id1', 'id2', 'type', 'lca']).dropna(subset=['pg'])
    p['pid_max'] = p[['id1', 'id2']].astype(float).max(axis=1)
    return p[['g', 'pg', 'pid_max', 'lca']]


def summ(d, arm):
    out = []
    for b, x in d.groupby('bin', observed=True):
        out.append(dict(arm=arm, identity_bin=b, n_pairs_obs=len(x), n_targets=x.sym.nunique(),
                        mean_rank=x.pct.mean(), se_rank=x.pct.std() / np.sqrt(len(x)),
                        share_top5=(x.pct > 0.95).mean(), share_bottom5=(x.pct < 0.05).mean()))
    return pd.DataFrame(out)


with P.run(__file__, params={'identity': 'max of the two reciprocal % identities (Ensembl Compara, archive Jun 2026)',
                             'exclusion': 'paralogs on the target chromosome', 'rank': 'percent rank within experiment',
                             'knockdown_filter': 'on-target effect significant and negative'}) as run:
    run.input('flankko_conf_de', path=f'{FK}/parquet/de_genes_conf.parquet')
    run.input('flankko_db', path=f'{FK}/flankko.duckdb')
    run.input('zhu2026_cd4t_z', path=f'{FD}/arrays/cd4t_perturb_zscore_f16.npy')
    run.input('ensembl_paralogs_mouse', path=str(RAW / 'mmusculus_paralogs_protein_coding.tsv.gz'), url='https://www.ensembl.org/biomart/martservice')
    run.input('ensembl_gene_coords_human', path=str(RAW / 'hsapiens_gene_coords.tsv'), url='https://www.ensembl.org/biomart/martservice')
    run.input('ensembl_paralogs_human', path=str(RAW / 'hsapiens_paralogs_protein_coding.tsv.gz'), url='https://www.ensembl.org/biomart/martservice')

    # ---- knockout arm (mouse)
    con = duckdb.connect(); con.execute('set threads=8'); con.execute(f"attach '{FK}/flankko.duckdb' as fk (read_only)")
    mp = load_par('mmusculus'); con.register('mp', mp)
    con.execute("""create table tg as select f.gse, f.targets sym, f.loss, f.allele_class, f.target_logfc, f.n_ko, f.n_ctrl,
          a.ensembl_gene ens, a.chr tchr from fk.flank_matched_conf f join fk.a4_genes a on a.mgi_symbol=f.targets
          where f.status='measured' and f.target_expressed""")
    con.execute(f"""create table de as select gse, a4_gene_index gi, logfc, t, fdr,
          percent_rank() over (partition by gse order by t) pct
          from '{FK}/parquet/de_genes_conf.parquet' where gse in (select gse from tg)""")
    m = con.execute("""select tg.gse, tg.sym, tg.loss, tg.allele_class, tg.target_logfc, tg.n_ko, tg.n_ctrl, p.pg,
          a.mgi_symbol psym, p.pid_max, p.lca, (a.chr=tg.tchr) same_chr, d.logfc, d.t, d.fdr, d.pct
          from tg join mp p on p.g=tg.ens join fk.a4_genes a on a.ensembl_gene=p.pg
          join de d on d.gse=tg.gse and d.gi=a.a4_gene_index""").df()
    run.table('probe_ko_pairs', m, note='mouse knockout series x paralog of the target: limma logFC, FDR and within-series rank of t (all chromosomes; same_chr flag)')
    mm = m[~m.same_chr].copy(); mm['bin'] = pd.cut(mm.pid_max, BINS, labels=LAB, right=False)
    # null: the same paralog genes in knockouts of unrelated targets
    con.register('hp_', mm[mm.pid_max >= 50][['pg']].drop_duplicates())
    nul = con.execute("""select i.pg, avg(d.pct) null_rank, avg((d.pct>0.95)::int) null_top5, count(*) n_series
          from (select h.pg, a.a4_gene_index gi from hp_ h join fk.a4_genes a on a.ensembl_gene=h.pg) i
          join de d on d.gi=i.gi join tg on tg.gse=d.gse
          where tg.ens<>i.pg and not exists (select 1 from mp where mp.g=tg.ens and mp.pg=i.pg) group by 1""").df()
    run.table('probe_ko_null', nul, note='for each paralog gene with identity >= 50%: mean rank and top-5% share in knockouts of unrelated targets')

    # ---- knockdown arm (human CRISPRi)
    c2 = duckdb.connect(); c2.execute(f"attach '{FD}/foundations.duckdb' as fd (read_only)")
    genes = c2.execute('select gene_idx, gene_id from fd.cd4t_perturb_genes order by gene_idx').df()
    gidx = dict(zip(genes.gene_id, genes.gene_idx))
    ct = c2.execute("""select contrast_idx, target_contrast ens, target_contrast_gene_name::varchar sym, culture_condition cond,
          ontarget_effect_size oes, ontarget_significant sig from fd.cd4t_perturb_contrasts""").df()
    ct = ct[ct.sig & (ct.oes < 0)]
    Z = np.load(f'{FD}/arrays/cd4t_perturb_zscore_f16.npy', mmap_mode='r')
    hp = load_par('hsapiens')
    gc = pd.read_csv(RAW / 'hsapiens_gene_coords.tsv', sep='\t', header=None, names=['ens', 'chr', 'start', 'name', 'biotype'])
    chrom = dict(zip(gc.ens, gc.chr.astype(str)))
    hp = hp[hp.pg.isin(gidx)]
    hp = hp[[(a in chrom) and (b in chrom) and chrom[a] != chrom[b] for a, b in zip(hp.g, hp.pg)]]   # both located, different chromosomes
    grp = {k: v for k, v in hp.groupby('g')}
    rows = []
    for r in ct.itertuples():
        p = grp.get(r.ens)
        if p is None: continue
        z = np.asarray(Z[r.contrast_idx], dtype=np.float32); rk = z.argsort().argsort() / (len(z) - 1)
        for pg, pid in zip(p.pg, p.pid_max):
            j = gidx[pg]; rows.append((r.contrast_idx, r.sym, r.cond, r.oes, pg, pid, float(z[j]), float(rk[j])))
    o = pd.DataFrame(rows, columns=['contrast_idx', 'sym', 'cond', 'ontarget_z', 'pg', 'pid_max', 'z', 'pct'])
    run.table('probe_kd_pairs', o, note='CRISPRi knockdown contrast x paralog of the target (other chromosomes): z and within-contrast rank')
    o['bin'] = pd.cut(o.pid_max, BINS, labels=LAB, right=False)

    s = pd.concat([summ(mm, 'knockout_mouse_bulk'), summ(o, 'crispri_human_cd4t')])
    run.table('probe_summary', s, note='micro-probe 2026-11-30: paralog rank shift by sequence identity, knockout versus CRISPRi knockdown')
    hi = mm[mm.pid_max >= 70].merge(nul, on='pg')
    extra = pd.DataFrame([dict(metric='ko_series', value=mm.gse.nunique()), dict(metric='ko_targets', value=mm.sym.nunique()),
                          dict(metric='kd_contrasts', value=o.contrast_idx.nunique()), dict(metric='kd_targets', value=o.sym.nunique()),
                          dict(metric='ko_ge70_share_top5', value=(hi.pct > 0.95).mean()), dict(metric='ko_ge70_null_share_top5', value=hi.null_top5.mean()),
                          dict(metric='ko_ge70_strong_up', value=((hi.fdr < 0.05) & (hi.logfc > 0.585)).mean()),
                          dict(metric='ko_ge70_strong_down', value=((hi.fdr < 0.05) & (hi.logfc < -0.585)).mean())])
    run.table('probe_numbers', extra, note='micro-probe headline numbers')
    print(s.round(3).to_string(index=False)); print(extra.round(3).to_string(index=False))
P.manifest()
