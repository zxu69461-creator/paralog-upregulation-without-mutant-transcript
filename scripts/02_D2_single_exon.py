"""D2a (relaxed version, all allele types): targets whose whole coding sequence lies in the last exon of the canonical
transcript cannot undergo exon-junction-dependent decay. Rule fixed in notes/D_tests_operational_2026-11-30.md before this ran."""
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
import duckdb, numpy as np, pandas as pd
from rdata.proj import Project
from lib.stats import add_bin, group_table, contrast

P = Project(__file__)
RAW = P.root / 'raw' / 'ensembl_paralogs_jun2026'
FK = 'data/knockout_compendium'

with P.run(__file__, params={'nmd_immune': 'all CDS in the last exon of the Ensembl canonical transcript',
                             'version': 'D2a: no restriction on allele type'}) as run:
    run.input('mouse_canonical_structure', path=str(RAW / 'mmusculus_canonical_structure.tsv.gz'))
    s = pd.read_csv(RAW / 'mmusculus_canonical_structure.tsv.gz', sep='\t', header=None,
                    names=['gene', 'tx', 'exon', 'rank', 'cds_start', 'cds_end'])
    g = s.groupby('gene').agg(n_exons=('rank', 'max'), n_cds_exons=('cds_start', lambda x: x.notna().sum()),
                              last_cds_rank=('rank', lambda r: np.nan)).reset_index()
    cds = s[s.cds_start.notna()].groupby('gene')['rank'].agg(['min', 'max']).rename(columns={'min': 'cds_first_rank', 'max': 'cds_last_rank'})
    g = g.drop(columns='last_cds_rank').merge(cds, on='gene', how='left')
    g['nmd_immune'] = (g.n_cds_exons == 1) & (g.cds_last_rank == g.n_exons)
    run.table('mouse_gene_structure', g, note='canonical transcript: exon count, coding-exon count, whether all CDS lies in the last exon')
    with P.connect(read_only=True) as c:
        o = c.execute("select * from probe_ko_pairs where not same_chr").df()
    fk = duckdb.connect(f'{FK}/flankko.duckdb', read_only=True)
    a4 = fk.execute("select mgi_symbol sym, ensembl_gene tens from a4_genes where mgi_symbol is not null").df(); fk.close()
    o = o.merge(a4, on='sym', how='inner')
    o = o.merge(g[['gene', 'nmd_immune', 'n_cds_exons']], left_on='tens', right_on='gene', how='inner')
    o['grp'] = np.where(o.nmd_immune, 'single_coding_exon', 'multi_exon')
    d = add_bin(o)
    tab = group_table(d, 'grp'); res = pd.DataFrame([contrast(d, 'grp', 'single_coding_exon', 'multi_exon')])
    run.table('d2a_groups', tab, note='D2a: paralog top/bottom 5% shares for single-coding-exon versus multi-exon targets')
    run.table('d2a_contrast', res, note='D2a: stratified difference (single minus multi) in top-5% share, target-clustered bootstrap')
    print('targets: single', o[o.nmd_immune].sym.nunique(), 'multi', o[~o.nmd_immune].sym.nunique())
    print(tab.round(3).to_string(index=False)); print(res.round(3).to_string(index=False))
    # all identity bins for context (not the primary statistic)
    o['b4'] = pd.cut(o.pid_max, [0, 30, 50, 70, 101], labels=['<30', '30-50', '50-70', '>=70'], right=False)
    ctx = o.groupby(['grp', 'b4'], observed=True).agg(n=('pct', 'size'), targets=('sym', 'nunique'), top5=('pct', lambda x: (x > .95).mean()), bottom5=('pct', lambda x: (x < .05).mean())).reset_index()
    run.table('d2a_context', ctx, note='D2a context: all identity bins'); print(ctx.round(3).to_string(index=False))
P.manifest()
