"""Mac: reference gene sets for the VM job.
 * targets: the 639 target genes of series_todo.tsv; their canonical-transcript exons (BioMart, Ensembl June 2026 archive).
 * normalisers: every mouse protein-coding gene with NO Ensembl paralogue at all (file in raw/ensembl_paralogs_jun2026), not on Y/MT and not a target.
   A gene without paralogues cannot be a paralogue of any target, so no paralogue expression is ever computed in this lane.
Writes work/reads/ref/{genes.tsv, exons_ref.tsv}."""
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]; W = ROOT / 'work' / 'reads'; R = W / 'ref'
RAW = ROOT / 'raw' / 'ensembl_paralogs_jun2026'
e = pd.read_csv(R / 'biomart' / 'exons_canonical.tsv.gz', sep='\t', dtype={'chromosome_name': str})
e = e.rename(columns={'ensembl_gene_id': 'gene', 'ensembl_transcript_id': 'tx', 'ensembl_exon_id': 'exon', 'exon_chrom_start': 'start', 'exon_chrom_end': 'end', 'chromosome_name': 'chr', 'external_gene_name': 'sym', 'gene_biotype': 'biotype'})
assert e.groupby('gene').tx.nunique().max() == 1
todo = pd.read_csv(W / 'series_todo.tsv', sep='\t')
targets = todo[['ensembl_gene', 'sym']].drop_duplicates('ensembl_gene').sort_values('ensembl_gene').reset_index(drop=True)
missing = set(targets.ensembl_gene) - set(e.gene); assert not missing, f'targets without canonical exons: {sorted(missing)[:5]}'
p = pd.read_csv(RAW / 'mmusculus_paralogs_protein_coding.tsv.gz', sep='\t', header=None, names=['gene', 'para', 'pid', 'pid_r1', 'otype', 'subtype'])
assert p.para.notna().sum() > 600_000, 'paralogue table looks truncated'
single = set(p[p.para.isna()].gene) - set(p.gene[p.para.notna()]) - set(p.para.dropna())
norm = e[e.gene.isin(single) & ~e.gene.isin(targets.ensembl_gene) & ~e.chr.isin(['Y', 'MT']) & (e.biotype == 'protein_coding')]
norm_genes = norm[['gene']].drop_duplicates().sort_values('gene').reset_index(drop=True)
g = pd.concat([targets.rename(columns={'ensembl_gene': 'gene'}).assign(set='T', idx=range(len(targets))),
               norm_genes.assign(set='N', idx=range(len(norm_genes)))], ignore_index=True)
info = e.drop_duplicates('gene').set_index('gene')
g['sym'] = g.sym.fillna(g.gene.map(info.sym)); g['chr'] = g.gene.map(info.chr); g['strand'] = g.gene.map(info.strand); g['tx'] = g.gene.map(info.tx)
g[['set', 'idx', 'gene', 'sym', 'chr', 'strand', 'tx']].to_csv(R / 'genes.tsv', sep='\t', index=False)
x = e.merge(g[['set', 'idx', 'gene']], on='gene')[['set', 'idx', 'gene', 'tx', 'exon', 'rank', 'chr', 'strand', 'start', 'end', 'biotype']].sort_values(['set', 'idx', 'rank'])
x.to_csv(R / 'exons_ref.tsv', sep='\t', index=False)
# exons of the target genes that overlap an exon of ANOTHER gene (any biotype): reads from the neighbour can mask a loss
allx = e[['gene', 'chr', 'start', 'end']]
rows = []
for ch, tx_ in x[x.set == 'T'].groupby('chr'):
    other = allx[allx.chr == ch].sort_values('start')
    s, en, gn = other.start.to_numpy(), other.end.to_numpy(), other.gene.to_numpy()
    import numpy as np
    for r in tx_.itertuples():
        m = (s <= r.end) & (en >= r.start) & (gn != r.gene)
        rows.append((r.gene, r.exon, r.rank, bool(m.any()), ','.join(sorted(set(gn[m]))[:5])))
ov = pd.DataFrame(rows, columns=['gene', 'exon', 'rank', 'overlaps_other_gene', 'other_genes'])
ov.to_csv(R / 'target_exon_overlap.tsv', sep='\t', index=False)
print('targets', len(targets), '| normaliser genes', len(norm_genes), '| ref exon rows', len(x), '| target exons', len(ov), 'overlapping another gene', int(ov.overlaps_other_gene.sum()))
