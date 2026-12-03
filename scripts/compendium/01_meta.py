"""Sample and gene metadata of ARCHS4 mouse (2026-11-06 release, read remotely from the published HDF5), gene positions from MGI (Ensembl gene models, GRCm39),
and MGI phenotypic alleles with their construction type.
a4_samples:  one row per ARCHS4 mouse sample (GSM, series, title, characteristics, source, single-cell probability, date, strategy).
a4_genes:    ARCHS4 gene rows (Ensembl id, symbol, biotype) with MGI chromosome and GRCm39 coordinates.
mgi_alleles: MGI phenotypic alleles: symbol, type (Targeted / Endonuclease-mediated / ...), attributes, PubMed id of the
             original reference, gene; kind = tm (ES-cell targeting) / em (endonuclease) / other; komp = large-consortium allele.
Usage: 01_meta.py"""
import sys
import duckdb, pandas as pd
from rdata.proj import Project
P = Project(__file__); W = P.root / 'work'; M = 'data/raw/MGI_reports_202611/'
URL = 'https://s3.k8s.maayanlab.cloud/archs4/files/mouse_gene_v2.latest.h5'
with P.run(__file__, params={'archs4_release': '2026-11-06'}) as run:
    run.input('ARCHS4_mouse_v2', path=W / 'archs4_mouse_samples.parquet', url=URL)
    run.input('MGI_reports_202611', path=M + 'MGI_Gene_Model_Coord.rpt', url='https://www.informatics.jax.org/downloads/reports/MGI_Gene_Model_Coord.rpt')
    run.input('MGI_reports_202611', path=M + 'MGI_PhenotypicAllele.rpt', url='https://www.informatics.jax.org/downloads/reports/MGI_PhenotypicAllele.rpt')
    c = duckdb.connect(); s = c.execute(f"select * from '{W}/archs4_mouse_samples.parquet'").df(); g = c.execute(f"select * from '{W}/archs4_mouse_genes.parquet'").df()
    s['a4_index'] = range(len(s)); s['gse'] = s.series_id.str.split(',').str[0]
    mg = pd.read_csv(M + 'MGI_Gene_Model_Coord.rpt', sep='\t', dtype=str, index_col=False).iloc[:, :15]
    mg.columns = ['mgi_id', 'marker_type', 'mgi_symbol', 'name', 'build', 'entrez', 'ncbi_chr', 'ncbi_start', 'ncbi_end', 'ncbi_strand', 'ensembl_gene', 'chr', 'start', 'end', 'strand']
    mg = mg[mg.ensembl_gene.notna() & mg.start.notna()].drop_duplicates('ensembl_gene')
    for k in ('start', 'end'): mg[k] = pd.to_numeric(mg[k], errors='coerce')
    g['a4_gene_index'] = range(len(g)); g = g.merge(mg[['ensembl_gene', 'mgi_id', 'mgi_symbol', 'chr', 'start', 'end', 'strand']], on='ensembl_gene', how='left')
    a = pd.read_csv(M + 'MGI_PhenotypicAllele.rpt', sep='\t', comment='#', header=None, dtype=str)
    a = a.iloc[:, :8]; a.columns = ['allele_id', 'allele', 'allele_name', 'allele_type', 'attributes', 'pmid', 'gene_mgi_id', 'gene']
    a['kind'] = a.allele.str.extract(r'<(tm|em)\d', expand=False).fillna('other')
    a['komp'] = a.allele.str.contains(r'KOMP|EUCOMM|Wtsi|Vlcg|Mbp|Hmgu|Ics|Tcp|Bay|IMPC', na=False)
    run.parquet('a4_samples', s, note='ARCHS4 mouse 2026-11-06: one row per sample (GSM, series, title, characteristics, source, single-cell probability, submission date, library strategy, column index)')
    run.table('a4_genes', g, note='ARCHS4 mouse gene rows with MGI symbol, chromosome and GRCm39 Ensembl coordinates (joined on Ensembl gene id)')
    run.table('mgi_alleles', a, note='MGI phenotypic alleles: type, attributes, original PubMed id, gene; kind tm / em / other; komp = consortium allele')
    print('samples', len(s), '| genes', len(g), 'with coordinates', int(g.start.notna().sum()), '| alleles', len(a), a.kind.value_counts().to_dict(), '| komp tm', int(((a.kind == 'tm') & a.komp).sum()))
P.manifest()
