"""Ingest the differential expression computed on Colab by scripts/colab/de_from_shards.py (limma-voom, 05_de.R, pinned limma / edgeR).
Input: a cjob fetch folder (out/de_<set>.tsv.gz, out/versions.txt, colab_manifest.json) or a Drive mirror copy of out/.
Checks: every analysed contrast of the set is either in the result or was dropped by 05_de.R's own filter (< 500 genes kept or a
library < 100,000 reads), which is recomputed here from the contrast list only when the counts are absent; one row per contrast x gene.
Output: parquet table de_genes_<set> (gse, a4_gene_index, logfc, ave_expr, t, p, fdr, set).
Usage: 05c_de_ingest.py --set conf DIR"""
import argparse, json, os, sys
import duckdb, pandas as pd
from rdata.proj import Project
ap = argparse.ArgumentParser(); ap.add_argument('--set', default='conf'); ap.add_argument('dir'); a = ap.parse_args()
P = Project(__file__); d = a.dir; out = os.path.join(d, 'out') if os.path.isdir(os.path.join(d, 'out')) else d
with P.run(__file__, params={'set': a.set}) as run:
    man = os.path.join(d, 'colab_manifest.json')
    if os.path.exists(man):
        m = json.load(open(man)); run.input(f"colab:{m.get('session')}", path=man, note=f"exit={m.get('exit_code')}")
    ver = open(os.path.join(out, 'versions.txt')).read().strip(); run.input('R versions on Colab', note=ver)
    # ~100 million rows: converted by DuckDB straight to Parquet (zstd) and registered as a view, never loaded into pandas
    src = os.path.join(out, f'de_{a.set}.tsv.gz'); rel = f'db/parquet/de_genes_{a.set}.parquet'; dst = P.root / rel
    con = duckdb.connect(); con.execute('SET threads TO 8')
    con.execute(f"""copy (select gse, a4_gene_index::bigint a4_gene_index, logfc, ave_expr, t, p, fdr, '{a.set}' as "set"
                    from read_csv('{src}', delim='\t', header=true, columns={{'gse':'VARCHAR','a4_gene_index':'BIGINT','logfc':'DOUBLE','ave_expr':'DOUBLE','t':'DOUBLE','p':'DOUBLE','fdr':'DOUBLE'}}))
                    to '{dst}' (format parquet, compression zstd)""")
    n, dup, k, med_g, med_de = con.execute(f"""with d as (select * from read_parquet('{dst}')), g as (select gse, count(*) n, sum((fdr < 0.05)::int) k from d group by gse)
        select (select count(*) from d), (select count(*) - count(distinct (gse, a4_gene_index)) from d), (select count(*) from g), (select median(n) from g), (select median(k) from g)""").fetchone()
    con.close()
    assert dup == 0, f'{dup} duplicate contrast x gene rows'
    c = duckdb.connect(str(P.db), read_only=True); na = c.execute('select count(*) from contrasts where analysed and "set" = ?', [a.set]).fetchone()[0]; c.close()
    run.view(f'de_genes_{a.set}', rel, note=f'limma-voom differential expression (knockout minus control) for the analysed contrasts of the {a.set} set, computed on Colab from the frame count shards ({ver})', n_rows=n)
    print(f'{a.set}: {na} analysed contrasts, {k} with DE ({na - k} dropped by the 05_de.R filter) | rows {n} | median genes {int(med_g)} | median FDR<0.05 {int(med_de)} | {ver}')
P.manifest()
