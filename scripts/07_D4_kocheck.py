"""D4: human knockout cell models with read-level transcript genotype (kocheck census) and ARCHS4 gene counts.
Groups by verdict; role and limits written in notes/D_tests_operational_2026-11-30.md before this ran (replication and
negative control, not a mechanism test). Rank = expression-matched percentile (notes/deviations.md, item 2)."""
import sys, json
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
import numpy as np, pandas as pd
from rdata.proj import Project
from lib.stats import add_bin, group_table, contrast
from lib.pairs import load_human_paralogs, observations, null_top5

P = Project(__file__)
RAW = P.root / 'raw' / 'ensembl_paralogs_jun2026'; D = P.root / 'work' / 'colab_out' / 'tadD34'
CLS = {'complete': 'frameshift_transcript', 'complete (transcript absent)': 'transcript_absent', 'in-frame escape': 'in_frame',
       'residual WT': 'incomplete', 'partial': 'incomplete', 'residual WT + in-frame escape': 'incomplete'}

with P.run(__file__, params={'units': 'clones, knockout lines and unclear models; pools excluded', 'level': 'log2(CPM+1), CPM >= 1 in either group'}) as run:
    for f in ['kocheck_ko_log2cpm_f16.npy', 'kocheck_ctrl_log2cpm_f16.npy', 'kocheck_rows.tsv', 'manifest_C.json']:
        run.input(f'colab:tadD34:{f}', path=str(D / f))
    man = json.load(open(D / 'manifest_C.json')); print('ARCHS4:', man['archs4_url'], 'samples present', man['samples_present'], 'of', man['samples_wanted'], 'units', man['units'])
    par, sym2ens, chrom = load_human_paralogs(RAW)
    KO = np.load(D / 'kocheck_ko_log2cpm_f16.npy', mmap_mode='r'); CT = np.load(D / 'kocheck_ctrl_log2cpm_f16.npy', mmap_mode='r')
    genes = pd.read_csv(D / 'kocheck_genes.tsv', sep='\t'); rows = pd.read_csv(D / 'kocheck_rows.tsv', sep='\t')
    units = pd.read_csv(P.root / 'work' / 'colab_in' / 'kocheck_units.tsv', sep='\t')
    rows = rows.merge(units, on='unit_id', how='left'); rows['grp'] = rows.verdict.map(CLS)
    gid = genes.ensembl_gene.values if genes.ensembl_gene.astype(str).str.startswith('ENSG').mean() > 0.5 else genes.symbol.map(sym2ens).values
    tens = [sym2ens.get(g) if isinstance(g, str) else None for g in rows.gene.where(rows.gene.notna(), rows.target)]
    o, meta = observations(KO, CT, np.array([str(x) for x in gid]), rows, tens, par)
    rows = pd.concat([rows, meta], axis=1); rows['target_ens'] = tens
    o = o.merge(rows[['unit_id', 'grp', 'kind', 'verdict', 'series', 'gene']], left_on='row', right_index=True); o['sym'] = o.target_ens
    run.table('d4_units', rows, note='kocheck units with ARCHS4 coverage: verdict group, target level in controls and its log2 change')
    run.table('d4_pairs', o, note='kocheck: unit x paralog of the target (other chromosomes), log2 change and expression-matched rank')
    print(rows.groupby('grp', dropna=False).agg(units=('unit_id', 'size'), median_target_lfc=('target_lfc', 'median')).round(2).to_string())
    d = add_bin(o[o.grp.notna()]); tab = group_table(d, 'grp')
    run.table('d4_groups', tab, note='D4: paralog top/bottom 5% shares by transcript genotype of the knockout model')
    print(tab[tab.bin == 'all>=50'].round(3).to_string(index=False))
    mask = rows.grp.notna().values
    v, vraw, n = null_top5(KO, CT, np.array([str(x) for x in gid]), mask, o[o.pid_max >= 50].pg.unique())
    print('null top-5% share of the same paralog genes across all units:', round(v, 3), '(raw rank', round(vraw, 3), ') n', n)
    res = [contrast(d, 'grp', 'frameshift_transcript', b) for b in ['incomplete', 'in_frame', 'transcript_absent'] if (d.grp == b).sum() > 0]
    res = pd.DataFrame(res); res['null_top5'] = v
    run.table('d4_contrast', res, note='D4: frameshift-transcript units minus each other group, stratified difference in top-5% share')
    print(res.round(3).to_string(index=False))
P.manifest()
