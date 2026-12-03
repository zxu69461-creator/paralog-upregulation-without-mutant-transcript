"""Counts only (no effect values are read): for every finalized nuclease dataset, how many targeted genes also have a CRISPRi
perturbation in the same cell type, and how many target -> paralog pairs (identity >= 50, other chromosome, paralog among the
measured genes) that gives. K562: Replogle gwps perturbation list (work/colab_out/tadD34); CD4 T: targets present in the
project table probe_kd_pairs (read-only, Zhu CD4 T CRISPRi; targets with at least one paralog row).
Writes work/nuclease/overlap_counts.tsv."""
import sys
from pathlib import Path
import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from lib.pairs import load_human_paralogs

W = ROOT / 'work' / 'nuclease'
par, sym2ens, _ = load_human_paralogs(ROOT / 'raw' / 'ensembl_paralogs_jun2026')
par = par[par.pid_max >= 50]
ob = pd.read_csv(ROOT / 'work' / 'colab_out' / 'tadD34' / 'replogle_obs.tsv', sep='\t', usecols=['gene_transcript'])
k562 = set(ob.gene_transcript.str.extract(r'(ENSG\d+)')[0].dropna())
con = duckdb.connect(str(ROOT / 'db' / 'tadapt.duckdb'), read_only=True)
zsym = [r[0] for r in con.execute('SELECT DISTINCT sym FROM probe_kd_pairs').fetchall()]
zhu_genes = {r[0] for r in con.execute('SELECT DISTINCT pg FROM probe_kd_pairs').fetchall()}; con.close()
zhu = {sym2ens[s] for s in zsym if s in sym2ens}
k562_genes = set(pd.read_csv(ROOT / 'work' / 'colab_out' / 'tadD34' / 'replogle_var.tsv', sep='\t', usecols=['gene_id']).gene_id)
assert len(k562) > 5000 and len(zhu) > 1000 and len(zhu_genes) > 1000, 'counterpart lists unexpectedly small'
MEASURED = {'K562': k562_genes, 'T': zhu_genes}                           # paralogs must also be measured in the CRISPRi arm

out = []
for d in sorted(p for p in W.iterdir() if (p / 'manifest.json').exists()):
    rows = pd.read_csv(d / 'rows.tsv', sep='\t'); genes = pd.read_csv(d / 'genes.tsv', sep='\t'); G = set(genes.ensembl_gene)
    t = rows[rows.control_class == 'targeting']
    cell = t.cell_type.iloc[0]; mod = t.modality.iloc[0]
    T = set(t.target_ensembl.dropna()) - {''}
    row = dict(dataset=d.name, cell_type=cell, modality=mod, targeting_rows=len(t), targets=t.target_symbol.nunique(), targets_with_ensembl=len(T),
               genes=len(G), pairs_all_targets=int(len(par[par.g.isin(T) & par.pg.isin(G)])))
    other = k562 if cell == 'K562' else zhu if 'T cell' in cell else None
    row['counterpart'] = 'Replogle K562 CRISPRi' if cell == 'K562' else 'Zhu CD4 T CRISPRi' if 'T cell' in cell else 'see lane B'
    if other is not None:
        S = T & other; p = par[par.g.isin(S) & par.pg.isin(G & MEASURED['K562' if cell == 'K562' else 'T'])]
        row.update(targets_in_counterpart=len(S), pairs_in_counterpart=int(len(p)), targets_with_pairs_in_counterpart=int(p.g.nunique()))
    out.append(row)
out = pd.DataFrame(out); assert len(out), 'no finalized datasets'
out.to_csv(W / 'overlap_counts.tsv', sep='\t', index=False)
print(out.to_string(index=False))
# union over nuclease datasets of the same cell type: distinct target -> paralog pairs available for pairing
for label, sel, other in [('K562 nuclease (all)', lambda c, m: c == 'K562' and m == 'nuclease', k562), ('CD4 T nuclease (all)', lambda c, m: 'CD4' in c and m == 'nuclease', zhu)]:
    pairs = set()
    for d in sorted(p for p in W.iterdir() if (p / 'manifest.json').exists()):
        rows = pd.read_csv(d / 'rows.tsv', sep='\t'); G = set(pd.read_csv(d / 'genes.tsv', sep='\t').ensembl_gene)
        t = rows[rows.control_class == 'targeting']
        if not sel(t.cell_type.iloc[0], t.modality.iloc[0]): continue
        p = par[par.g.isin(set(t.target_ensembl.dropna()) & other) & par.pg.isin(G & MEASURED['K562' if label.startswith('K562') else 'T'])]
        pairs |= set(zip(p.g, p.pg))
    print(label, 'distinct pairs', len(pairs), 'targets', len({a for a, _ in pairs}))
    if label.startswith('K562'):                                  # how many of these are new relative to the D3 pairs already tested (keys only)
        con = duckdb.connect(str(ROOT / 'db' / 'tadapt.duckdb'), read_only=True)
        old = set(con.execute("SELECT DISTINCT e.target_ens, e.pg FROM d3_encode_pairs e JOIN d3_replogle_pairs r ON e.target_ens = r.target_ens AND e.pg = r.pg "
                              "WHERE e.modality = 'CRISPR' AND e.cell = 'K562' AND e.pid_max >= 50").fetchall()); con.close()
        both = old | pairs
        print('  D3 pairs already tested (ENCODE nuclease x Replogle)', len(old), '| new pairs added', len(pairs - old), '| union', len(both), 'targets', len({a for a, _ in both}))
