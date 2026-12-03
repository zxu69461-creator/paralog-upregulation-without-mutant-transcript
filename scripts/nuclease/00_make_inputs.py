"""Small inputs uploaded to the Colab job: old-symbol -> current-symbol/Ensembl map from the HGNC complete set (read-only,
project `ref`) for guide targets absent from the 10x GRCh38-2020-A symbol column, and the Replogle K562 gwps gene list."""
import sys, hashlib
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'work' / 'nuclease' / 'colab_in'
HGNC = Path('data/ref/hgnc_complete_set.txt')
h = pd.read_csv(HGNC, sep='\t', dtype=str, low_memory=False)
rows = []
for r in h.itertuples():
    for old in str(r.prev_symbol).split('|'):
        if old and old != 'nan': rows.append((old, r.symbol, r.ensembl_gene_id, 'prev_symbol'))
    rows.append((r.symbol, r.symbol, r.ensembl_gene_id, 'approved'))
m = pd.DataFrame(rows, columns=['query', 'symbol_current', 'ensembl_gene', 'how']).dropna(subset=['ensembl_gene'])
assert len(m) > 40000, 'HGNC map unexpectedly small'
m.to_csv(OUT / 'hgnc_symbol_map.tsv', sep='\t', index=False)
v = pd.read_csv(ROOT / 'work' / 'colab_out' / 'tadD34' / 'replogle_var.tsv', sep='\t')
assert len(v) == 8248 and v.gene_id.is_unique
v.gene_id.to_csv(OUT / 'replogle_k562_genes.txt', index=False, header=False)
for p in [HGNC, ROOT / 'work/colab_out/tadD34/replogle_var.tsv', OUT / 'hgnc_symbol_map.tsv', OUT / 'replogle_k562_genes.txt']:
    print(p, p.stat().st_size, hashlib.md5(p.read_bytes()).hexdigest())
print('hgnc rows', len(m))
