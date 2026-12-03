"""Mac: write the GSM list (all series in work/reads/series_todo.tsv) for the VM run-mapping job."""
import json, sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]; W = ROOT / 'work' / 'reads'; (W / 'in_map').mkdir(parents=True, exist_ok=True)
t = pd.read_csv(W / 'series_todo.tsv', sep='\t')
rows = []
for r in t.itertuples():
    for group, col in (('knockout', r.knockout), ('control', r.control)):
        rows += [(r.gse, g, r.sym, group) for g in json.loads(col)]
d = pd.DataFrame(rows, columns=['gse', 'gsm', 'sym', 'group'])
assert d.gsm.is_unique, 'a GSM appears in more than one series/group'
assert len(d) == t.n_samples.sum(), (len(d), t.n_samples.sum())
d.to_csv(W / 'samples.tsv', sep='\t', index=False)
d[['gse', 'gsm']].to_csv(W / 'in_map' / 'gsm.tsv', sep='\t', index=False)
print(len(t), 'series', len(d), 'GSM', d.gsm.nunique(), 'unique')
