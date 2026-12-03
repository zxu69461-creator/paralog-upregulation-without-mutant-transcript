"""QC sanity check (not part of the ruler): effect profiles of the same essential target in two screens (K562 essential as the
reference) should agree better than profiles of random targets. Writes work/crispri/ruler/cross_screen_essential.tsv."""
import numpy as np, pandas as pd
from pathlib import Path
W = Path(__file__).resolve().parents[2] / 'work' / 'crispri'; OUT = []
def load(n):
    r = pd.read_csv(W / n / 'rows.tsv', sep='\t'); g = pd.read_csv(W / n / 'genes.tsv', sep='\t'); e = np.load(W / n / 'effect_f16.npy', mmap_mode='r'); return r, g, e
ra, ga, Ea = load('replogle_k562_essential')
first = ra[ra.primary].reset_index().drop_duplicates(subset=['target_ensembl']).set_index('target_ensembl')['index']
for n in ['replogle_k562_gwps', 'replogle_rpe1_essential', 'nadig_hepg2', 'nadig_jurkat', 'xatlas_hct116', 'xatlas_hek293t', 'kolf_ipsc']:
    rb, gb, Eb = load(n)
    common = sorted(set(ga.ensembl_gene) & set(gb.ensembl_gene)); ia = pd.Index(ga.ensembl_gene).get_indexer(common); ib = pd.Index(gb.ensembl_gene).get_indexer(common)
    m = [(i, int(first[t])) for i, t in zip(rb.index[rb.primary], rb.target_ensembl[rb.primary]) if t in first.index]
    rng = np.random.default_rng(0); pool = [b for _, b in m]; same = []; rand = []
    for i, j in m:
        x = np.asarray(Eb[i], np.float32)[ib]; y = np.asarray(Ea[j], np.float32)[ia]; z = np.asarray(Ea[int(rng.choice(pool))], np.float32)[ia]
        f = np.isfinite(x) & np.isfinite(y) & np.isfinite(z); same.append(np.corrcoef(x[f], y[f])[0, 1]); rand.append(np.corrcoef(x[f], z[f])[0, 1])
    s = np.array(same); r = np.array(rand)
    OUT.append(dict(dataset=n, versus='replogle_k562_essential', shared_essential_targets=len(m), median_r_same_target=float(np.median(s)), median_r_random_target=float(np.median(r)), share_same_above_random=float((s > r).mean())))
o = pd.DataFrame(OUT); o.to_csv(W / 'ruler' / 'cross_screen_essential.tsv', sep='\t', index=False); print(o.round(3).to_string(index=False))
