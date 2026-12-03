"""Assignment / signal sanity check, no paralog statistic: for pairs of datasets with the same targets, is the transcriptome-wide
response of a target in dataset A closer to the SAME target in dataset B than to other targets?
For each shared target: Pearson r between the two effect profiles over shared expressed genes (the target itself removed),
and the share of mismatched targets whose r is lower (0.5 = no signal, 1 = every other target is further away).
Uses effect_cutref (gene-wise robust z) when present; Replogle K562 CRISPRi is recentred the same way.
Writes work/nuclease/consistency_qc.tsv."""
import sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
from recentre import recentre
W = ROOT / 'work' / 'nuclease'

def load(name, condition=None):
    d = W / name
    f = d / 'effect_cutref_f16.npy'
    E = np.load(f if f.exists() else d / 'effect_f16.npy').astype(np.float32)
    r = pd.read_csv(d / 'rows.tsv', sep='\t'); g = pd.read_csv(d / 'genes.tsv', sep='\t')
    m = (r.control_class == 'targeting') & r.target_ensembl.notna()
    if condition is not None: m &= r.condition.astype(str) == condition
    assert m.sum() > 0, f'{name} {condition}: no rows'
    X = pd.DataFrame(E[m.values][:, g.expressed.values], index=r.target_ensembl[m].values, columns=g.ensembl_gene[g.expressed.values].values)
    return X.groupby(level=0).mean()

def load_replogle():
    D = ROOT / 'work' / 'colab_out' / 'tadD34'
    Z = np.load(D / 'replogle_k562_gwps_z_f16.npy', mmap_mode='r'); o = pd.read_csv(D / 'replogle_obs.tsv', sep='\t'); v = pd.read_csv(D / 'replogle_var.tsv', sep='\t')
    t = o.gene_transcript.str.extract(r'(ENSG\d+)')[0]
    E = recentre(Z, t.notna().values)
    X = pd.DataFrame(E[t.notna().values], index=t[t.notna()].values, columns=v.gene_id.values)
    return X.groupby(level=0).mean()

def compare(A, B, label):
    genes = A.columns.intersection(B.columns); shared = A.index.intersection(B.index)
    if len(shared) < 8: return dict(pair=label, shared_targets=len(shared))
    a = A.loc[shared, genes].values.astype(float); b = B.loc[shared, genes].values.astype(float)
    pos = {g: j for j, g in enumerate(genes)}
    for i, t in enumerate(shared):
        if t in pos: a[i, pos[t]] = 0.0; b[i, pos[t]] = 0.0
    a = np.clip(a, -10, 10); b = np.clip(b, -10, 10)
    a = (a - a.mean(1, keepdims=True)) / a.std(1, keepdims=True); b = (b - b.mean(1, keepdims=True)) / b.std(1, keepdims=True)
    C = a @ b.T / a.shape[1]
    same = np.diag(C); off = C[~np.eye(len(shared), dtype=bool)]
    auc = np.array([(np.delete(C[i], i) < C[i, i]).mean() for i in range(len(shared))])
    return dict(pair=label, shared_targets=len(shared), genes=len(genes), median_r_same=float(np.median(same)), median_r_other=float(np.median(off)),
                mean_share_of_others_below_same=float(auc.mean()), targets_ranked_first=float((auc >= 1 - 1e-9).mean()))

res = []
repl = load_replogle()
k1 = load('GSE256096_K562_WT')
res.append(compare(k1, repl, 'GSE256096 K562 nuclease vs Replogle CRISPRi'))
for day in ['Day4', 'Day7', 'Day10', 'Day14']:
    n = load('Drepanos2026_K562_nuclease', day); i = load('Drepanos2026_K562_CRISPRi', day)
    res.append(compare(n, repl, f'Drepanos K562 nuclease {day} vs Replogle CRISPRi'))
    res.append(compare(n, i, f'Drepanos K562 nuclease {day} vs Drepanos CRISPRi {day}'))
res.append(compare(load('Drepanos2026_K562_nuclease', 'Day7'), k1, 'Drepanos K562 nuclease Day7 vs GSE256096'))
res.append(compare(load('Drepanos2026_A549_nuclease'), load('Drepanos2026_A549_CRISPRi'), 'Drepanos A549 nuclease vs CRISPRi'))
cd4 = pd.concat([load('GSE171677_CD4T'), load('GSE271788_CD4T')], join='inner')
mem = load('Memento2024_CD4T')
res.append(compare(mem, cd4, 'Memento CD4 T vs arrayed bulk CD4 T (GSE171677+GSE271788)'))
for cond in ['stimulated', 'unstimulated']:
    res.append(compare(load('Datlinger2017_Jurkat', cond), load('Datlinger2021_Jurkat', cond), f'Datlinger 2017 vs 2021 Jurkat {cond}'))
res.append(compare(load('Shifrut2018_CD8T', 'stim'), cd4, 'Shifrut CD8 T stim vs arrayed bulk CD4 T'))
res.append(compare(load('Shifrut2018_CD8T', 'stim'), load('Shifrut2018_CD8T', 'nostim'), 'Shifrut stim vs unstimulated'))
h = {c: load('GSE250558_HEKRAFER', c) for c in ['6h', '12h', '18h']}
res.append(compare(h['6h'], h['18h'], 'GSE250558 6 h vs 18 h'))
res = pd.DataFrame(res); res.to_csv(W / 'consistency_qc.tsv', sep='\t', index=False)
print(res.round(3).to_string(index=False))
