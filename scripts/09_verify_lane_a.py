"""Independent check of lane A deliveries (work/nuclease/*) before use: shapes, on-target values, the gene-wise transform,
on-target grading and ruler calibration by expression decile. Reads no target -> own-paralog value."""
import sys, json
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
import numpy as np, pandas as pd
from pathlib import Path
from nuclease.recentre import recentre

W = Path(__file__).resolve().parents[1] / 'work' / 'nuclease'
rng = np.random.default_rng(20261130); out = []
for d in sorted(p for p in W.iterdir() if (p / 'effect_f16.npy').exists()):
    E = np.load(d / 'effect_f16.npy').astype(np.float32); C = np.load(d / 'effect_cutref_f16.npy').astype(np.float32)
    rows = pd.read_csv(d / 'rows.tsv', sep='\t'); genes = pd.read_csv(d / 'genes.tsv', sep='\t'); man = json.load(open(d / 'manifest.json'))
    assert E.shape == C.shape == (len(rows), len(genes)), (d.name, E.shape, len(rows), len(genes))
    assert genes.ensembl_gene.is_unique and rows.perturbation_id.is_unique
    gi = {g: i for i, g in enumerate(genes.ensembl_gene)}
    tg = rows.control_class == 'targeting'
    # on-target z stored in rows equals the matrix entry
    chk = [(E[i, gi[t]], z) for i, (t, z) in enumerate(zip(rows.target_ensembl, rows.on_target_z)) if isinstance(t, str) and t in gi and np.isfinite(z)]
    dz = max(abs(a - b) for a, b in chk) if chk else np.nan
    # the gene-wise transform reproduces from effect_f16 (per condition; reference = targeting + cutting-control rows)
    cond = rows['condition'] if 'condition' in rows else pd.Series('all', index=rows.index)
    cutctl = rows.control_class.str.contains('cut') & ~rows.control_class.str.contains('uncut') | rows.control_class.isin(['intergenic_control']) & (rows.modality == 'nuclease')
    R = np.full(E.shape, np.nan, dtype=np.float32)
    for c in cond.unique():
        m = (cond == c).values; ref = (tg | cutctl).values[m]
        if ref.sum() >= 20: R[m] = recentre(E[m], ref)
    ok = np.isfinite(R) & np.isfinite(C); rep = float(np.corrcoef(R[ok], C[ok])[0, 1]) if ok.any() else np.nan
    mad = float(np.nanmedian(np.abs(R[ok] - C[ok]))) if ok.any() else np.nan
    # calibration of the delivered cutref matrix: expressed genes, targeting rows, own target column excluded
    ex = genes.expressed.values.astype(bool); X = C[tg.values][:, ex]; lvl = genes.mean_umi_ctrl.values[ex]
    pct = X.argsort(axis=1).argsort(axis=1) / (X.shape[1] - 1); hit = pct > 0.95
    sel = rng.choice(X.shape[1], min(2000, X.shape[1]), replace=False)
    dec = pd.qcut(pd.Series(lvl).rank(method='first'), 10, labels=False).values
    by = [hit[:, dec == k].mean() for k in range(10)]
    res = rows[tg].on_target_effect
    out.append(dict(dataset=d.name, rows=len(rows), targeting=int(tg.sum()), targets=rows[tg].target_ensembl.nunique(), genes=len(genes), expressed=int(ex.sum()),
                    nonfinite=int((~np.isfinite(C)).sum()), ontarget_z_maxdiff=dz, cutref_reproduced_r=rep, cutref_median_absdiff=mad,
                    random_top5=float(hit[:, sel].mean()), decile_min=min(by), decile_max=max(by),
                    residual_median=float(res.median()), frac_rows_target_down=float((rows[tg].on_target_z < 0).mean()),
                    grade='strong' if res.median() <= 0.75 else 'weak', control_classes=','.join(sorted(rows.control_class.unique()))))
o = pd.DataFrame(out); o.to_csv(W / 'verify_main_session.tsv', sep='\t', index=False)
pd.set_option('display.width', 250); print(o.drop(columns='control_classes').round(3).to_string(index=False)); print(o[['dataset', 'control_classes']].to_string(index=False))
