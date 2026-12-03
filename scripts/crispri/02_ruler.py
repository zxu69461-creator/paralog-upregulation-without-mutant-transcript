#!/usr/bin/env python3
"""The fixed ruler (tadapt, notes/crispri.md): share of other-chromosome paralogs of the target that land in the top 5%
(and bottom 5%) of a perturbation's effects, by sequence identity, with target-clustered bootstrap intervals.
Calibration first: random genes and the paralog genes themselves in unrelated perturbations.
Usage: 02_ruler.py [dataset ...]   (default: every folder in work/crispri/ that holds effect_f16.npy)
Writes work/crispri/ruler/<dataset>.tsv and _pairs.tsv.gz, and adds the calibration to the dataset manifest."""
import json, sys, time
from pathlib import Path
sys.dont_write_bytecode = True                         # never write __pycache__ into the shared scripts/lib
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
import numpy as np, pandas as pd
from lib.pairs import load_human_paralogs
from lib.stats import add_bin, group_table

RAW = ROOT / 'raw' / 'ensembl_paralogs_jun2026'; W = ROOT / 'work' / 'crispri'; OUTR = W / 'ruler'; OUTR.mkdir(parents=True, exist_ok=True)
BINSET = [('<30', 0, 30), ('30-50', 30, 50), ('50-70', 50, 70), ('>=70', 70, 101), ('>=50', 50, 101)]


def excess(d, key, n_boot=2000, seed=1):               # verbatim computation of scripts/08_knockdown_dose.py
    top = (d.pct > 0.95).values.astype(float); keys = d[key].values; uk = np.unique(keys); idx = pd.Series(np.arange(len(d))).groupby(keys).apply(lambda x: x.values)
    rng = np.random.default_rng(seed); bs = []
    for _ in range(n_boot):
        rows = np.concatenate([idx[k] for k in rng.choice(uk, len(uk), replace=True)]); bs.append(top[rows].mean())
    return dict(n=len(d), targets=len(uk), top5=top.mean(), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5), bottom5=(d.pct < 0.05).mean())


def pct_rank(z):
    """percentile rank of each gene within one perturbation, over finite values: argsort(argsort(z)) / (n - 1)"""
    fin = np.isfinite(z); out = np.full(z.shape, np.nan, np.float32); v = z[fin]
    r = np.empty(len(v), np.int64); r[np.argsort(v, kind='stable')] = np.arange(len(v)); out[fin] = r / (len(v) - 1)
    return out


par, sym2ens, chrom = load_human_paralogs(RAW)
# every paralog relation (any chromosome), used only to decide which perturbations are unrelated to a gene
allp = pd.read_csv(RAW / 'hsapiens_paralogs_protein_coding.tsv.gz', sep='\t', header=None, names=['g', 'pg', 'id1', 'id2', 'type', 'lca']).dropna(subset=['pg'])
related = {}
for a, b in zip(allp.g, allp.pg): related.setdefault(a, set()).add(b); related.setdefault(b, set()).add(a)

names = sys.argv[1:] or sorted(p.parent.name for p in W.glob('*/effect_f16.npy'))
assert names, 'no dataset found'
for name in names:
    t0 = time.time(); D = W / name
    E = np.load(D / 'effect_f16.npy', mmap_mode='r'); rows = pd.read_csv(D / 'rows.tsv', sep='\t'); genes = pd.read_csv(D / 'genes.tsv', sep='\t')
    assert E.shape == (len(rows), len(genes)) and len(rows) and len(genes), (name, E.shape, len(rows), len(genes))
    G = genes.ensembl_gene.astype(str).values; gi = {}
    for i, g in enumerate(G): gi.setdefault(g, i)
    use = np.where((~rows.is_control.astype(bool)) & rows.target_ensembl.notna())[0]
    prim = rows.primary.astype(bool).values
    tgt = rows.target_ensembl.values
    grp = {k: v for k, v in par[par.pg.isin(gi)].groupby('g')}
    rand = np.random.default_rng(1).choice(len(G), min(1000, len(G)), replace=False)
    pgcols = sorted({gi[p] for r in use if tgt[r] in grp for p in grp[tgt[r]].pg})
    need = np.array(sorted(set(rand.tolist()) | set(pgcols))); where = {c: k for k, c in enumerate(need)}
    top = np.zeros((len(use), len(need)), bool); finm = np.zeros((len(use), len(need)), bool); obs = []
    for u, r in enumerate(use):
        z = np.asarray(E[r], dtype=np.float32); pc = pct_rank(z)
        v = pc[need]; finm[u] = np.isfinite(v); top[u] = np.nan_to_num(v, nan=-1.0) > 0.95
        t = tgt[r]
        if t not in grp: continue
        for pg, pid in zip(grp[t].pg, grp[t].pid_max):
            j = gi[pg]
            if np.isfinite(pc[j]): obs.append((r, t, pg, float(pid), float(z[j]), float(pc[j]), bool(prim[r])))
    o = pd.DataFrame(obs, columns=['row', 'target_ens', 'pg', 'pid_max', 'z', 'pct', 'primary'])
    assert len(o) > 100, (name, 'no paralog observations')
    # ---- calibration: unrelated perturbations only
    tuse = tgt[use]

    def null_share(col):
        g = G[col]; rel = related.get(g, set()) | {g}
        m = ~np.isin(tuse, list(rel)); k = where[col]; m &= finm[:, k]
        return top[m, k].sum(), m.sum()

    rr = [null_share(c) for c in rand]; rs = np.array([a / max(b, 1) for a, b in rr])
    rand_share = sum(a for a, _ in rr) / sum(b for _, b in rr)
    ns = {G[c]: (lambda a, b: a / b if b else np.nan)(*null_share(c)) for c in pgcols}
    o['null_top5'] = o.pg.map(ns)
    cal = dict(random_genes=int(len(rand)), unrelated_pairs=int(sum(b for _, b in rr)), random_gene_top5_share=float(rand_share), random_gene_top5_share_gene_p05_p50_p95=[float(x) for x in np.percentile(rs, [5, 50, 95])],
               pass_4_to_6_percent=bool(0.04 <= rand_share <= 0.06), perturbations_used_for_null=int(len(use)), matched_paralog_null_by_bin={})
    # ---- table
    res = []
    for setname, mask in [('primary', o.primary), ('unfiltered', np.ones(len(o), bool))]:
        d = o[mask]
        for lab, lo, hi in BINSET:
            x = d[(d.pid_max >= lo) & (d.pid_max < hi)].reset_index(drop=True)
            if not len(x): continue
            e = excess(x, 'target_ens')
            res.append(dict(dataset=name, set=setname, identity=lab, perturbations=int(x.row.nunique()), matched_null_top5=float(x.null_top5.mean()), **e))
    res = pd.DataFrame(res)
    for setname in ['primary', 'unfiltered']:           # independent cross-check of the >= 50 shares with the shared stats code
        d = o[o.primary] if setname == 'primary' else o
        gt = group_table(add_bin(d.assign(grp=setname)), 'grp', key='target_ens')
        a = float(gt[gt.bin == 'all>=50'].top5.iloc[0]); b = float(res[(res.set == setname) & (res.identity == '>=50')].top5.iloc[0])
        assert abs(a - b) < 1e-12, (name, setname, a, b)
    for lab, lo, hi in BINSET:
        x = o[(o.pid_max >= lo) & (o.pid_max < hi) & o.primary]
        cal['matched_paralog_null_by_bin'][lab] = float(x.null_top5.mean()) if len(x) else None
    res.to_csv(OUTR / f'{name}.tsv', sep='\t', index=False)
    o.to_csv(OUTR / f'{name}_pairs.tsv.gz', sep='\t', index=False)
    man = json.loads((D / 'manifest.json').read_text()); man['calibration'] = cal
    man['ruler'] = dict(script='scripts/crispri/02_ruler.py', run_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), table=f'work/crispri/ruler/{name}.tsv')
    (D / 'manifest.json').write_text(json.dumps(man, indent=1, default=str))
    n_prim = int(prim[use].sum())
    print(f'== {name}: perturbations {len(use)} (primary {n_prim}), genes {len(G)}; calibration random-gene top5 {rand_share:.4f} pass {cal["pass_4_to_6_percent"]}; {time.time() - t0:.0f}s')
    print(res.drop(columns='dataset').round(4).to_string(index=False))
