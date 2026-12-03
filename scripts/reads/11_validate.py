"""Mac: agreement between the subsampled run and the full run of the same samples.
Usage: 11_validate.py --sub DIR [DIR...] --full DIR [DIR...] --out TAG
Per sample: exon counts per million normaliser reads (both runs), Pearson r and Spearman rho of log2(x + 0.5) over the target's exons,
agreement of "exon has any read", the median full/sub ratio of the per-million values for exons with >= 20 reads in the full run, and the chromosome
distribution of the normaliser reads (largest relative difference over autosomes). Series level: the class from 10_classify.py applied to the series
with all its samples taken from each run (only series whose samples are all in both)."""
import argparse, glob, json, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd, duckdb
ROOT = Path(__file__).resolve().parents[2]; W = ROOT / 'work' / 'reads'
sys.path.insert(0, str(Path(__file__).parent))
ap = argparse.ArgumentParser(); ap.add_argument('--sub', nargs='+', required=True); ap.add_argument('--full', nargs='+', required=True); ap.add_argument('--out', default='validation'); a = ap.parse_args()
def load(dirs):
    R = {}
    for d in dirs:
        out = Path(d) / 'out' if (Path(d) / 'out').is_dir() else Path(d)
        for f in glob.glob(str(out / 'res' / '*.json')):
            r = json.load(open(f)); r['_norm'] = np.load(out / 'norm' / f"{r['gsm']}.npy"); z = np.load(out / 'cov' / f"{r['gsm']}.npz"); r['_cov'] = (z['unique'], z['multi']); R[r['gsm']] = r
    return R
S, F = load(a.sub), load(a.full); both = sorted(set(S) & set(F))
g = pd.read_csv(W / 'ref' / 'genes.tsv', sep='\t', dtype={'chr': str}); chroms = g[g.set == 'N'].sort_values('idx').chr.to_numpy()
rows = []
for k in both:
    s, f = S[k], F[k]; ex = list(f['exon_unique'])
    xs = np.array([s['exon_unique'][e] for e in ex], float); xf = np.array([f['exon_unique'][e] for e in ex], float)
    ps, pf = xs / s['norm_reads'] * 1e6, xf / f['norm_reads'] * 1e6
    big = xf >= 20
    ls, lf = np.log2(ps + 0.5), np.log2(pf + 0.5)
    sh = lambda r: np.array([r['_norm'][chroms == str(c)].sum() for c in range(1, 20)], float)
    a_, b_ = sh(s), sh(f); a_ /= a_.sum(); b_ /= b_.sum()
    rows.append(dict(gsm=k, gse=f['gse'], sym=f['sym'], group=f['group'], layout=f['layout'], reads_sub=s['reads'], reads_full=f['reads'], fraction=s['reads'] / f['reads'], exons=len(ex),
                     exons_ge20_full=int(big.sum()), exon_reads_sub=int(xs.sum()), exon_reads_full=int(xf.sum()),
                     pearson_log=float(np.corrcoef(ls, lf)[0, 1]) if len(ex) > 2 and ls.std() > 0 and lf.std() > 0 else np.nan,
                     spearman=float(pd.Series(ls).corr(pd.Series(lf), method='spearman')) if len(ex) > 2 else np.nan,
                     detected_agree=float(np.mean((xs > 0) == (xf > 0))), median_full_over_sub_ge20=float(np.median(pf[big] / ps[big])) if big.any() and (ps[big] > 0).all() else np.nan,
                     max_chrom_share_ratio=float(np.max(np.abs(np.log2(a_ / b_))))))
V = pd.DataFrame(rows); V.to_csv(W / f'{a.out}_samples.tsv', sep='\t', index=False)
print(V.round(3).to_string())
smp = pd.read_csv(W / 'samples.tsv', sep='\t')
full_series = [gse for gse, d in smp.groupby('gse') if set(d.gsm) <= set(both)]
print('series with every sample in both runs:', full_series)
if full_series:
    import shutil, tempfile
    out = {}
    for name, R in (('sub', S), ('full', F)):
        t = Path(tempfile.mkdtemp()); (t / 'res').mkdir(); (t / 'norm').mkdir(); (t / 'cov').mkdir()
        for gsm, r in R.items():
            if r['gse'] in full_series:
                np.save(t / 'norm' / f'{gsm}.npy', r['_norm']); np.savez_compressed(t / 'cov' / f'{gsm}.npz', unique=r['_cov'][0], multi=r['_cov'][1]); json.dump({k: v for k, v in r.items() if not k.startswith('_')}, open(t / 'res' / f'{gsm}.json', 'w'))
        tag = f'{a.out}_{name}'
        subprocess.run([sys.executable, str(Path(__file__).parent / '10_classify.py'), '--in', str(t), '--tag', tag], check=True, capture_output=True)
        out[name] = pd.read_csv(W / f'{tag}_series_transcript_status.tsv', sep='\t'); E = duckdb.sql(f"select * from '{W / (tag + '_exon_coverage.parquet')}'").df(); out[name + '_e'] = E; shutil.rmtree(t)
    cols = ['read_class', 'evidence', 'n_assessable_exons', 'n_assessable_segments', 'lowest_exon_ratio', 'median_exon_ratio', 'gene_ratio', 'skip_junctions']
    m = out['sub'][['gse', 'sym'] + cols].merge(out['full'][['gse'] + cols], on='gse', suffixes=('_sub', '_full'))
    print(m.to_string())
    e = out['sub_e'].merge(out['full_e'], on=['gse', 'exon'], suffixes=('_sub', '_full')); b = e[e.assessable_sub & e.assessable_full]
    print('exon ratios (assessable in both):', len(b), 'Pearson', round(float(np.corrcoef(np.log2(b.ratio_sub + 0.05), np.log2(b.ratio_full + 0.05))[0, 1]), 3) if len(b) > 2 else None,
          '| call agreement (<0.15 / >0.30 / between):', round(float(np.mean(np.digitize(b.ratio_sub, [0.15, 0.30]) == np.digitize(b.ratio_full, [0.15, 0.30]))), 3) if len(b) else None)
    m.to_csv(W / f'{a.out}_series.tsv', sep='\t', index=False)
