"""Mac: second-pass plan after the main run.
 1. samples whose normaliser reads are skewed over chromosomes (a position-sorted file cut by `take`): reprocessed with ALL their spots;
 2. samples of finished batches that returned no result (missing_<k>.tsv): processed again with the original cap.
Usage: 04_cleanup_plan.py --qc work/reads/sample_qc.tsv --first-part 1001 --batch-seconds 2500 --rate 125e6
Writes work/reads/plan/cleanup_runs.tsv (parts numbered from --first-part, so the driver state does not collide with the main run)."""
import argparse, glob
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; W = ROOT / 'work' / 'reads'
ap = argparse.ArgumentParser(); ap.add_argument('--qc', required=True); ap.add_argument('--first-part', type=int, default=1001); ap.add_argument('--batch-seconds', type=float, default=2500.0); ap.add_argument('--rate', type=float, default=125e6); a = ap.parse_args()
q = pd.read_csv(a.qc, sep='\t'); skew = set(q[q.qc_flag.fillna('').str.contains('chrom_skew') & q.capped].gsm)
plans = pd.concat([pd.read_csv(W / 'plan' / f'{n}_runs.tsv', sep='\t') for n in ('pilot', 'full')], ignore_index=True)
miss = [pd.read_csv(f, sep='\t') for f in glob.glob(str(W / 'full' / 'missing_*.tsv'))]
missing = set(pd.concat(miss).gsm) if miss else set()
missing -= set(q.gsm)          # processed in the meantime
a_ = plans[plans.gsm.isin(skew)].copy(); a_['take'] = a_.spots; a_['why'] = 'chrom_skew_full_depth'
b_ = plans[plans.gsm.isin(missing - skew)].copy(); b_['why'] = 'missing'
m = pd.concat([a_, b_], ignore_index=True)
print('samples with chromosome skew', len(skew), '| missing', len(missing), '| rows', len(m))
if len(m):
    ri = pd.read_csv(W / 'map' / 'out' / 'runinfo.tsv', sep='\t').set_index('Run')
    sec = (ri.loc[m.run, 'bases'].to_numpy() * m['take'].to_numpy() / m.spots.to_numpy() / a.rate)
    per = pd.Series(sec, index=m.gse).groupby(level=0).sum() + 3 * m.groupby('gse').gsm.nunique()
    part, k, acc = {}, a.first_part, 0.0
    for g, s in per.sort_values(ascending=False).items():
        if acc > 0 and acc + s > a.batch_seconds: k += 1; acc = 0.0
        acc += s; part[g] = k
    m['part'] = m.gse.map(part)
    m.sort_values(['part', 'gse', 'gsm']).to_csv(W / 'plan' / 'cleanup_runs.tsv', sep='\t', index=False)
    print('batches', m.part.nunique(), 'estimated hours', round(per.sum() / 3600, 2))
