"""Mac: pick series and write the run plan for the VM job.
  03_plan.py pilot  --cap 30e6 --parts 2           30 series, stratified by series_class (seed 20261130)
  03_plan.py list   --series FILE --name NAME --cap C --parts K                any series list (one GSE per line)
  03_plan.py full   --cap C --batch-seconds 2700 --rate 150e6                  every series, in priority order, packed into batches
Output: work/reads/plan/<name>_runs.tsv (one row per run; `take` = spots to decode, split over the runs of a sample in proportion to their size)
        work/reads/plan/<name>_series.tsv
Priority of the full run: series_class in (no_target_transcript, not_linked, mixed, unclassified) first, germline before conditional,
higher best_identity first (ties by GSE); then the remaining classes in the same order. A batch holds whole series."""
import argparse, math
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; W = ROOT / 'work' / 'reads'; PL = W / 'plan'; PL.mkdir(parents=True, exist_ok=True)
SEED = 20261130
ALLOC = {'no_target_transcript': 10, 'ptc_transcript': 10, 'not_linked': 4, 'mixed': 2, 'unclassified': 2, 'trap_reporter': 1, 'knockin_other': 1}
ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['pilot', 'list', 'full']); ap.add_argument('--cap', type=float, default=30e6); ap.add_argument('--parts', type=int, default=1)
ap.add_argument('--series'); ap.add_argument('--name'); ap.add_argument('--exclude-done', nargs='*', default=[], help='sample tables of finished batches: their GSMs are skipped')
ap.add_argument('--batch-seconds', type=float, default=2700.0); ap.add_argument('--rate', type=float, default=150e6, help='assumed bases decoded and filtered per second per VM'); a = ap.parse_args()
todo = pd.read_csv(W / 'series_todo.tsv', sep='\t'); smp = pd.read_csv(W / 'samples.tsv', sep='\t')
ri = pd.read_csv(W / 'map' / 'out' / 'runinfo.tsv', sep='\t', dtype=str)
for c in ('spots', 'bases', 'size_MB', 'spots_with_mates', 'avgLength'): ri[c] = pd.to_numeric(ri[c], errors='coerce').fillna(0)
genes = pd.read_csv(W / 'ref' / 'genes.tsv', sep='\t'); tidx = dict(zip(genes[genes.set == 'T'].sym, genes[genes.set == 'T'].idx))
if a.mode == 'pilot':
    rng = np.random.default_rng(SEED); pick = []
    for cls, n in ALLOC.items():
        z = todo[todo.series_class == cls].sort_values('gse'); assert len(z) >= n, cls
        pick += list(z.gse.to_numpy()[np.sort(rng.choice(len(z), n, replace=False))])
    name = 'pilot'
elif a.mode == 'full':
    first = ['no_target_transcript', 'not_linked', 'mixed', 'unclassified']
    z = todo.assign(tier=(~todo.series_class.isin(first)).astype(int), lossrank=(todo.loss != 'germline').astype(int))
    z = z.sort_values(['tier', 'lossrank', 'best_identity', 'gse'], ascending=[True, True, False, True])
    pick = list(z.gse); name = a.name or 'full'
else:
    pick = [x.strip() for x in open(a.series) if x.strip()]; name = a.name
sel = todo.set_index('gse').loc[pick].reset_index()
sel.to_csv(PL / f'{name}_series.tsv', sep='\t', index=False)
s = smp[smp.gse.isin(pick)].merge(sel[['gse', 'ensembl_gene']], on='gse')
s['tidx'] = s.sym.map(tidx); assert s.tidx.notna().all()
done = set()
for f in a.exclude_done:
    done |= set(pd.read_csv(f, sep='\t').gsm)
s = s[~s.gsm.isin(done)]
m = s.merge(ri[['gsm', 'Run', 'spots', 'spots_with_mates', 'LibraryLayout', 'size_MB', 'avgLength']], on='gsm', how='left')
nomap = m[m.Run.isna()]; m = m[m.Run.notna() & (m.spots > 0)].copy()
tot = m.groupby('gsm').spots.transform('sum')
m['take'] = np.where(tot <= a.cap, m.spots, np.ceil(a.cap * m.spots / tot)).astype(int)
m = m.rename(columns={'Run': 'run', 'LibraryLayout': 'layout', 'size_MB': 'size_mb', 'avgLength': 'avg_len'})
m['spots'] = m.spots.astype(int); m['spots_with_mates'] = m.spots_with_mates.astype(int)
ser_rank = {g: i for i, g in enumerate(pick)}
# estimated seconds per sample: bases decoded and filtered at --rate, plus a per-sample overhead (alignment, files)
m['bases_used'] = m['take'] * ri.set_index('Run').loc[m.run, 'bases'].to_numpy() / m.spots
w = m.groupby('gsm').bases_used.sum() / a.rate + 3.0
if a.mode == 'full':          # greedy fill in priority order; a series is never split over two batches
    sw = m.drop_duplicates('gsm').set_index('gsm').gse
    ser_sec = w.groupby(sw).sum()
    part_of_series = {}; k = 1; acc = 0.0; load = []
    for g in pick:
        if g not in ser_sec.index: continue
        if acc > 0 and acc + ser_sec[g] > a.batch_seconds: load.append(acc); k += 1; acc = 0.0
        acc += ser_sec[g]; part_of_series[g] = k
    load.append(acc); m['part'] = m.gse.map(part_of_series)
else:                          # balance parts by estimated seconds; samples stay whole
    load = [0.0] * a.parts; part = {}
    for gsm, c in w.sort_values(ascending=False).items():
        k = int(np.argmin(load)); load[k] += c; part[gsm] = k + 1
    m['part'] = m.gsm.map(part)
# within a part, whole series stay together so that every finished batch is analysable
m['srank'] = m.gse.map(ser_rank); m = m.sort_values(['part', 'srank', 'gsm', 'run']).drop(columns='srank')
m[['gse', 'gsm', 'sym', 'tidx', 'group', 'run', 'spots', 'spots_with_mates', 'layout', 'avg_len', 'size_mb', 'take', 'part']].to_csv(PL / f'{name}_runs.tsv', sep='\t', index=False)
print(name, 'series', len(pick), 'samples', m.gsm.nunique(), 'runs', len(m), 'GSM without a run', nomap.gsm.nunique())
print('spots taken (G)', round(m['take'].sum() / 1e9, 2), 'of', round(m.spots.sum() / 1e9, 2), '| download TB', round(m.size_mb.sum() / 1e6, 3))
print('batches', len(load), 'estimated seconds per batch (min, median, max):', round(min(load)), round(float(np.median(load))), round(max(load)), '| total machine-hours', round(sum(load) / 3600, 1))
print(sel.series_class.value_counts().to_dict())
