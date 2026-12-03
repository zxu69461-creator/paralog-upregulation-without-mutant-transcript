"""Mac: pilot timing, cost extrapolation and candidate validation samples.
Usage: 13_pilot_report.py --in work/reads/pilot/q1 work/reads/pilot/q2 work/reads/pilot/q3 [--cap-full 30e6]"""
import argparse, glob, json
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; W = ROOT / 'work' / 'reads'
ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='dirs', nargs='+', required=True); a = ap.parse_args()
R = []; jobs = []
for d in a.dirs:
    d = Path(d); m = json.load(open(d / 'colab_manifest.json')); s = json.load(open(d / 'out' / 'summary.json'))
    jobs.append(dict(dir=d.name, session=m['session'], done=s['done'], samples=s['samples'], failed=len(s['failed']), job_minutes=s['minutes'], elapsed_s=m.get('elapsed_s')))
    for f in glob.glob(str(d / 'out' / 'res' / '*.json')):
        r = json.load(open(f)); r['job'] = d.name; R.append(r)
J = pd.DataFrame(jobs); print(J.to_string(index=False))
T = pd.DataFrame([dict(job=r['job'], gsm=r['gsm'], gse=r['gse'], layout=r['layout'], reads=r['reads'], bases=r['bases'], dl=r['sec']['download'], wait=r['sec']['wait'], scan=r['sec']['decode_filter'], align=r['sec']['align'], total=r['sec']['total'],
                       mb=None, capped=any(q['capped'] for q in r['runs']), src='|'.join(q['src'] for q in r['runs']), rflags='|'.join(r['flags'])) for r in R])
ri = pd.read_csv(W / 'map' / 'out' / 'runinfo.tsv', sep='\t')
g = ri.groupby('gsm').agg(spots=('spots', 'sum'), allbases=('bases', 'sum'), mb=('size_MB', 'sum'))
T = T.drop(columns='mb').join(g, on='gsm')
print('samples', len(T), '| source', T.src.value_counts().to_dict(), '| flags', T[T.rflags != ''].rflags.value_counts().to_dict())
for k in ('dl', 'wait', 'scan', 'align', 'total'): print(f'  {k:6s} median {T[k].median():6.1f} s  mean {T[k].mean():6.1f} s')
rate = J.assign(b=J.dir.map(T.groupby('job').bases.sum()))
rate['Mb_per_s_of_job'] = rate.b / (rate.job_minutes * 60) / 1e6
rate['Mb_per_s_after_setup'] = rate.b / ((rate.job_minutes - 3.0) * 60) / 1e6
print(rate[['dir', 'b', 'job_minutes', 'Mb_per_s_of_job', 'Mb_per_s_after_setup']].round(1).to_string(index=False))
agg = rate.b.sum() / (rate.job_minutes.sum() * 60)
print('aggregate bases per second per VM (setup included):', round(agg / 1e6, 1), 'Mb/s')
all_ri = ri.groupby('gsm').agg(spots=('spots', 'sum'), bases=('bases', 'sum'))
for cap in (15e6, 20e6, 25e6, 30e6, 1e12):
    used = (all_ri.bases * np.minimum(1, cap / all_ri.spots)).sum(); h = used / agg / 3600
    print(f'  full run at cap {cap / 1e6:>7.0f} M spots: {used / 1e12:5.1f} Tbases -> {h:5.1f} VM-hours, {h * 0.26:5.1f} units, {h / 5:4.1f} h on 5 VMs; samples cut {(all_ri.spots > cap).mean():.2f}')
# candidates for the full-versus-subsample comparison: whole series, every sample cut, few samples
smp = pd.read_csv(W / 'samples.tsv', sep='\t')
x = T.assign(ratio=T.spots / (T.reads / np.where(T.layout == 'PAIRED', 2, 1)))
s = x.groupby('gse').agg(n=('gsm', 'size'), min_ratio=('ratio', 'min'), full_mb=('mb', 'sum'), capped=('capped', 'sum'))
s['n_all'] = smp.groupby('gse').size().reindex(s.index)
print('series where every pilot sample was cut (spots/taken):'); print(s[(s.capped == s.n) & (s.n == s.n_all)].sort_values('n').to_string())
T.to_csv(W / 'pilot' / 'pilot_timing.tsv', sep='\t', index=False)
