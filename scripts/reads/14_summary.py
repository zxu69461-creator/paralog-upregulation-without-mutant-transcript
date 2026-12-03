"""Mac: numbers for the report, from work/reads/series_transcript_status.tsv (final classification) and the sample QC table."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; W = ROOT / 'work' / 'reads'
pre = sys.argv[1] if len(sys.argv) > 1 else ''          # file prefix of a trial classification, e.g. trial_
s = pd.read_csv(W / f'{pre}series_transcript_status.tsv', sep='\t'); q = pd.read_csv(W / f'{pre}sample_qc.tsv', sep='\t')
todo = pd.read_csv(W / 'series_todo.tsv', sep='\t')
assert s.gse.is_unique and (pre or len(s) == len(todo))
order = ['no_transcript', 'exon_loss', 'intact', 'reduced', 'not_assessable']
def tab(by):
    t = pd.crosstab(s[by], s.read_class); t = t.reindex(columns=[c for c in order if c in t.columns]); t['n'] = t.sum(axis=1); return t
print('== read class (series)'); print(s.read_class.value_counts().reindex(order).to_string())
print('== read class (distinct target genes; a gene may be in several classes across series)'); print(s.groupby('read_class').sym.nunique().reindex(order).to_string())
print('== by text-rule class'); print(tab('series_class').to_string())
print('== by loss type'); print(tab('loss').to_string())
print('== text class x loss'); print(pd.crosstab([s.series_class, s.loss], s.read_class).reindex(columns=order).fillna(0).astype(int).to_string())
a = s[s.read_class != 'not_assessable']
ptc = a[a.series_class == 'ptc_transcript']; nt = a[a.series_class == 'no_target_transcript']
print('== validation labels among assessable series')
for name, d in (('ptc_transcript', ptc), ('no_target_transcript', nt)):
    for loss in ('germline', 'conditional', None):
        e = d if loss is None else d[d.loss == loss]
        if len(e): print(f'  {name:22s} {loss or "all":12s} n={len(e):4d} no_transcript {int((e.read_class == "no_transcript").sum()):4d} ({(e.read_class == "no_transcript").mean():.1%}) | transcript present {int((e.read_class != "no_transcript").sum())}')
print('== not_assessable reasons (flags)'); na = s[s.read_class == 'not_assessable']
for key in ('no_samples_processed', 'too_few_samples', 'few_normaliser_genes', 'low_coverage', 'samples_failed_qc'):
    print(f'  {key:24s} {int(na["flags"].fillna("").str.contains(key).sum())}')
print('  total', len(na))
print('== evidence among exon_loss'); print(s[s.read_class == 'exon_loss'].evidence.value_counts().to_string())
print('== samples: processed', len(q), '| failing QC', int(q.qc_flag.fillna('').str.contains('chrom_skew|few_norm|no_size').sum()), '| chrom_skew', int(q.qc_flag.fillna('').str.contains('chrom_skew').sum()), '| ENA fallback', int(q.src.fillna('').str.contains('ena').sum()), '| capped', int(q.capped.sum()))
print('reads used total (G)', round(q.reads.sum() / 1e9, 1), '| bases (T)', round(q.bases.sum() / 1e12, 2))
res = s.groupby('sym').read_class.agg(lambda x: set(x))
print('== target genes with >=1 series read as no_transcript:', int(res.map(lambda v: 'no_transcript' in v).sum()), '| with no_transcript and no transcript-present series:', int(res.map(lambda v: 'no_transcript' in v and not (v & {'exon_loss', 'intact', 'reduced'})).sum()))
