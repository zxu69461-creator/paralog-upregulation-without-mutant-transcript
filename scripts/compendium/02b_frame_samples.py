"""Every ARCHS4 sample of every frame series (pilot and confirmatory), for the cloud counts job: work/colab_in/frame_samples.tsv
(gse, gsm, a4_index). No per-series cap. Usage: 02b_frame_samples.py"""
import sys
import duckdb
from rdata.proj import Project
P = Project(__file__)
with P.run(__file__, params={'cap': None}) as run:
    c = duckdb.connect(str(P.db), read_only=True)
    d = c.execute("""select s.gse, s.geo_accession gsm, s.a4_index from a4_samples s join (select distinct gse from frame_series) f using (gse)
                     order by s.a4_index""").df(); c.close()
    d = d.drop_duplicates('a4_index'); out = P.root / 'work' / 'colab_in' / 'frame_samples.tsv'; d.to_csv(out, sep='\t', index=False)
    run.output(str(out), note=f'{len(d)} samples of {d.gse.nunique()} frame series') if hasattr(run, 'output') else None
    print(len(d), 'samples', d.gse.nunique(), 'series')
P.manifest()
