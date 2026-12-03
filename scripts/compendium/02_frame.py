"""Candidate frame and series text.
Frame: ARCHS4 mouse bulk RNA-seq series (single-cell probability < 0.5, library strategy RNA-Seq) with at least two samples whose
title / characteristics / source mention a knockout-type genotype (knockout, KO, -/-, null, deficient, cKO, flox, Cre) and at least
two that mention a control-type genotype (wild type, WT, +/+, control, littermate, Cre-negative). Deliberately broad: the reader
decides the design; the rule only keeps the reading volume finite.
Pilot (development set): 300 frame series drawn at random (seed 20261112); never used in confirmation.
Series text: GEO SOFT header of each series (title, summary, overall design, PubMed ids), fetched from GEO.
Usage: 02_frame.py [--fetch pilot|all] [--workers 4]"""
import argparse, json, random, re, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
import duckdb, pandas as pd
from rdata.proj import Project
ap = argparse.ArgumentParser(); ap.add_argument('--fetch', default='pilot'); ap.add_argument('--workers', type=int, default=4); a = ap.parse_args()
P = Project(__file__); OUT = P.root / 'work' / 'geo'; OUT.mkdir(parents=True, exist_ok=True)
SEED, N_PILOT = 20261112, 300
KO = r'knock[- ]?out|\bko\b|-/-|−/−|\bnull\b|deficien|\bcko\b|flox|fl/fl|f/f\b|\bcre\b|cre[+-]|mutant|\bdko\b'
WT = r'wild[- ]?type|\bwt\b|\+/\+|control|littermate|cre[- ]negative|cre-'


def soft(gse):
    f = OUT / f'{gse}.txt'
    if f.exists() and f.stat().st_size > 200: return 'cached'
    url = f'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={gse}&targ=self&form=text&view=brief'
    for k in range(4):
        r = subprocess.run(['ncurl', '-s', '--max-time', '60', url], capture_output=True, text=True)
        if r.returncode == 0 and r.stdout.startswith('^SERIES'):
            f.write_text(r.stdout); return 'ok'
        time.sleep(3 * (k + 1))
    return 'failed'


with P.run(__file__, params={'seed': SEED, 'n_pilot': N_PILOT}) as run:
    c = duckdb.connect(str(P.db), read_only=True)
    s = c.execute("select a4_index, geo_accession, gse, title, characteristics_ch1, source_name_ch1, submission_date from a4_samples where singlecellprobability < 0.5 and upper(library_strategy) = 'RNA-SEQ'").df(); c.close()
    txt = (s.title.fillna('') + ' | ' + s.characteristics_ch1.fillna('') + ' | ' + s.source_name_ch1.fillna('')).str.lower()
    s['ko_like'] = txt.str.contains(KO); s['wt_like'] = txt.str.contains(WT)
    g = s.groupby('gse').agg(n=('a4_index', 'size'), n_ko=('ko_like', 'sum'), n_wt=('wt_like', 'sum'), year=('submission_date', lambda x: x.iloc[0][-4:])).reset_index()
    fr = g[(g.n_ko >= 2) & (g.n_wt >= 2) & (g.n <= 200)].copy()
    pilot = set(random.Random(SEED).sample(sorted(fr.gse), N_PILOT)); fr['set'] = fr.gse.map(lambda x: 'pilot' if x in pilot else 'conf')
    todo = sorted(pilot) if a.fetch == 'pilot' else sorted(fr.gse)
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex: st = list(ex.map(soft, todo))
    print('fetched', len(todo), {k: st.count(k) for k in set(st)}, round(time.time() - t0), 's')
    run.table('frame_series', fr, note='Candidate frame: bulk mouse RNA-seq series with >=2 knockout-type and >=2 control-type sample descriptions (rule, broad); set = pilot (300, seed 20261112) / conf')
    print('frame series', len(fr), '| samples', int(fr.n.sum()), '| pilot', len(pilot))
P.manifest()
