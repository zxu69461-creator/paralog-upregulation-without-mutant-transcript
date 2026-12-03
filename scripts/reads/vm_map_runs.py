"""Colab (any CPU): GSM -> SRA runs through NCBI E-utilities (no API key, <= 3 requests/s).
Input:  $IN_DIR/gsm.tsv (gse, gsm).   Output: $OUT_DIR/runinfo.tsv (one row per run, with gsm), $OUT_DIR/gsm_missing.tsv, $OUT_DIR/map_log.txt
A run is assigned to a GSM when the runinfo SampleName or LibraryName is that GSM, or when the single-GSM query returned it."""
import io, os, sys, time, urllib.parse, subprocess
import pandas as pd
IN, OUT = os.environ['IN_DIR'], os.environ['OUT_DIR']
BASE = 'https://eutils.ncbi.nlm.nih.gov/entrez/eutils'
COLS = ['Run', 'spots', 'bases', 'spots_with_mates', 'avgLength', 'size_MB', 'download_path', 'Experiment', 'LibraryName', 'LibraryStrategy', 'LibrarySelection', 'LibrarySource', 'LibraryLayout', 'Platform', 'Model', 'SampleName', 'BioSample', 'ScientificName', 'Consent']
last = [0.0]
def call(path, data):
    for attempt in range(6):
        wait = 0.4 - (time.time() - last[0])
        if wait > 0: time.sleep(wait)
        last[0] = time.time()
        r = subprocess.run(['curl', '-s', '--max-time', '120', '-X', 'POST', f'{BASE}/{path}', '--data', urllib.parse.urlencode({**data, 'tool': 'tadapt_reads'})], capture_output=True, text=True)
        if r.returncode == 0 and r.stdout.strip() and 'API rate limit exceeded' not in r.stdout and 'Search Backend failed' not in r.stdout:
            return r.stdout
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f'{path} failed: {r.returncode} {r.stdout[:300]} {r.stderr[:200]}')
def runinfo(gsms):
    term = ' OR '.join(f'{g}[All Fields]' for g in gsms)
    x = call('esearch.fcgi', {'db': 'sra', 'term': term, 'usehistory': 'y', 'retmax': 0})
    import re
    cnt = int(re.search(r'<Count>(\d+)</Count>', x).group(1))
    if cnt == 0: return pd.DataFrame(columns=COLS)
    q = re.search(r'<QueryKey>(\d+)</QueryKey>', x).group(1); w = re.search(r'<WebEnv>([^<]+)</WebEnv>', x).group(1)
    parts = []
    for start in range(0, cnt, 500):
        t = call('efetch.fcgi', {'db': 'sra', 'query_key': q, 'WebEnv': w, 'rettype': 'runinfo', 'retmode': 'text', 'retstart': start, 'retmax': 500})
        if not t.startswith('Run,'): raise RuntimeError('runinfo header missing: ' + t[:200])
        d = pd.read_csv(io.StringIO(t), dtype=str)
        d = d[d.Run.notna() & (d.Run != 'Run')]
        parts.append(d)
    d = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=COLS)
    return d.reindex(columns=COLS)
g = pd.read_csv(f'{IN}/gsm.tsv', sep='\t'); want = list(dict.fromkeys(g.gsm)); print('GSM', len(want), flush=True)
found = {}; seen = {}; t0 = time.time(); N = 100
for i in range(0, len(want), N):
    batch = want[i:i + N]; bs = set(batch)
    try: d = runinfo(batch)
    except Exception as e: print('batch failed', i, str(e)[:300], flush=True); continue
    for r in d.to_dict('records'):
        hit = [x for x in (r.get('SampleName'), r.get('LibraryName')) if isinstance(x, str) and x.split('_')[0].split(':')[0] in bs]
        if hit:
            gsm = hit[0].split('_')[0].split(':')[0]; found.setdefault(gsm, {})[r['Run']] = {**r, 'gsm': gsm, 'how': 'batch'}
    if (i // N) % 10 == 0: print(f'batch {i // N + 1}/{(len(want) + N - 1) // N}: matched {len(found)} GSM so far, {round(time.time() - t0)} s', flush=True)
left = [x for x in want if x not in found]
print('single-GSM fallback for', len(left), flush=True)
for j, gsm in enumerate(left):
    try: d = runinfo([gsm])
    except Exception as e: print('fallback failed', gsm, str(e)[:200], flush=True); continue
    for r in d.to_dict('records'): found.setdefault(gsm, {})[r['Run']] = {**r, 'gsm': gsm, 'how': 'single'}
    if j % 100 == 0: print('fallback', j, len(found), flush=True)
rows = [r for v in found.values() for r in v.values()]
if not rows: sys.exit('zero runs found')
out = pd.DataFrame(rows).merge(g.drop_duplicates('gsm'), on='gsm', how='left')
out.to_csv(f'{OUT}/runinfo.tsv', sep='\t', index=False)
miss = g[~g.gsm.isin(found)]; miss.to_csv(f'{OUT}/gsm_missing.tsv', sep='\t', index=False)
print('runs', len(out), 'GSM with runs', out.gsm.nunique(), 'of', len(want), 'missing', len(miss), 'minutes', round((time.time() - t0) / 60, 1), flush=True)
print(out.LibraryStrategy.value_counts().head(10).to_string(), flush=True)
