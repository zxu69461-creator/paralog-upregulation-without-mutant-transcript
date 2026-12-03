"""Series reader (Claude Code CLI headless, Haiku): for each frame series, from the GEO series text and the ARCHS4 sample descriptions,
decide whether it is a knockout-vs-control experiment, which gene was knocked out, how the allele was made, and which samples form the
knockout and control groups of each contrast. The reader sees no expression data.
Output: work/reader/<tag>.jsonl (one line per series) + <tag>.errors.jsonl; resumable; stops after a lost login or 12 failures in a row.
Usage: 03_reader.py --tag haiku_p1_pilot --set pilot [--model claude-haiku-5-5] [--workers 4] [--limit N]"""
import argparse, json, re, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import duckdb
ap = argparse.ArgumentParser(); ap.add_argument('--tag', required=True); ap.add_argument('--set', default='pilot'); ap.add_argument('--model', default='claude-haiku-5-5')
ap.add_argument('--workers', type=int, default=4); ap.add_argument('--limit', type=int, default=0); a = ap.parse_args()
ROOT = Path('data/knockout_compendium'); OUT = ROOT / 'work' / 'reader'; OUT.mkdir(parents=True, exist_ok=True)
STOP = threading.Event(); FAILS = [0]
SYSTEM = """You read the GEO record of a mouse RNA-seq series and its sample descriptions. You decide whether it compares mice (or tissues / primary cells taken from mice) that carry a loss-of-function allele of a gene with control mice, and you describe the groups. Reply with JSON only, no prose:
{"design": "knockout_vs_control" | "other",
 "why_other": <null, or a few words: e.g. "cell line", "no knockout", "overexpression / transgene", "drug or diet only", "knock-in point mutation", "single genotype", "groups unclear">,
 "target_genes": [<official mouse gene symbol(s) of the gene(s) whose loss defines the knockout group; two or more only for a double knockout>],
 "allele_text": <the allele as written in the record (e.g. "Il10tm1Cgn", "Trem2 KO (Jackson 027197)", "CRISPR-generated 7-bp deletion"), or null>,
 "allele_method": "ES-cell gene targeting" | "CRISPR/Cas9 or other nuclease" | "gene trap" | "consortium allele (KOMP, EUCOMM, IMPC, Velocigene)" | "not stated",
 "conditional": <true if any contrast uses a Cre/loxP or other recombinase-produced loss, false if all are germline (constitutive) alleles>,
 "cre": <the Cre or recombinase line if conditional, else null>,
 "background": <the strain background as written (e.g. "C57BL/6J", "mixed 129 x B6", "backcrossed 10 generations to C57BL/6"), or null>,
 "contrasts": [{"label": <short label>, "tissue": <tissue or cell type>, "condition": <treatment / time / diet shared by both groups, or "baseline">,
   "loss": "germline" | "conditional", "knockout": [<GSM ids of knockout samples>], "control": [<GSM ids of control samples>],
   "control_genotype": "wild-type" | "heterozygous" | "floxed, no Cre" | "Cre only" | "floxed, no inducer" | "other"}],
 "primary": <index (from 0) of the contrast that best isolates the knockout: untreated or baseline condition first, then the largest groups>,
 "confident": <true | false>}
Rules. A contrast compares groups that differ only in the knocked-out gene (same tissue, condition, age, sex when stated); list every such contrast present. Use only GSM ids from the sample list. Use the official MGI symbol (e.g. "Il10" not "IL-10"). A heterozygote is not a knockout group. If several genes are knocked out in different groups, report the contrast for each single gene as separate contrasts and list all genes in target_genes. If the record does not let you assign samples to groups, set design to "other" with why_other "groups unclear"."""


def prompt(gse, con):
    t = (ROOT / 'work' / 'geo' / f'{gse}.txt').read_text(errors='replace'); keep = []
    for l in t.splitlines():
        if re.match(r'!Series_(title|summary|overall_design|pubmed_id|type) ', l): keep.append(l[1:])
    rows = con.execute("select geo_accession, title, characteristics_ch1, source_name_ch1 from a4_samples where gse = ? order by geo_accession", [gse]).fetchall()
    samples = '\n'.join(f'{g} | {ti} | {re.sub(chr(9), " ", ch or "")[:300]} | {so}' for g, ti, ch, so in rows)
    return f"Series {gse}\n" + '\n'.join(keep)[:6000] + f"\n\nSamples (GSM | title | characteristics | source):\n{samples[:14000]}"


def call(p):
    r = subprocess.run(['claude', '-p', '--model', a.model, '--system-prompt', SYSTEM, '--tools', '', '--strict-mcp-config', '--setting-sources', '',
                        '--disable-slash-commands', '--no-session-persistence', '--output-format', 'json'], input=p, capture_output=True, text=True, timeout=900)
    line = next((l for l in reversed(r.stdout.splitlines()) if l.startswith('{')), None)
    if line is None: raise RuntimeError((r.stderr or r.stdout)[:300])
    d = json.loads(line)
    if d.get('is_error') or r.returncode != 0: raise RuntimeError(f"{d.get('terminal_reason')}: {str(d.get('result'))[:260]}")
    txt = re.sub(r'^```(?:json)?\s*|\s*```$', '', (d.get('result') or '').strip()); m = re.search(r'\{.*\}', txt, re.S)
    return json.loads(m.group(0)), d


def read(gse):
    if STOP.is_set(): return {'gse': gse, 'stopped': True}
    for k_ in range(90):                                   # another script may hold the write lock for a while: wait, up to 15 min
        try: con = duckdb.connect(str(ROOT / 'db' / 'flankko.duckdb'), read_only=True); break
        except duckdb.IOException: time.sleep(10)
    else: return {'gse': gse, 'error': 'input: database locked for 15 min'}
    try: p = prompt(gse, con)
    except Exception as e: return {'gse': gse, 'error': f'input: {type(e).__name__}: {str(e)[:200]}'}
    finally: con.close()
    t0 = time.time(); err = ''
    for attempt in range(4):
        try:
            out, d = call(p); u = d.get('usage', {}); FAILS[0] = 0
            return {'gse': gse, 'reading': out, 'prompt_chars': len(p), 'seconds': round(time.time() - t0, 1),
                    'in': u.get('input_tokens', 0) + u.get('cache_creation_input_tokens', 0) + u.get('cache_read_input_tokens', 0), 'out': u.get('output_tokens', 0)}
        except Exception as e:
            err = f'{type(e).__name__}: {str(e)[:300]}'
            if re.search(r'(?i)authenticat|oauth|not logged in|login', err): STOP.set(); break
            time.sleep(20 * (attempt + 1) if re.search(r'(?i)rate|limit|overload|429|529', err) else 3)
    FAILS[0] += 1
    if FAILS[0] >= 12: STOP.set()
    return {'gse': gse, 'error': err}


con = duckdb.connect(str(ROOT / 'db' / 'flankko.duckdb'), read_only=True)
todo = [r[0] for r in con.execute('select gse from frame_series where "set" = ? order by gse', [a.set]).fetchall()]; con.close()
out, errf = OUT / f'{a.tag}.jsonl', OUT / f'{a.tag}.errors.jsonl'
done = {json.loads(l)['gse'] for l in open(out)} if out.exists() else set()
todo = [g for g in todo if g not in done and (ROOT / 'work' / 'geo' / f'{g}.txt').exists()]
if a.limit: todo = todo[:a.limit]
print(f'{a.tag}: {len(done)} done, {len(todo)} to do', flush=True); t0 = time.time(); k = 0
with ThreadPoolExecutor(a.workers) as ex, open(out, 'a') as fo, open(errf, 'a') as fe:
    for r in ex.map(read, todo):
        if r.get('stopped'): continue
        (fe if 'error' in r else fo).write(json.dumps(r, ensure_ascii=False) + '\n'); fo.flush(); fe.flush(); k += 1
        if k % 25 == 0: print(k, r['gse'], f'{(time.time() - t0) / k:.1f} s/series', flush=True)
if STOP.is_set(): print('STOPPED: login lost or 12 series in a row failed; see the errors file, then re-run the same command', flush=True)
rows = [json.loads(l) for l in open(out)]
from collections import Counter
print(f"{a.tag}: series {len(rows)}; design {dict(Counter(r['reading'].get('design') for r in rows))}; tokens in {sum(r['in'] for r in rows)} out {sum(r['out'] for r in rows)}")
