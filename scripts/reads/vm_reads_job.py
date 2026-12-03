"""Colab (high-memory CPU) job, tadapt lane C: coverage of each knockout target's canonical-transcript exons from deposited RNA-seq reads.

Per sample (GSM): SRA file(s) from the AWS open-data bucket (fallback: ENA FASTQ) -> fasterq-dump --fasta-unsorted --stdout, the first
`take` spots of each run (all spots when take >= spots) -> kpanel (exact 27-mer filter for the series' target gene; same pass counts reads
on 4,000 genes without paralogues = library-size normaliser) -> HISAT2 (GRCm39) on the filtered reads only -> per target exon the number of
uniquely aligned reads with >= 10 aligned bases (or the whole exon if shorter), spliced junctions over the gene, normaliser counts.
No paralogue gene is counted anywhere in this job.

Inputs in $IN_DIR: plan.tsv, genes.tsv, exons_ref.tsv, kpanel.c, hisat2_grcm39/ (Drive), tadapt_reads_ref/ (Drive; built here if absent).
Outputs in $OUT_DIR: res/<gsm>.json, norm/<gsm>.npy, ref/ (when built), summary.json.
Usage: vm_reads_job.py --part K [--plan plan.tsv] [--workers 2] [--dl 3] [--resume colab_out/NAME]"""
import argparse, glob, gzip, hashlib, json, os, shutil, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, required=True); ap.add_argument('--plan', default='plan.tsv'); ap.add_argument('--workers', type=int, default=2)
ap.add_argument('--dl', type=int, default=3); ap.add_argument('--resume', default=''); ap.add_argument('--threads', type=int, default=4); ap.add_argument('--hs-threads', type=int, default=3)
ap.add_argument('--norm-every', type=int, default=1, help='kpanel -m: count normaliser reads on every M-th spot only'); a = ap.parse_args()
IN, OUT = os.environ['IN_DIR'], os.environ['OUT_DIR']
B = '/content/rd'; os.makedirs(B, exist_ok=True)
for d in ('res', 'norm', 'cov'): os.makedirs(f'{OUT}/{d}', exist_ok=True)
HITS = f'{B}/hits_sam'; os.makedirs(HITS, exist_ok=True)
t0 = time.time()
sh = lambda c: subprocess.run(c, shell=True, capture_output=True, text=True, executable='/bin/bash')
def must(c, what):
    r = sh(c)
    if r.returncode != 0: raise RuntimeError(f'{what} (rc {r.returncode}): {r.stderr[-800:]}')
    return r
def find(name):
    for root, _, files in os.walk(IN):
        if name in files: return os.path.join(root, name)
    sys.exit(f'{name} not found under {IN}')
say = lambda *x: print(*x, flush=True)

# ---------------------------------------------------------------- tools
for i in range(1, 7):          # archive.ubuntu.com now and then refuses a connection (batch 73, 2026-12-01): retry before giving up
    r = sh('apt-get -qq install -y aria2 pigz >/dev/null')
    if r.returncode == 0: break
    say('apt attempt', i, 'failed:', r.stderr[-200:].strip())
    if i == 6: raise RuntimeError(f'apt (rc {r.returncode}): {r.stderr[-800:]}')
    time.sleep(60); sh('apt-get -qq update >/dev/null')
E = '/content/mm/envs/g/bin'
if not os.path.exists(f'{E}/hisat2') or not os.path.exists(f'{E}/fasterq-dump'):
    if not os.path.exists('/content/bin/micromamba'): must('curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C /content bin/micromamba', 'micromamba')
    must('/content/bin/micromamba create -y -q -r /content/mm -n g -c conda-forge -c bioconda hisat2 sra-tools', 'conda tools')
KP = '/content/kpanel'
must(f'gcc -O3 -march=native -pthread -o {KP} {find("kpanel.c")}', 'compile kpanel')
versions = {k: sh(c).stdout.strip().splitlines()[0] if sh(c).stdout.strip() else '' for k, c in (('hisat2', f'{E}/hisat2 --version'), ('sra-tools', f'{E}/fasterq-dump --version | grep -v "^$"'))}
say('tools', versions, round((time.time() - t0) / 60, 1), 'min')

# ---------------------------------------------------------------- inputs and references
plan = pd.read_csv(find(a.plan), sep='\t'); plan = plan[plan.part == a.part]
if not len(plan): sys.exit('empty plan for this part')
genes = pd.read_csv(find('genes.tsv'), sep='\t', dtype={'chr': str})
ex = pd.read_csv(find('exons_ref.tsv'), sep='\t', dtype={'chr': str})
NT, NN = int((genes.set == 'T').sum()), int((genes.set == 'N').sum())
REF = None
tars = glob.glob(f'{IN}/**/tadapt_reads_ref.tar', recursive=True)          # one file reads from the Drive far faster than 640 small ones
if tars:
    must(f'tar -xf {tars[0]} -C {B}', 'reference tar'); REF = f'{B}/tadapt_reads_ref'
for root, _, files in os.walk(IN):
    if 'norm.fa' in files and 'ref_manifest.json' in files: REF = root
if REF is None:
    REF = f'{OUT}/ref'; os.makedirs(f'{REF}/T', exist_ok=True)
    base = 'https://ftp.ensembl.org/pub/release-116/fasta/mus_musculus/dna'; fn = 'Mus_musculus.GRCm39.dna.primary_assembly.fa.gz'
    must(f'aria2c -x 16 -s 16 -q --allow-overwrite=true -d {B} -o {fn} {base}/{fn}', 'genome download')
    must(f'curl -s --max-time 120 -o {B}/CHECKSUMS {base}/CHECKSUMS', 'CHECKSUMS')
    want = [l.split() for l in open(f'{B}/CHECKSUMS') if l.rstrip().endswith(fn)]
    got = sh(f'sum {B}/{fn}').stdout.split()
    if not want or [int(want[0][0]), int(want[0][1])] != [int(got[0]), int(got[1])]: sys.exit(f'genome checksum mismatch: {want} vs {got}')
    say('genome downloaded and checked', round((time.time() - t0) / 60, 1), 'min')
    keep = {str(i) for i in range(1, 20)} | {'X', 'Y', 'MT'}; seqs = {}; cur = None; buf = []
    with gzip.open(f'{B}/{fn}', 'rt') as fh:
        for l in fh:
            if l[0] == '>':
                if cur in keep: seqs[cur] = ''.join(buf)
                cur = l[1:].split()[0]; buf = []
            elif cur in keep: buf.append(l.rstrip())
    if cur in keep: seqs[cur] = ''.join(buf)
    assert set(seqs) == keep, sorted(keep - set(seqs))
    spliced = lambda x: ''.join(seqs[c][s - 1:e] for c, s, e in zip(x.chr, x.start, x.end))
    ss = []
    for (st, i), x in ex.groupby(['set', 'idx']):
        x = x.sort_values('start')
        if st == 'T':
            with open(f'{REF}/T/{i}.fa', 'w') as f:
                f.write(f'>T{i} {x.gene.iloc[0]} spliced\n{spliced(x)}\n')
                for r in x.itertuples(): f.write(f'>T{i} exon{r.rank} {r.exon}\n{seqs[r.chr][max(0, r.start - 31):r.end + 30]}\n')
            strand = '+' if x.strand.iloc[0] == 1 else '-'
            ss += [(x.chr.iloc[0], int(x.end.iloc[j - 1]) - 1, int(x.start.iloc[j]) - 1, strand) for j in range(1, len(x)) if x.start.iloc[j] - x.end.iloc[j - 1] > 1]
    with open(f'{REF}/norm.fa', 'w') as f:
        for i, x in ex[ex.set == 'N'].groupby('idx'):
            f.write(f'>N{i} {x.gene.iloc[0]}\n{spliced(x.sort_values("start"))}\n')
    with open(f'{REF}/splicesites.txt', 'w') as f:
        for r in sorted(set(ss)): f.write('\t'.join(map(str, r)) + '\n')
    del seqs
    man = {'genome_url': f'{base}/{fn}', 'genome_sum': got[:2], 'exons_ref_md5': hashlib.md5(open(find('exons_ref.tsv'), 'rb').read()).hexdigest(), 'targets': NT, 'normalisers': NN, 'built': time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}
    json.dump(man, open(f'{REF}/ref_manifest.json', 'w'), indent=1)
    if os.environ.get('RCLONE_CONFIG'):
        r = sh(f"rclone --config {os.environ['RCLONE_CONFIG']} copy {REF} {os.environ['DRIVE_ROOT']}/colab_stage/tadapt_reads_ref --transfers 8 --checkers 8")
        say('reference staged to Drive, rc', r.returncode, r.stderr[-200:].strip())
    say('references built', man, round((time.time() - t0) / 60, 1), 'min')
else:
    man = json.load(open(f'{REF}/ref_manifest.json'))
    if man['exons_ref_md5'] != hashlib.md5(open(find('exons_ref.tsv'), 'rb').read()).hexdigest(): sys.exit('staged reference was built from another exon table')
    say('staged reference', man)
assert len(glob.glob(f'{REF}/T/*.fa')) == NT
idx_files = sorted(glob.glob(f'{IN}/**/grcm39.1.ht2', recursive=True))
if not idx_files: sys.exit('HISAT2 index not found under IN_DIR')
IDXDIR = os.path.dirname(idx_files[0]); IDX = f'{IDXDIR}/grcm39'
bad = []
for l in open(f'{IDXDIR}/manifest.txt'):
    p = l.split()
    if len(p) == 3 and p[1].endswith('.ht2'):
        h = hashlib.md5()
        with open(f'{IDXDIR}/{p[1]}', 'rb') as fh:
            for blk in iter(lambda: fh.read(1 << 22), b''): h.update(blk)
        if h.hexdigest() != p[0] or os.path.getsize(f'{IDXDIR}/{p[1]}') != int(p[2]): bad.append(p[1])
if bad: sys.exit(f'index files fail the manifest check: {bad}')
say('HISAT2 index verified', round((time.time() - t0) / 60, 1), 'min')
if a.resume and os.environ.get('RCLONE_CONFIG'):
    for sub in ('res', 'norm', 'cov'):
        r = sh(f"rclone --config {os.environ['RCLONE_CONFIG']} copy {os.environ['DRIVE_ROOT']}/{a.resume}/{sub} {OUT}/{sub} --transfers 8 --checkers 8")
        say('resume', sub, 'rc', r.returncode, len(os.listdir(f'{OUT}/{sub}')), 'files')
TX = {int(i): x.sort_values('rank') for i, x in ex[ex.set == 'T'].groupby('idx')}
# Drive mirror of the result files, made by the job itself with few transfers: several machines write the same Drive account, and the
# total number of parallel uploads must stay at or below 16 (cjob's own --drive-out uses 4 per machine).
MIRROR = os.environ.get('MIRROR_TO', ''); MIRROR_T = int(os.environ.get('MIRROR_TRANSFERS', '2')); mirror_stop = threading.Event()
def mirror():
    if not (MIRROR and os.environ.get('RCLONE_CONFIG')): return
    r = sh(f"rclone --config {os.environ['RCLONE_CONFIG']} copy {OUT} {os.environ['DRIVE_ROOT']}/{MIRROR} --include '/res/*.json' --include '/norm/*.npy' --include '/cov/*.npz' --transfers {MIRROR_T} --checkers 4 -q")
    if r.returncode != 0: say('mirror failed', r.returncode, r.stderr[-300:].strip())
def mirror_loop():
    while not mirror_stop.wait(300): mirror()
mirror_thread = threading.Thread(target=mirror_loop, daemon=True); mirror_thread.start()


# ---------------------------------------------------------------- download
def fetch_sra(run, w):
    r = sh(f'aria2c -x 16 -s 16 --file-allocation=none -q -d {w} -o {run}.sra https://sra-pub-run-odp.s3.amazonaws.com/sra/{run}/{run}')
    return f'{w}/{run}.sra' if r.returncode == 0 and os.path.getsize(f'{w}/{run}.sra') > 0 else None


def fetch_ena(run, w, take, spots):
    """ENA FASTQ -> FASTA of the first `take` spots (whole files are MD5-checked when every spot is needed)."""
    r = sh(f'curl -s --max-time 120 "https://www.ebi.ac.uk/ena/portal/api/filereport?accession={run}&result=read_run&fields=fastq_ftp,fastq_md5"')
    rows = [l.split('\t') for l in r.stdout.strip().splitlines()]
    if r.returncode != 0 or len(rows) < 2 or 'fastq_ftp' not in rows[0]: return None
    h = {k: i for i, k in enumerate(rows[0])}; urls = [u for u in rows[1][h['fastq_ftp']].split(';') if u]; md5 = rows[1][h['fastq_md5']].split(';')
    pr = list(zip(urls, md5)); m1 = [x for x in pr if x[0].endswith('_1.fastq.gz')]; m2 = [x for x in pr if x[0].endswith('_2.fastq.gz')]
    use = [m1[0], m2[0]] if m1 and m2 else pr[:1]
    if not use: return None
    out = f'{w}/{run}.ena.fa'; open(out, 'w').close()
    awk = "awk 'NR%4==1{print \">\" substr($1,2)} NR%4==2{print}'"
    for u, m in use:
        if take >= spots:
            f = f'{w}/{u.rsplit("/", 1)[1]}'
            if sh(f'aria2c -x 8 -s 8 -q -d {w} -o {os.path.basename(f)} https://{u}').returncode != 0 or sh(f'md5sum {f}').stdout.split()[:1] != [m]: return None
            if sh(f'set -o pipefail; pigz -dc -p 4 {f} | {awk} >> {out}').returncode != 0: return None
            os.remove(f)
        else:
            sh(f'curl -s --max-time 3600 https://{u} | pigz -dc 2>/dev/null | head -n {4 * take} | {awk} >> {out}')
    n = int(sh(f'wc -l < {out}').stdout.strip() or 0)
    return (out, n // 2) if n else None


def download(sample, rows):
    w = f'{B}/{sample}'; shutil.rmtree(w, ignore_errors=True); os.makedirs(w); t = time.time(); got = []
    for r in rows.itertuples():
        f = fetch_sra(r.run, w); src = 'sra'
        if f is None:
            e = fetch_ena(r.run, w, int(r.take), int(r.spots)); src = 'ena'
            f = e
        got.append((r.run, src, f))
    return w, got, time.time() - t


# ---------------------------------------------------------------- alignment parsing
def parse_sam(proc, tidx, keep=None):
    """Counts per exon, spliced junctions and per-base depth over the target's canonical exons (concatenated in genomic order).
    `keep`: file object receiving the SAM lines of reads that fall within 10 kb of the gene (evidence for later allele checks)."""
    x = TX[tidx]; chrom = x.chr.iloc[0]
    exons = [(int(r.start) - 1, int(r.end), r.exon) for r in x.sort_values('start').itertuples()]
    g0, g1 = exons[0][0], max(e for _, e, _ in exons)
    cu = {e: 0 for _, _, e in exons}; cm = {e: 0 for _, _, e in exons}; junc = {}; gene_u = 0; nu = nm = 0
    off = [0]
    for es, ee, _ in exons: off.append(off[-1] + ee - es)
    du = np.zeros(off[-1] + 1, np.int64); dm = np.zeros(off[-1] + 1, np.int64)          # difference arrays
    for line in proc.stdout:
        if line[0] == '@': continue
        f = line.split('\t', 11)
        flag = int(f[1])
        if flag & 0x904: continue                       # unmapped, secondary, supplementary
        tags = f[11] if len(f) > 11 else ''
        uniq = '\tNH:i:1\t' in '\t' + tags.rstrip('\n') + '\t'
        if uniq: nu += 1
        else: nm += 1
        if f[2] != chrom: continue
        pos = int(f[3]) - 1; num = 0; blocks = []; cur = pos; bs = pos; gaps = []
        for ch in f[5]:
            if ch.isdigit(): num = num * 10 + ord(ch) - 48; continue
            if ch in 'M=XD': cur += num
            elif ch == 'N':
                blocks.append((bs, cur)); gaps.append((cur, cur + num)); cur += num; bs = cur
            num = 0
        blocks.append((bs, cur))
        if blocks[-1][1] <= g0 - 10000 or pos >= g1 + 10000: continue
        if keep is not None: keep.write(line)
        if uniq:
            for gs, ge in gaps: junc[(gs, ge)] = junc.get((gs, ge), 0) + 1
            if pos < g1 and cur > g0: gene_u += 1
        d = cu if uniq else cm; da = du if uniq else dm
        for k, (es, ee, name) in enumerate(exons):
            if es >= cur: break
            if ee <= pos: continue
            ov = 0
            for p, q in blocks:
                lo, hi = max(p, es), min(q, ee)
                if hi > lo: ov += hi - lo; da[off[k] + lo - es] += 1; da[off[k] + hi - es] -= 1
            if ov >= min(10, ee - es): d[name] += 1
    cov = (np.cumsum(du[:-1]).astype(np.uint32), np.cumsum(dm[:-1]).astype(np.uint32))
    return {'exon_unique': cu, 'exon_multi': cm, 'junctions': [[chrom, s + 1, e, n] for (s, e), n in sorted(junc.items()) if n >= 1], 'gene_unique_reads': gene_u, 'hits_unique': nu, 'hits_multi': nm}, cov


# ---------------------------------------------------------------- one sample
def process(sample, rows, fut, sem):
    t1 = time.time(); w = f'{B}/{sample}'
    try:
        w, got, sec_dl = fut.result(); t_wait = time.time() - t1
        r0 = rows.iloc[0]; tidx = int(r0.tidx); hits = f'{w}/hits.fa'; open(hits, 'w').close()
        norm = np.zeros(NN, dtype=np.int64); runinfo = []; sec_scan = 0; flags = []
        for (run, src, f), r in zip(got, rows.itertuples()):
            if f is None: raise RuntimeError(f'download failed for {run} (SRA bucket and ENA)')
            per_spot = (r.spots + r.spots_with_mates) / r.spots
            capped = r.take < r.spots; expect = int(round(per_spot * min(r.take, r.spots)))
            t2 = time.time(); cnt = f'{w}/{run}.counts'
            kp = f'{KP} -t {REF}/T/{tidx}.fa -n {REF}/norm.fa -o {hits} -c {cnt} -p {sample} -j {a.threads} -m {a.norm_every} 2> {w}/{run}.kp.log'
            if src == 'sra':
                dec = f'{E}/fasterq-dump --threads {a.threads} --fasta-unsorted --stdout -t {w}/tmp {f} 2> {w}/{run}.fqd.log'
                if capped: res = sh(f'{dec} | head -n {2 * expect} | {kp}')          # no pipefail: head closes the pipe on purpose
                else: res = sh(f'set -o pipefail; {dec} | {kp}')
                os.remove(f)
            else:
                path, nreads = f; expect = nreads
                res = sh(f'set -o pipefail; cat {path} | {kp}'); os.remove(path)
            if res.returncode != 0: raise RuntimeError(f'decode+filter {run}: rc {res.returncode} {res.stderr[-300:]} {open(f"{w}/{run}.kp.log").read()[-300:]} {open(f"{w}/{run}.fqd.log").read()[-300:] if src == "sra" else ""}')
            meta = {}
            for l in open(cnt):
                k, v = l.split()
                if k.startswith('#'): meta[k[1:]] = int(v)
                else: norm[int(k)] += int(v)
            sec_scan += time.time() - t2
            if meta['reads'] == 0: raise RuntimeError(f'zero reads decoded for {run}')
            if capped and meta['reads'] < 0.999 * expect: raise RuntimeError(f'{run}: {meta["reads"]} reads, {expect} expected (decode cut short)')
            if not capped and src == 'sra' and abs(meta['reads'] / expect - 1) > 0.02: flags.append(f'reads_vs_expected_{meta["reads"] / expect:.3f}')
            runinfo.append(dict(run=run, src=src, spots=int(r.spots), take=int(min(r.take, r.spots)), capped=bool(capped), expected_reads=expect, **meta))
        t3 = time.time()
        nhit = sum(x['target_hits'] for x in runinfo)
        if nhit:
            p = subprocess.Popen(f'{E}/hisat2 --mm -p {a.hs_threads} -f --no-unal -x {IDX} --known-splicesite-infile {REF}/splicesites.txt -U {hits} 2> {w}/hisat2.log', shell=True, stdout=subprocess.PIPE, text=True)
            with gzip.open(f'{HITS}/{sample}.sam.gz', 'wt', compresslevel=4) as keep: parsed, cov = parse_sam(p, tidx, keep)
            if p.wait() != 0: raise RuntimeError(f'hisat2: {open(f"{w}/hisat2.log").read()[-400:]}')
            parsed['hisat2_summary'] = open(f'{w}/hisat2.log').read().strip().splitlines()[-1]
        else:
            x = TX[tidx]; parsed = {'exon_unique': {e: 0 for e in x.exon}, 'exon_multi': {e: 0 for e in x.exon}, 'junctions': [], 'gene_unique_reads': 0, 'hits_unique': 0, 'hits_multi': 0, 'hisat2_summary': ''}
            n_bp = int((x.end - x.start + 1).sum()); cov = (np.zeros(n_bp, np.uint32), np.zeros(n_bp, np.uint32))
        t4 = time.time()
        np.savez_compressed(f'{OUT}/cov/{sample}.npz', unique=cov[0], multi=cov[1])
        np.save(f'{OUT}/norm/{sample}.npy', norm.astype(np.uint32))
        rec = dict(gsm=sample, gse=r0.gse, sym=r0.sym, tidx=tidx, group=r0['group'], layout=r0.layout, runs=runinfo, reads=sum(x['reads'] for x in runinfo), bases=sum(x['bases'] for x in runinfo),
                   target_hits=nhit, norm_reads=int(norm.sum()), norm_every=a.norm_every, flags=flags, sec=dict(download=round(sec_dl, 1), wait=round(t_wait, 1), decode_filter=round(sec_scan, 1), align=round(t4 - t3, 1), total=round(t4 - t1, 1)), **parsed)
        json.dump(rec, open(f'{OUT}/res/{sample}.json.part', 'w')); os.replace(f'{OUT}/res/{sample}.json.part', f'{OUT}/res/{sample}.json')
        say(f'{r0.gse} {sample} {r0.sym} reads {rec["reads"] / 1e6:.1f}M hits {nhit} uniq {parsed["hits_unique"]} gene {parsed["gene_unique_reads"]} norm {rec["norm_reads"]} | dl {sec_dl:.0f} wait {t_wait:.0f} scan {sec_scan:.0f} align {t4 - t3:.0f} s | {[x["src"] for x in runinfo]}')
        return True
    except Exception as e:
        say(f'FAILED {sample}: {str(e)[:900]}')
        open(f'{OUT}/res/{sample}.error', 'w').write(str(e)[:2000])
        return False
    finally:
        shutil.rmtree(w, ignore_errors=True); sem.release()


samples = list(dict.fromkeys(plan.gsm))
todo = [s for s in samples if not os.path.exists(f'{OUT}/res/{s}.json')]
say('samples', len(samples), 'to do', len(todo), 'free disk GiB', round(shutil.disk_usage(B).free / 2**30))
groups = {s: plan[plan.gsm == s].reset_index(drop=True) for s in todo}


def run_all(names, workers, dl):
    sem = threading.Semaphore(workers + dl + 1); ok = 0
    with ThreadPoolExecutor(dl) as dpool, ThreadPoolExecutor(workers) as cpool:
        futs = []
        for s in names:
            sem.acquire()
            while shutil.disk_usage(B).free < 60 * 2**30: time.sleep(20)
            d = dpool.submit(download, s, groups[s])
            futs.append(cpool.submit(process, s, groups[s], d, sem))
        for f in futs: ok += bool(f.result())
    return ok


ok = run_all(todo, a.workers, a.dl)
failed = [s for s in todo if not os.path.exists(f'{OUT}/res/{s}.json')]
if failed:
    say('retrying', len(failed), 'failed samples once')
    for s in failed:
        if os.path.exists(f'{OUT}/res/{s}.error'): os.remove(f'{OUT}/res/{s}.error')
    run_all(failed, 1, 1)
done = sum(os.path.exists(f'{OUT}/res/{s}.json') for s in samples)
mirror_stop.set(); mirror_thread.join(); mirror()          # final pass before the upload below, so a machine never uploads two things at once
# target-gene alignments (evidence for later allele-level checks) go to the Drive only, not back to the Mac
if os.environ.get('RCLONE_CONFIG') and glob.glob(f'{HITS}/*.sam.gz'):
    name = os.environ.get('HITS_NAME') or time.strftime('batch_%Y%m%d_%H%M%S')
    must(f'tar -cf {B}/{name}.tar -C {HITS} .', 'tar hits')
    r = sh(f"rclone --config {os.environ['RCLONE_CONFIG']} copyto {B}/{name}.tar {os.environ['DRIVE_ROOT']}/colab_stage/tadapt_reads_hits/{name}.tar")
    say('target alignments to Drive', name, os.path.getsize(f'{B}/{name}.tar') // 10**6, 'MB rc', r.returncode, r.stderr[-200:].strip())
json.dump(dict(part=a.part, samples=len(samples), done=done, failed=[s for s in samples if not os.path.exists(f'{OUT}/res/{s}.json')], minutes=round((time.time() - t0) / 60, 1), versions=versions, ref=man), open(f'{OUT}/summary.json', 'w'), indent=1)
say('done', done, 'of', len(samples), round((time.time() - t0) / 60, 1), 'min')
if done == 0: sys.exit('zero samples processed')
