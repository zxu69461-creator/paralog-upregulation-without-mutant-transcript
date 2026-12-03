"""Colab benchmark for the decode+filter step (the slow part of vm_reads_job.py). Uses one paired-end run and the staged reference.
Inputs: $IN_DIR/kpanel.c, tadapt_reads_ref/ (Drive).  Usage: vm_bench.py --run SRR... --tidx 0 --spots 15000000"""
import argparse, os, subprocess, sys, time
ap = argparse.ArgumentParser(); ap.add_argument('--run', required=True); ap.add_argument('--tidx', type=int, default=0); ap.add_argument('--spots', type=int, default=15_000_000); a = ap.parse_args()
IN, OUT = os.environ['IN_DIR'], os.environ['OUT_DIR']; B = '/content/bench'; os.makedirs(B, exist_ok=True)
sh = lambda c: subprocess.run(c, shell=True, capture_output=True, text=True, executable='/bin/bash')
def must(c, w):
    r = sh(c)
    if r.returncode != 0: sys.exit(f'{w}: {r.stderr[-500:]}')
    return r
must('apt-get -qq install -y aria2 pigz >/dev/null', 'apt')
E = '/content/mm/envs/g/bin'
must('curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C /content bin/micromamba', 'mm')
must('/content/bin/micromamba create -y -q -r /content/mm -n g -c conda-forge -c bioconda sra-tools', 'tools')
REF = [r for r, _, f in os.walk(IN) if 'norm.fa' in f][0]
SRC = [os.path.join(r, 'kpanel.c') for r, _, f in os.walk(IN) if 'kpanel.c' in f][0]
must(f'gcc -O3 -march=native -pthread -o /content/kpanel {SRC}', 'cc')
t = time.time(); must(f'aria2c -x 16 -s 16 --file-allocation=none -q -d {B} -o r.sra https://sra-pub-run-odp.s3.amazonaws.com/sra/{a.run}/{a.run}', 'dl'); print('download', round(time.time() - t, 1), 's', os.path.getsize(f'{B}/r.sra') / 1e9, 'GB', flush=True)
n = a.spots * 2          # reads (paired)
def T(label, c):
    t = time.time(); r = sh(c); dt = time.time() - t
    cpu = ''
    print(f'{label}: {dt:.1f} s ({n / dt / 1e6:.2f} M reads/s) rc={r.returncode} {r.stderr.strip()[-160:]!r} {r.stdout.strip()[:120]!r}', flush=True)
    open(f'{OUT}/bench.tsv', 'a').write(f'{label}\t{dt:.2f}\t{n / dt / 1e6:.3f}\n')
dec = lambda th: f'{E}/fasterq-dump --threads {th} --fasta-unsorted --stdout -t {B}/tmp {B}/r.sra 2>/dev/null | head -n {2 * n}'
kp = lambda j, s=8, m=1, tag='a': f'/content/kpanel -t {REF}/T/{a.tidx}.fa -n {REF}/norm.fa -o {B}/h_{tag}.fa -c {B}/c_{tag}.tsv -p s -j {j} -s {s} -m {m} 2>/dev/null'
print(sh('nproc; lscpu | grep "Model name"').stdout, flush=True)
T('decode 4t to /dev/null', f'{dec(4)} | wc -l')
T('decode 8t to /dev/null', f'{dec(8)} | wc -l')
T('decode 8t | kpanel 8t s8 m1', f'{dec(8)} | {kp(8, 8, 1, "m1")}')
T('decode 8t | kpanel 8t s8 m4', f'{dec(8)} | {kp(8, 8, 4, "m4")}')
T('decode 8t | kpanel 8t s16 m4', f'{dec(8)} | {kp(8, 16, 4, "s16")}')
T('decode 4t | kpanel 4t s8 m4', f'{dec(4)} | {kp(4, 8, 4, "t4")}')
must(f'{dec(8)} > {B}/reads.fa', 'to file')
T('kpanel 8t s8 m1 from a file', f'cat {B}/reads.fa | {kp(8, 8, 1, "f1")}')
T('kpanel 8t s8 m4 from a file', f'cat {B}/reads.fa | {kp(8, 8, 4, "f4")}')
T('kpanel 4t s8 m4 from a file', f'cat {B}/reads.fa | {kp(4, 8, 4, "f44")}')
os.remove(f'{B}/reads.fa')
for w, th in ((2, 4), (3, 3), (4, 2)):
    cmd = ' & '.join(f'({dec(th)} | {kp(th, 8, 4, f"c{w}_{i}")})' for i in range(w))
    t = time.time(); sh(cmd + ' & wait'); dt = time.time() - t
    print(f'{w} concurrent decode {th}t|kpanel {th}t m4: {dt:.1f} s = aggregate {w * n / dt / 1e6:.2f} M reads/s', flush=True)
    open(f'{OUT}/bench.tsv', 'a').write(f'concurrent{w}x{th}\t{dt:.2f}\t{w * n / dt / 1e6:.3f}\n')
for tag in ('m1', 'm4', 's16', 'f1'):
    print(tag, sh(f'grep "^#" {B}/c_{tag}.tsv | tr "\\n" " "').stdout, flush=True)
