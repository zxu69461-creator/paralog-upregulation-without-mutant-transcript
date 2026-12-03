"""Mac driver for the full run on two Colab accounts: up to --slots1 high-memory VMs on acct1 and --slots2 on acct2, one batch per VM
(fresh VM per batch), batches taken from one queue (a batch is never on two machines).
State: work/reads/full/driver_state.json  {batch: "running@acct1" | "done@acct2" | "missing_<n>@acct1" | "start_failed@acct1"}
Spending: acct2 = start balance - current balance (this lane is its only user); acct1 = hours of this driver's acct1 machines x 0.265
(other work may share that balance), kept in acct1_time.json. No new batch starts once the sum reaches --budget units.
Slot numbers can be changed while running through the files full/slots_acct1 and full/slots_acct2.
A refused allocation puts the batch back at the head of the queue and leaves that account alone for 4 minutes.
Usage: 20_drive_full.py --plan work/reads/plan/full_runs.tsv --start-balance2 199.74 --budget 37 [--slots1 5] [--slots2 3]"""
import argparse, json, re, subprocess, threading, time
from collections import deque
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]; W = ROOT / 'work' / 'reads'; F = W / 'full'; F.mkdir(parents=True, exist_ok=True)
ap = argparse.ArgumentParser(); ap.add_argument('--plan', required=True); ap.add_argument('--start-balance2', type=float, required=True); ap.add_argument('--budget', type=float, required=True)
ap.add_argument('--slots1', type=int, default=5); ap.add_argument('--slots2', type=int, default=3); ap.add_argument('--prefix', default='tadCf'); ap.add_argument('--norm-every', type=int, default=4); ap.add_argument('--workers', type=int, default=2)
ap.add_argument('--batches', default='', help='comma-separated subset (default: all not done)')
RATE = 0.265          # units per hour of one high-memory CPU machine
a = ap.parse_args()
plan = pd.read_csv(a.plan, sep='\t'); batches = sorted(int(x) for x in plan.part.unique())
if a.batches: batches = [int(x) for x in a.batches.split(',')]
STATE = F / 'driver_state.json'; T1 = F / 'acct1_time.json'
lock = threading.RLock()
state = json.loads(STATE.read_text()) if STATE.exists() else {}
state = {k: (v if '@' in v else f'{v}@acct2') for k, v in state.items()}          # states written by the one-account driver
t1 = json.loads(T1.read_text()) if T1.exists() else {}
blocked = {'acct1': 0.0, 'acct2': 0.0}
queue = deque()
def log(*x):
    line = time.strftime('%H:%M:%S ') + ' '.join(map(str, x)); print(line, flush=True)
    with lock: open(F / 'driver.log', 'a').write(line + '\n')
def save(k, v):
    with lock:
        if v is None: state.pop(str(k), None)
        else: state[str(k)] = v
        STATE.write_text(json.dumps(state, indent=1))
def stamp(k, key):
    with lock:
        t1.setdefault(str(k), {}).setdefault('runs', [])
        if key == 'launch': t1[str(k)]['runs'].append([time.time(), None])
        elif t1[str(k)]['runs'] and t1[str(k)]['runs'][-1][1] is None: t1[str(k)]['runs'][-1][1] = time.time()
        T1.write_text(json.dumps(t1))
def spent1():
    with lock: return sum(((e or time.time()) - s) / 3600 * RATE for v in t1.values() for s, e in v.get('runs', []))
def cj(acct, *args, timeout=900):
    r = subprocess.run(['cjob', '--acct', acct, *map(str, args)], capture_output=True, text=True, timeout=timeout, cwd=ROOT)
    return r.returncode, re.sub(r'\[colab\] (A new version|Run .colab update|To silence).*\n', '', r.stdout + r.stderr)
def account_view():
    """One `cjob ls` (no --acct: with it, only that account is listed): balance and live sessions per account."""
    r = subprocess.run(['cjob', 'ls'], capture_output=True, text=True, timeout=600, cwd=ROOT); out = re.sub(r'\[colab\] (A new version|Run .colab update|To silence).*\n', '', r.stdout + r.stderr)
    view = {}
    for acct in ('acct1', 'acct2'):
        m = re.search(rf'== {acct} ==(.*?)(?=== acct|\Z)', out, re.S)
        sec = m.group(1) if m else ''
        b = re.search(r'Current balance:\s*([\d.]+)', sec)
        view[acct] = dict(balance=float(b.group(1)) if b else None, sessions=set(re.findall(r'^\[(tadC\w+)\]', sec, re.M)))
    return view
def results_missing(k, d):
    want = set(plan[plan.part == k].gsm); got = {p.stem for p in (d / 'out' / 'res').glob('*.json')}
    return want - got
def finish(k, acct, name, d):
    if acct == 'acct1': stamp(k, 'release')
    miss = results_missing(k, d)
    if miss:
        plan[(plan.part == k) & plan.gsm.isin(miss)].to_csv(F / f'missing_{k}.tsv', sep='\t', index=False); save(k, f'missing_{len(miss)}@{acct}'); log(name, acct, 'finished with', len(miss), 'samples missing')
    else: save(k, f'done@{acct}'); log(name, acct, 'done')
def run_batch(k, acct, attach):
    name = f'{a.prefix}{k}'; d = F / f'b{k:03d}'
    if d.exists() and (d / 'out' / 'res').exists() and not results_missing(k, d):
        cj(acct, 'stop', name); finish(k, acct, name, d); return
    if attach == 'starting':          # the previous driver died during the launch: attach only if the job is really there
        seen = False
        for _ in range(3):
            try: _, st = cj(acct, 'status', name, timeout=400)
            except subprocess.TimeoutExpired: st = ''
            if f'{name}: running' in st or f'{name}: done' in st: seen = True; break
            time.sleep(60)
        if not seen: log(name, acct, 'launch was interrupted; stopping and launching again'); cj(acct, 'stop', name); attach = ''
    if not attach:
        args = ['start', name, 'scripts/reads/vm_reads_job.py', '--high-mem', '--in', 'scripts/reads/kpanel.c', '--in', 'work/reads/ref/genes.tsv', '--in', 'work/reads/ref/exons_ref.tsv', '--in', a.plan,
                '--drive', 'colab_stage/hisat2_grcm39', '--drive', 'colab_stage/tadapt_reads_ref_tar/tadapt_reads_ref.tar', '--env', f'HITS_NAME={name}', '--env', f'MIRROR_TO=colab_out/{name}', '--env', 'MIRROR_TRANSFERS=2', '--max-hours', '1.6', '--',
                '--part', k, '--plan', Path(a.plan).name, '--norm-every', a.norm_every, '--workers', a.workers]
        save(k, f'starting@{acct}')
        if acct == 'acct1': stamp(k, 'launch')
        started = False
        for attempt in (1, 2, 3):
            try: rc, out = cj(acct, *args)
            except subprocess.TimeoutExpired: rc, out = 1, 'start timed out'
            if rc == 0 or 'already has a running job' in out: started = True; break          # never stop a machine that holds a job
            if 'Allocation refused' in out or 'could not allocate' in out:
                blocked[acct] = time.time() + 240
                if acct == 'acct1': stamp(k, 'release')
                save(k, None); log(name, acct, 'allocation refused; batch back in the queue')
                with lock: queue.appendleft(k)
                return
            time.sleep(30)
            try: _, st = cj(acct, 'status', name, timeout=400)
            except subprocess.TimeoutExpired: st = ''
            if f'{name}: running' in st or f'{name}: done' in st: started = True; break
            log(name, acct, 'start attempt', attempt, 'failed:', out.strip().splitlines()[-1][:200] if out.strip() else '')
            cj(acct, 'stop', name); time.sleep(60 * attempt)
        if not started:
            if acct == 'acct1': stamp(k, 'release')
            save(k, f'start_failed@{acct}'); log(name, acct, 'could not start'); return
        save(k, f'running@{acct}'); log(name, acct, 'running', len(set(plan[plan.part == k].gsm)), 'samples')
    else: log(name, acct, 'attached')
    for attempt in (1, 2, 3):
        try: rc, out = cj(acct, 'wait', name, '--fetch', d, '--stop', '--every', 60, timeout=3 * 3600)
        except subprocess.TimeoutExpired: rc, out = 1, 'wait timed out'
        if d.exists() and (d / 'out' / 'res').exists(): break
        log(name, acct, 'wait/fetch attempt', attempt, 'rc', rc, out.strip().splitlines()[-1][:200] if out.strip() else ''); time.sleep(60)
    if not (d / 'out' / 'res').exists():          # machine gone: take what the Drive mirror holds
        (d / 'out').mkdir(parents=True, exist_ok=True)
        subprocess.run(['rclone', 'copy', f'gdrive2:ResearchData/colab_out/{name}', str(d / 'out'), '--transfers', '8'], capture_output=True)
    cj(acct, 'stop', name)
    finish(k, acct, name, d)

def slots(acct):
    f = F / f'slots_{acct}'
    return int(f.read_text()) if f.exists() else (a.slots1 if acct == 'acct1' else a.slots2)

running = [(int(k), v.split('@')[1], v.split('@')[0]) for k, v in state.items() if v.startswith(('running', 'starting'))]
todo = [k for k in batches if not state.get(str(k), '').startswith('done') and k not in {k_ for k_, _, _ in running}]
queue.extend(todo)
active = {}          # thread -> (batch, account)
for k, acct, how in running:
    t = threading.Thread(target=run_batch, args=(k, acct, how), name=f'{a.prefix}{k}'); t.start(); active[t] = (k, acct)
log('driver start: attached', [f'{k}@{c}' for k, c, _ in running], '| queued', len(queue), '| slots acct1', slots('acct1'), 'acct2', slots('acct2'))
view = None; view_time = 0.0; last_check = 0.0
while queue or active:
    active = {t: v for t, v in active.items() if t.is_alive()}
    if time.time() - view_time > 240:
        try: view = account_view(); view_time = time.time()
        except Exception as e: log('check failed', str(e)[:200]); view_time = time.time()
    b2 = view['acct2']['balance'] if view else None
    spent = (a.start_balance2 - b2 if b2 is not None else 0.0) + spent1()
    if time.time() - last_check > 1800 and view:
        last_check = time.time()
        names = {f'{a.prefix}{k}' for k, _ in active.values()}
        orphan = {c: sorted(x for x in view[c]['sessions'] if x.startswith(a.prefix) and x not in names) for c in view}
        done = sum(v.startswith('done') for v in state.values())
        log(f'check: active {sorted(f"{k}@{c}" for k, c in active.values())} | done {done}/{len(batches)} queued {len(queue)} | balance acct1 {view["acct1"]["balance"]} acct2 {b2} | spent {spent:.2f} (acct1 est {spent1():.2f}) | orphans {orphan}')
    if queue and spent >= a.budget:
        log(f'budget reached: spent {spent:.2f} units; not starting {len(queue)} batches: {list(queue)}'); queue.clear()
    for acct in ('acct1', 'acct2'):
        if not queue: break
        n = sum(c == acct for _, c in active.values())
        if n < slots(acct) and time.time() >= blocked[acct]:
            with lock: k = queue.popleft()
            t = threading.Thread(target=run_batch, args=(k, acct, ''), name=f'{a.prefix}{k}'); t.start(); active[t] = (k, acct); time.sleep(40); break          # one launch per pass, 40 s apart
    time.sleep(15)
try: view = account_view()
except Exception: view = None
log('driver finished; done', sum(v.startswith('done') for v in state.values()), 'of', len(batches), '| view', {c: (v['balance'], sorted(v['sessions'])) for c, v in view.items()} if view else None)
