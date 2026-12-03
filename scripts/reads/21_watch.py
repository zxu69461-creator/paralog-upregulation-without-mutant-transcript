"""Mac: exit (and so notify) when the full-run driver needs attention: a new failure line in the log, at least --done batches finished,
no log activity for --stall minutes, or (checked every 30 minutes on both accounts, twice in a row) a tadCf machine whose batch is not
running or starting. Usage: 21_watch.py --done N --from-line K [--stall 90]"""
import argparse, json, re, subprocess, sys, time
from pathlib import Path
F = Path(__file__).resolve().parents[2] / 'work' / 'reads' / 'full'
ap = argparse.ArgumentParser(); ap.add_argument('--done', type=int, required=True); ap.add_argument('--from-line', type=int, default=0); ap.add_argument('--stall', type=float, default=90); ap.add_argument('--miss', type=int, default=3, help='alarm when this many batches ended with samples missing'); a = ap.parse_args()
BAD = re.compile(r"could not start|interrupted|budget reached|check failed|driver finished|Traceback")   # only end states: single retries recover by themselves; batches with missing samples are redone by the cleanup pass, so only a third one raises the alarm (below)
MISS_ALARM = a.miss


def states():
    return json.loads((F / 'driver_state.json').read_text()) if (F / 'driver_state.json').exists() else {}


def orphans():
    r = subprocess.run(['cjob', 'ls'], capture_output=True, text=True, timeout=600)
    live = [(m.group(1), int(m.group(2))) for m in re.finditer(r'^\[(tadCf(\d+))\]', r.stdout, re.M)]
    s = states()
    return {n for n, k in live if not s.get(str(k), '').startswith(('running', 'starting'))}


last_check, seen = 0.0, set()
while True:
    log = F / 'driver.log'; lines = log.read_text().splitlines() if log.exists() else []
    new = [x for x in lines[a.from_line:] if BAD.search(x)]
    s = states(); done = sum(v.startswith('done') for v in s.values())
    quiet = (time.time() - log.stat().st_mtime) / 60 if log.exists() else 0
    miss = sum(v.startswith('missing') for v in s.values())
    why = 'failure lines' if new else f'{miss} batches finished with samples missing' if miss >= MISS_ALARM else f'{done} batches done' if done >= a.done else f'log quiet {quiet:.0f} min' if quiet > a.stall else ''
    if not why and time.time() - last_check > 1800:
        last_check = time.time()
        try:
            o = orphans(); both = o & seen; seen = o
            if both: why = f'machines without a running batch: {sorted(both)}'
        except Exception as e: print('orphan check failed', e, flush=True)
    if why:
        print('watch:', why, '| log lines', len(lines), '| done', done, '| states', {v: sum(x == v for x in s.values()) for v in set(s.values())})
        print('\n'.join((new or lines)[-12:])); sys.exit(0)
    time.sleep(60)
