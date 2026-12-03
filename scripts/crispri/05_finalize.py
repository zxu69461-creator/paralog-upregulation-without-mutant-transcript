#!/usr/bin/env python3
"""Verify each dataset folder against its manifest (checksums after transfer, shapes, dtype, no empty result) and record the
Colab job, script version and compute units in the manifest. Units = VM wall hours (ledger) x 0.26 (high-memory CPU rate)."""
import hashlib, json
from datetime import datetime
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]; W = ROOT / 'work' / 'crispri'
LEDGER = Path('usage_ledger.jsonl')
JOB = {'replogle_k562_essential': 'tadBrn', 'replogle_rpe1_essential': 'tadBrn', 'nadig_hepg2': 'tadBrn', 'nadig_jurkat': 'tadBrn',
       'xatlas_hct116': 'tadBoH', 'xatlas_hek293t': 'tadBoK', 'kolf_ipsc': 'tadBip'}


def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()


led = [json.loads(l) for l in LEDGER.read_text().splitlines() if l.strip()]
led = [x for x in led if x['name'].startswith('tadB') and x['created'] >= '2026-11-30']
fmt = '%Y-%m-%d %H:%M:%S'
# tadBip: the machine was opened for the structure probe (about 20:28) and reused; the ledger only keeps the second start (20:36)
for x in led:
    if x['name'] == 'tadBip': x['created'] = '2026-11-30 20:28:00'
hours = {}; seen = set()
for x in led:
    key = (x['name'], x['created'], x.get('stopped'))
    if key in seen or not x.get('stopped'): continue
    seen.add(key)
    hours[x['name']] = hours.get(x['name'], 0) + (datetime.strptime(x['stopped'], fmt) - datetime.strptime(x['created'], fmt)).total_seconds() / 3600
print('VM hours per job', {k: round(v, 3) for k, v in hours.items()}, 'total h', round(sum(hours.values()), 3), 'units', round(sum(hours.values()) * 0.26, 3))

for d in sorted(p.parent for p in W.glob('*/manifest.json')):
    name = d.name; man = json.loads((d / 'manifest.json').read_text())
    for f, o in man['outputs'].items():
        assert (d / f).stat().st_size == o['bytes'] and md5(d / f) == o['md5'], (name, f, 'checksum or size differs from manifest')
    E = np.load(d / 'effect_f16.npy', mmap_mode='r'); rows = pd.read_csv(d / 'rows.tsv', sep='\t'); genes = pd.read_csv(d / 'genes.tsv', sep='\t')
    assert E.dtype == np.float16 and list(E.shape) == man['shape'] == [len(rows), len(genes)] and E.shape[0] > 1000 and E.shape[1] > 5000, (name, E.shape)
    assert genes.ensembl_gene.is_unique, (name, 'duplicate genes')
    assert int(rows.primary.sum()) == man['primary_perturbations'] > 0
    need = ['perturbation_id', 'target_symbol', 'target_ensembl', 'modality', 'cell_type', 'n_cells', 'on_target_effect']
    assert all(c in rows.columns for c in need), name
    bad_rows = int(np.isnan(np.asarray(E, dtype=np.float32)).all(axis=1).sum())
    assert bad_rows == 0, (name, 'rows without any value', bad_rows)
    job = JOB.get(name)
    if job:
        cm = json.loads((W / '_fetch' / job / 'colab_manifest.json').read_text())
        man['colab'] = dict(job=job, account='acct1', hardware='high-memory CPU', script=Path(cm['script']).name, script_sha256=cm['script_sha256'], exit_code=cm['exit_code'],
                            job_seconds=cm['elapsed_s'], vm_hours_for_job=round(hours.get(job, float('nan')), 3), units_for_job_estimate=round(hours.get(job, float('nan')) * 0.26, 3),
                            shared_with=[n for n, j in JOB.items() if j == job and n != name], drive_copy=f'gdrive2:ResearchData/colab_out/{job}', fetch_record=f'work/crispri/_fetch/{job}/')
        assert cm['exit_code'] == 0, (name, 'job did not exit 0')
    (d / 'manifest.json').write_text(json.dumps(man, indent=1, default=str))
    print('ok', name, man['shape'], 'primary', man['primary_perturbations'], 'calibration', man.get('calibration', {}).get('random_gene_top5_share'))
