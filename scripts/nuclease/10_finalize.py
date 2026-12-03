"""Finalize one nuclease dataset into the output contract (notes/week1_plan.md) and run the calibration check (notes/nuclease.md 1.7).
usage: python3 10_finalize.py <fetch_dir (cjob fetch)> <dataset_name> <source_json>
(a multi-dataset job writes out/<dataset_name>/; a single-dataset job writes out/)
Copies effect_f16.npy / rows.tsv / genes.tsv (md5 checked against the job manifest) to work/nuclease/<dataset_name>/ and
writes manifest.json. Only unrelated target-gene combinations are ever counted here; no target -> own-paralog statistic."""
import sys, json, shutil, hashlib, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from lib.pairs import load_human_paralogs                                   # read-only reuse of the project's paralog rules
sys.path.insert(0, str(Path(__file__).parent))
from recentre import recentre

fetch, name, src = Path(sys.argv[1]), sys.argv[2], json.loads(Path(sys.argv[3]).read_text())
out = ROOT / 'work' / 'nuclease' / name; out.mkdir(parents=True, exist_ok=True)
jdir = fetch / 'out' / name if (fetch / 'out' / name).is_dir() else fetch / 'out'
md5 = lambda p: hashlib.md5(p.read_bytes()).hexdigest()
job = json.loads((jdir / 'manifest_job.json').read_text()); colab = json.loads((fetch / 'colab_manifest.json').read_text())
assert colab.get('exit_code') == 0, 'job did not exit cleanly'
for f in ['effect_f16.npy', 'rows.tsv', 'genes.tsv']:
    shutil.copy2(jdir / f, out / f); assert md5(out / f) == job['outputs'][f]['md5'], f'{f}: md5 differs from the job manifest'
E = np.load(out / 'effect_f16.npy').astype(np.float32); rows = pd.read_csv(out / 'rows.tsv', sep='\t', keep_default_na=True); genes = pd.read_csv(out / 'genes.tsv', sep='\t')
assert E.shape == (len(rows), len(genes)) and np.isfinite(E).all() and len(rows) and len(genes), 'matrix and tables disagree or empty'
assert genes.ensembl_gene.is_unique and rows.perturbation_id.is_unique
genes['expressed'] = genes.mean_umi_ctrl >= 0.05                          # bulk series are already filtered on CPM
genes.to_csv(out / 'genes.tsv', sep='\t', index=False)
par, _, _ = load_human_paralogs(ROOT / 'raw' / 'ensembl_paralogs_jun2026')
assert len(par) > 10000, 'paralog table unexpectedly small'

def percentiles(M):
    r = np.argsort(np.argsort(M, axis=1, kind='stable'), axis=1, kind='stable')
    return r / (M.shape[1] - 1)

# reference rows for the per-gene null (notes 1.9): targeting rows plus rows of cells that carry a cutting control; rows of
# the non-cutting reference (non-targeting, uncut, or intergenic guides in a CRISPRi arm) are left out; per condition
ref_classes = {'targeting', 'cutting_nonexpressed', 'cutting_control'} | ({'intergenic_control'} if src['modality'] == 'nuclease' else set())
ref_mask = rows.control_class.isin(ref_classes).values
cond = rows['condition'].astype(str).values if 'condition' in rows else np.array(['all'] * len(rows))
ref_per_cond = {str(c): int(ref_mask[cond == c].sum()) for c in np.unique(cond)}
has2 = min(ref_per_cond.values()) >= 20
fallback = {}
if has2:
    E2 = np.empty(E.shape, dtype=np.float32)
    for c in np.unique(cond):
        m = np.where(cond == c)[0]; rec = {}; E2[m] = recentre(E[m], ref_mask[m], report=rec); fallback[str(c)] = rec
    E2 = E2.astype(np.float16); np.save(out / 'effect_cutref_f16.npy', E2); E2 = E2.astype(np.float32)
    assert np.isfinite(E2).all() and np.abs(E2).max() < 6e4, 'recentred matrix not finite'

def calibrate(E, cols, label):
    g = genes.iloc[cols].reset_index(drop=True); P = percentiles(E[:, cols]); top = P > 0.95; bot = P < 0.05
    tgt = rows.target_ensembl.fillna('').values
    self_mask = np.array([[t == x for x in g.ensembl_gene] for t in tgt])
    res = dict(universe=label, genes=int(len(g)))
    cls = {c: (rows.control_class == c).values for c in sorted(rows.control_class.unique())}
    rng = np.random.default_rng(20261130)
    rnd = rng.choice(len(g), min(2000, len(g)), replace=False)
    dec = pd.qcut(g.mean_umi_ctrl.rank(method='first'), 10, labels=False).values
    # paralog genes of this dataset's targets (identity >= 50, other chromosome), each counted only in unrelated rows
    targets = {t for t, c in zip(tgt, rows.control_class) if t and c == 'targeting'}
    pg = sorted(set(par[(par.g.isin(targets)) & (par.pid_max >= 50)].pg) & set(g.ensembl_gene))
    rel = {}
    for a, b in zip(par.g, par.pg): rel.setdefault(b, set()).add(a)
    gi = {e: j for j, e in enumerate(g.ensembl_gene)}
    pj = np.array([gi[e] for e in pg], dtype=int)
    unrel = np.array([[(t != e) and (t not in rel.get(e, set())) for e in pg] for t in tgt]) if len(pg) else np.zeros((len(tgt), 0), bool)
    for c, m in cls.items():
        if not m.any(): continue
        idx = np.where(m)[0]; ok = ~self_mask[idx]
        d = dict(rows=int(m.sum()))
        d['random_genes_top5'] = float(top[np.ix_(idx, rnd)][ok[:, rnd]].mean()); d['random_genes_bottom5'] = float(bot[np.ix_(idx, rnd)][ok[:, rnd]].mean())
        d['by_expression_decile_top5'] = [round(float(top[np.ix_(idx, np.where(dec == k)[0])][ok[:, dec == k]].mean()), 4) for k in range(10)]
        d['by_expression_decile_bottom5'] = [round(float(bot[np.ix_(idx, np.where(dec == k)[0])][ok[:, dec == k]].mean()), 4) for k in range(10)]
        if len(pg):
            u = unrel[idx]; d['paralog_genes'] = len(pg)
            d['paralog_null_top5'] = float(top[np.ix_(idx, pj)][u].mean()); d['paralog_null_bottom5'] = float(bot[np.ix_(idx, pj)][u].mean())
            d['paralog_null_pairs'] = int(u.sum())
        res[c] = d
    share = top[cls['targeting']].mean(0)                                    # per-gene share across targeting rows: gene-specific offsets
    res['per_gene_top5_share_quantiles'] = {q: float(np.quantile(share, float(q))) for q in ['0.01', '0.1', '0.5', '0.9', '0.99']}
    res['genes_in_top5_in_over_20pct_of_rows'] = float((share > 0.20).mean())
    res['mean_effect_by_gene_abs_median'] = float(np.median(np.abs(E[cls['targeting']][:, cols].mean(0))))
    res['row_effect_sd_median'] = float(np.median(E[cls['targeting']][:, cols].std(1)))
    return res

def all_universes(M):
    r = [calibrate(M, np.arange(len(genes)), 'all columns')]
    if 'in_replogle_k562' in genes: r.append(calibrate(M, np.where(genes.in_replogle_k562.values)[0], 'restricted to Replogle K562 gwps genes'))
    if genes.expressed.sum() < len(genes): r.append(calibrate(M, np.where(genes.expressed.values)[0], 'restricted to expressed genes (mean control UMI >= 0.05)'))
    return r
cal = all_universes(E); cal2 = all_universes(E2) if has2 else []
ok = all(0.04 <= c['targeting']['random_genes_top5'] <= 0.06 for c in cal + cal2)
flat = lambda cs: bool(cs) and bool(all(0.04 <= v <= 0.06 for c in cs for v in c['targeting']['by_expression_decile_top5']))
tg = rows[rows.control_class == 'targeting']
lo_hi = lambda cs: ([min(min(c['targeting']['by_expression_decile_top5']) for c in cs[:1]), max(max(c['targeting']['by_expression_decile_top5']) for c in cs[:1])] if cs else None)
man = dict(dataset=name, source=src, effect_definition=src['effect_definition'], created=time.strftime('%F %T %Z'), shape=list(E.shape),
           decile_top5_range_all_columns=dict(effect=lo_hi(cal), effect_cutref=lo_hi(cal2)),
           n_rows=int(len(rows)), n_targeting=int(len(tg)), n_genes=int(len(genes)),
           files={f: dict(bytes=(out / f).stat().st_size, md5=md5(out / f)) for f in ['effect_f16.npy', 'rows.tsv', 'genes.tsv'] + (['effect_cutref_f16.npy'] if has2 else [])},
           effect_cutref_reference_rows_per_condition=ref_per_cond, effect_cutref_written=bool(has2), effect_cutref_zero_spread_genes=fallback,
           n_genes_expressed=int(genes.expressed.sum()),
           effect_cutref_definition='(effect - gene median) / (1.4826 * gene MAD), median and MAD over all rows other than non-targeting rows, separately per condition (scripts/nuclease/recentre.py; notes 1.9)',
           every_expression_decile_within_4_to_6pct=dict(effect=flat(cal), effect_cutref=flat(cal2)),
           raw_files=job['files'], processing=dict(script=job['job'], params=job.get('params'), qc=job['qc'], versions=job.get('versions'), started=job['started'], finished=job['finished']),
           calibration=cal, calibration_cutref=cal2, calibration_pass_random_genes_4_to_6pct=bool(ok),
           colab=dict(session=colab.get('session'), account=colab.get('account'), vm=colab.get('vm'), started=colab.get('started'), finished=colab.get('finished'),
                      script_sha256=colab.get('script_sha256'), exit_code=colab.get('exit_code'), units=src.get('colab_units')))
(out / 'manifest.json').write_text(json.dumps(man, indent=1))
for tag, cs in [('effect', cal), ('effect_cutref', cal2)]:
  print('#####', tag, 'all deciles in 4-6%:', flat(cs))
  for c in cs:
    print('==', c['universe'], 'genes', c['genes'])
    for k in sorted(rows.control_class.unique()):
        if k in c: print(k, json.dumps(c[k]))
    print('per-gene top5 share quantiles', c['per_gene_top5_share_quantiles'], '>20%:', round(c['genes_in_top5_in_over_20pct_of_rows'], 4))
print('reference rows per condition', ref_per_cond, 'cutref written', has2)
print('pass', ok, '->', out)
