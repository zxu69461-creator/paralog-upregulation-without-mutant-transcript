"""CRISPRi atlases processed by lane B: bring the paralog top-5% shares by identity (primary set) into the project database
after recomputing them here from the pair tables, and compute the pair-level recurrence across atlases (post hoc, exploratory;
first reported in notes/results_week1.md section 3)."""
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
import numpy as np, pandas as pd
from rdata.proj import Project

P = Project(__file__)
WB = P.root / 'work' / 'crispri'; R = WB / 'ruler'
ATLAS = {'replogle_k562_gwps': ('Replogle genome-wide', 'K562'), 'replogle_k562_essential': ('Replogle essential', 'K562'),
         'replogle_rpe1_essential': ('Replogle essential', 'RPE1'), 'nadig_hepg2': ('Nadig essential', 'HepG2'),
         'nadig_jurkat': ('Nadig essential', 'Jurkat'), 'xatlas_hct116': ('X-Atlas genome-wide', 'HCT116'),
         'xatlas_hek293t': ('X-Atlas genome-wide', 'HEK293T'), 'kolf_ipsc': ('KOLF2.1J genome-scale', 'iPSC')}
BINS = [(0, 30, '<30'), (30, 50, '30-50'), (50, 70, '50-70'), (70, 101, '>=70'), (50, 101, '>=50')]

with P.run(__file__, params={'primary_set': 'target expressed, residual <= 0.5, >= 10 cells (lane B)', 'hit': 'paralog in the top 5% of any primary row of that target',
                             'recurrence': 'post hoc'}) as run:
    run.input('laneB:ruler_all.tsv', path=str(R / 'ruler_all.tsv'))
    ra = pd.read_csv(R / 'ruler_all.tsv', sep='\t')
    pairs = []; rec_chk = []
    for a, (lib, cell) in ATLAS.items():
        run.input(f'laneB:{a}_pairs', path=str(R / f'{a}_pairs.tsv.gz'))
        for f in ['rows.tsv', 'genes.tsv', 'manifest.json']: run.input(f'laneB:{a}:{f}', path=str(WB / a / f))
        o = pd.read_csv(R / f'{a}_pairs.tsv.gz', sep='\t'); p = o[o.primary.astype(bool)]
        sym = pd.read_csv(WB / a / 'genes.tsv', sep='\t').set_index('ensembl_gene').symbol.to_dict()
        tsym = pd.read_csv(WB / a / 'rows.tsv', sep='\t').dropna(subset=['target_ensembl']).drop_duplicates('target_ensembl').set_index('target_ensembl').target_symbol.to_dict()
        for lo, hi, lab in BINS:                                   # recompute the share here and compare with lane B's table
            x = p[(p.pid_max >= lo) & (p.pid_max < hi)]; mine = float((x.pct > 0.95).mean())
            theirs = float(ra[(ra.dataset == a) & (ra.set == 'primary') & (ra.identity == lab)].top5.iloc[0])
            assert abs(mine - theirs) < 1e-9, (a, lab, mine, theirs); rec_chk.append((a, lab, len(x), mine))
        q = p[p.pid_max >= 50]
        g = q.assign(top=q.pct > 0.95).groupby(['target_ens', 'pg']).agg(pid_max=('pid_max', 'first'), n_rows=('top', 'size'), hit=('top', 'max'),
                                                                     best_pct=('pct', 'max'), null_top5=('null_top5', 'first')).reset_index()
        g['atlas'] = a; g['cell'] = cell; g['target'] = g.target_ens.map(tsym); g['paralog'] = g.pg.map(sym); pairs.append(g)
    pairs = pd.concat(pairs, ignore_index=True)
    grad = ra[ra.set == 'primary'].copy()
    grad['library'] = grad.dataset.map(lambda a: ATLAS[a][0]); grad['cell'] = grad.dataset.map(lambda a: ATLAS[a][1])
    grad['enriched'] = grad.ci_lo > grad.matched_null_top5
    W = pairs.pivot_table(index=['target_ens', 'pg'], columns='atlas', values='hit', aggfunc='max').astype(float)
    rec = []
    for a in ATLAS:
        oth = W.drop(columns=a); meas = oth.notna().sum(1); hits = (oth > 0).sum(1); here = W[a]
        r = here[(hits >= 2) & here.notna()]; n = here[(meas >= 2) & (hits == 0) & here.notna()]
        rec.append(dict(atlas=a, cell=ATLAS[a][1], recurrent_pairs=len(r), recurrent_hit=int((r > 0).sum()), recurrent_share=float((r > 0).mean()),
                        never_pairs=len(n), never_hit=int((n > 0).sum()), never_share=float((n > 0).mean())))
    rec = pd.DataFrame(rec)
    tot = dict(atlas='all atlases (pair-atlas combinations)', cell='', recurrent_pairs=int(rec.recurrent_pairs.sum()), recurrent_hit=int(rec.recurrent_hit.sum()),
               recurrent_share=rec.recurrent_hit.sum() / rec.recurrent_pairs.sum(), never_pairs=int(rec.never_pairs.sum()), never_hit=int(rec.never_hit.sum()),
               never_share=rec.never_hit.sum() / rec.never_pairs.sum())
    rec = pd.concat([rec, pd.DataFrame([tot])], ignore_index=True)
    names = pairs.drop_duplicates(['target_ens', 'pg']).set_index(['target_ens', 'pg'])[['target', 'paralog', 'pid_max']]
    S = pd.DataFrame({'atlases_measured': W.notna().sum(1), 'atlases_hit': (W > 0).sum(1),
                      'hit_in': W.apply(lambda r: ','.join(ATLAS[c][1] if c != 'replogle_k562_essential' else 'K562e' for c in W.columns if r[c] > 0), axis=1)}).join(names).reset_index()
    S = S[S.atlases_measured >= 3].sort_values(['atlases_hit', 'atlases_measured'], ascending=False)
    run.table('crispri_atlas_gradient', grad, note='CRISPRi atlases (lane B, primary set): paralog top-5% share by identity with target-clustered 95% CI and the matched null; shares recomputed by the main session')
    run.table('crispri_atlas_pairs', pairs, note='CRISPRi atlases: target-paralog pairs (identity >= 50%, other chromosomes, primary rows) with hit = paralog in the top 5% of any row of that target')
    run.table('crispri_recurrence', rec, note='post hoc: pairs hit in at least two other atlases versus pairs measured in at least two others and never hit, share hit in the held-out atlas')
    run.table('crispri_recurrent_pairs', S, note='post hoc: pairs measured in at least three CRISPRi atlases with the number of atlases in which the paralog is in the top 5%')
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
    print(grad[grad.identity == '>=70'][['dataset', 'cell', 'n', 'targets', 'top5', 'ci_lo', 'ci_hi', 'matched_null_top5', 'enriched']].round(3).to_string(index=False))
    print('enriched at >=70%:', int(grad[grad.identity == '>=70'].enriched.sum()), 'of', grad.dataset.nunique(), '; at >=50%:', int(grad[grad.identity == '>=50'].enriched.sum()))
    print(rec.round(3).to_string(index=False))
    print(S.atlases_hit.value_counts().sort_index().to_string()); print(S.head(25)[['target', 'paralog', 'pid_max', 'atlases_measured', 'atlases_hit', 'hit_in']].round(1).to_string(index=False))
