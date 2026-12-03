"""D3x: same-cell-type paired comparison, nuclease knockout minus CRISPRi knockdown (no mutant transcript), extended with the
lane A nuclease datasets and the lane B CRISPRi atlases. Rules: notes/D_tests_operational_2026-11-30.md, section D3x and its
three additions (commits 567341f, 0e75beb; written before this ran)."""
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
import numpy as np, pandas as pd, duckdb
from rdata.proj import Project
from lib.pairs import load_human_paralogs
from lib.calib import genewise_stats, apply_stats, row_pct

P = Project(__file__)
RAW = P.root / 'raw' / 'ensembl_paralogs_jun2026'; WA = P.root / 'work' / 'nuclease'; WB = P.root / 'work' / 'crispri'
FD = 'data/foundations'
SEED = 20261130; NB = 2000
NUC = {  # dataset -> (cell, grade); grade from the median target residual (<= 0.75 strong), fixed in the rules
    'GSE256096_K562_WT': ('K562', 'strong'), 'Drepanos2026_K562_nuclease': ('K562', 'strong'),
    'GSE271788_CD4T': ('CD4T', 'strong'), 'GSE171677_CD4T': ('CD4T', 'strong'), 'Memento2024_CD4T': ('CD4T', 'weak'),
    'Datlinger2017_Jurkat': ('Jurkat', 'weak'), 'Datlinger2021_Jurkat': ('Jurkat', 'weak'),
    'GSE250558_HEKRAFER': ('HEK', 'weak'), 'Shifrut2018_CD8T': ('CD8T', 'weak'),
    'Drepanos2026_A549_nuclease': ('A549', 'strong')}
WITHIN = {'Drepanos2026_K562_CRISPRi': 'K562', 'Drepanos2026_A549_CRISPRi': 'A549'}        # same-study knockdown arms (S5)
ATLAS = {'K562': 'replogle_k562_gwps', 'HepG2': 'nadig_hepg2', 'Jurkat': 'nadig_jurkat', 'HEK': 'xatlas_hek293t'}
rng = np.random.default_rng(SEED)


def lane_a(name, par_grp):
    """observations target -> paralog for one lane A dataset; pct on the gene-wise matrix, pct_orig on effect_f16"""
    d = WA / name; rows = pd.read_csv(d / 'rows.tsv', sep='\t'); genes = pd.read_csv(d / 'genes.tsv', sep='\t')
    gi = {g: i for i, g in enumerate(genes.ensembl_gene)}; ex = genes.expressed.values.astype(bool)
    tg = np.where((rows.control_class == 'targeting').values)[0]
    C = np.load(d / 'effect_cutref_f16.npy')[tg]; E = np.load(d / 'effect_f16.npy')[tg]
    Pc = row_pct(C, ex); Pe = row_pct(E, ex); out = []
    cond = rows['condition'] if 'condition' in rows else pd.Series('all', index=rows.index)
    cpm = rows['on_target_ctrl_mean_cpm'] if 'on_target_ctrl_mean_cpm' in rows else None
    for k, i in enumerate(tg):
        t = rows.target_ensembl[i]; res = rows.on_target_effect[i]
        expressed = (cpm[i] >= 1) if cpm is not None else np.isfinite(res)
        if not isinstance(t, str) or t not in par_grp or not expressed: continue
        for pg, pid in par_grp[t]:
            j = gi.get(pg)
            if j is None or not np.isfinite(Pc[k, j]): continue
            out.append((name, rows.perturbation_id[i], cond[i], t, rows.target_symbol[i], pg, pid, float(Pc[k, j]), float(Pe[k, j]), float(res)))
    return pd.DataFrame(out, columns=['dataset', 'row_id', 'cond', 'target_ens', 'target', 'pg', 'pid_max', 'pct', 'pct_orig', 'target_resid'])


def calib(name, Pm, level, basis):
    """random 2,000 genes: share in the top 5% over all rows, overall and by decile of the gene level or spread"""
    ok = np.isfinite(level); cols = np.where(ok)[0]; sel = rng.choice(cols, min(2000, len(cols)), replace=False)
    H = Pm[:, sel] > 0.95; V = np.isfinite(Pm[:, sel]); dec = pd.qcut(pd.Series(level[sel]).rank(method='first'), 10, labels=False).values
    by = [H[:, dec == k].sum() / max(V[:, dec == k].sum(), 1) for k in range(10)]
    return dict(matrix=name, rows=Pm.shape[0], genes=int(ok.sum()), random_top5=H.sum() / V.sum(), decile_min=min(by), decile_max=max(by), strata=basis)


def atlas(name, cell, par_grp, targets, level=None):
    """lane B CRISPRi atlas: gene-wise transform over all non-control rows, row percentiles; returns observations and calibration"""
    d = WB / name; rows = pd.read_csv(d / 'rows.tsv', sep='\t'); genes = pd.read_csv(d / 'genes.tsv', sep='\t')
    E = np.load(d / 'effect_f16.npy', mmap_mode='r'); nc = ~rows.is_control.values.astype(bool)
    med, sc = genewise_stats(E, nc); gi = {g: i for i, g in enumerate(genes.ensembl_gene)}
    idx = np.where(nc)[0]; Pz = np.empty((len(idx), E.shape[1]), np.float32)
    for s in range(0, len(idx), 2000): Pz[s:s + 2000] = row_pct(apply_stats(E[idx[s:s + 2000]], med, sc))
    lv = sc if level is None else np.array([level.get(g, np.nan) for g in genes.ensembl_gene], dtype=float)
    cal = calib(name, Pz, np.where(sc > 0, lv, np.nan), 'gene mean level' if level is not None else 'pre-transform spread')
    out = []
    for k, i in enumerate(idx):
        t = rows.target_ensembl[i]
        if not isinstance(t, str) or t not in targets or t not in par_grp: continue
        po = row_pct(np.asarray(E[i:i + 1], dtype=np.float32))[0]
        for pg, pid in par_grp[t]:
            j = gi.get(pg)
            if j is None or not np.isfinite(Pz[k, j]): continue
            out.append((name, rows.perturbation_id[i], 'all', t, rows.target_symbol[i], pg, pid, float(Pz[k, j]), float(po[j]), float(rows.on_target_effect[i])))
    o = pd.DataFrame(out, columns=['dataset', 'row_id', 'cond', 'target_ens', 'target', 'pg', 'pid_max', 'pct', 'pct_orig', 'target_resid'])
    o['cell'] = cell; o['arm'] = 'CRISPRi'; o['grade'] = 'strong'
    return o, cal


def zhu(par_grp, targets):
    c = duckdb.connect(); c.execute(f"attach '{FD}/foundations.duckdb' as fd (read_only)")
    genes = c.execute('select gene_idx, gene_id from fd.cd4t_perturb_genes order by gene_idx').df(); gi = dict(zip(genes.gene_id, genes.gene_idx))
    ct = c.execute("""select contrast_idx, target_contrast ens, target_contrast_gene_name::varchar sym, culture_condition cond,
          ontarget_effect_size oes, ontarget_significant sig from fd.cd4t_perturb_contrasts order by contrast_idx""").df(); c.close()
    Z = np.load(f'{FD}/arrays/cd4t_perturb_zscore_f16.npy', mmap_mode='r'); out = []; cals = []
    for cond, x in ct.groupby('cond'):
        idx = x.contrast_idx.values; Zc = np.asarray(Z[idx], dtype=np.float32)
        med, sc = genewise_stats(Zc, np.ones(len(idx), bool)); Pz = row_pct(apply_stats(Zc, med, sc))
        cals.append(calib(f'zhu_cd4t_{cond}', Pz, np.where(sc > 0, sc, np.nan), 'pre-transform spread'))
        for k, r in enumerate(x.itertuples()):
            if not (r.sig and r.oes < 0) or r.ens not in targets or r.ens not in par_grp: continue
            po = row_pct(Zc[k:k + 1])[0]
            for pg, pid in par_grp[r.ens]:
                j = gi.get(pg)
                if j is None or not np.isfinite(Pz[k, j]): continue
                out.append(('zhu_cd4t', f'{r.ens}_{cond}', cond, r.ens, r.sym, pg, pid, float(Pz[k, j]), float(po[j]), np.nan))
    o = pd.DataFrame(out, columns=['dataset', 'row_id', 'cond', 'target_ens', 'target', 'pg', 'pid_max', 'pct', 'pct_orig', 'target_resid'])
    o['arm'] = 'CRISPRi'; o['grade'] = 'strong'
    return o, cals


def pair_level(o, col='pct'):
    """one value per cell, arm, target, paralog: mean hit rate over rows within a dataset, then over datasets"""
    x = o.assign(top=(o[col] > 0.95).astype(float), bot=(o[col] < 0.05).astype(float))
    x = x.groupby(['cell', 'arm', 'dataset', 'target_ens', 'pg', 'pid_max'], observed=True)[['top', 'bot']].mean().reset_index()
    x = x.groupby(['cell', 'arm', 'target_ens', 'pg', 'pid_max'], observed=True)[['top', 'bot']].mean().reset_index()
    w = x.pivot_table(index=['cell', 'target_ens', 'pg', 'pid_max'], columns='arm', values=['top', 'bot']).dropna()
    w.columns = [f'{a}_{b}' for a, b in w.columns]
    return w.reset_index()


def stat(w, label):
    if len(w) == 0 or 'top_nuclease' not in w or 'top_CRISPRi' not in w: return dict(analysis=label, pairs=0, targets=0)
    d = (w.top_nuclease - w.top_CRISPRi).values; db = (w.bot_nuclease - w.bot_CRISPRi).values
    keys = w.target_ens.unique(); idx = w.groupby('target_ens').indices; r = np.random.default_rng(SEED); bs = []; bb = []
    for _ in range(NB):
        rows = np.concatenate([idx[k] for k in r.choice(keys, len(keys), replace=True)]); bs.append(d[rows].mean()); bb.append(db[rows].mean())
    lo, hi = np.percentile(bs, [2.5, 97.5]); lob, hib = np.percentile(bb, [2.5, 97.5])
    return dict(analysis=label, pairs=len(w), targets=len(keys), top5_nuclease=w.top_nuclease.mean(), top5_CRISPRi=w.top_CRISPRi.mean(), diff_top5=d.mean(),
                ci_lo=lo, ci_hi=hi, half_width=(hi - lo) / 2, bottom5_nuclease=w.bot_nuclease.mean(), bottom5_CRISPRi=w.bot_CRISPRi.mean(),
                diff_bottom5=db.mean(), bottom_ci_lo=lob, bottom_ci_hi=hib)


with P.run(__file__, params={'rules': 'notes/D_tests_operational_2026-11-30.md D3x (commits 567341f, 0e75beb)', 'seed': SEED, 'n_boot': NB,
                             'hit': 'within-row percentile > 0.95 among expressed genes; gene-wise robust z on both arms; ENCODE as on day 1'}) as run:
    par, sym2ens, chrom = load_human_paralogs(RAW); par = par[par.pid_max >= 50]
    par_grp = {g: list(zip(v.pg, v.pid_max)) for g, v in par.groupby('g')}
    for n in list(NUC) + list(WITHIN):
        for f in ['effect_cutref_f16.npy', 'effect_f16.npy', 'rows.tsv', 'genes.tsv', 'manifest.json']: run.input(f'laneA:{n}:{f}', path=str(WA / n / f))
    for n in ATLAS.values():
        for f in ['effect_f16.npy', 'rows.tsv', 'genes.tsv', 'manifest.json']: run.input(f'laneB:{n}:{f}', path=str(WB / n / f))
    run.input('zhu2026_cd4t_z', path=f'{FD}/arrays/cd4t_perturb_zscore_f16.npy')
    # ---- nuclease arms
    obs = []
    for n, (cell, grade) in NUC.items():
        o = lane_a(n, par_grp); o['cell'] = cell; o['arm'] = 'nuclease'; o['grade'] = grade; obs.append(o)
    c = P.connect(read_only=True)
    e = c.execute("select exp row_id, target_ens, target, pg, pid_max, pct, target_lfc, cell from d3_encode_pairs where modality='CRISPR' and pid_max>=50").df(); c.close()
    e['dataset'] = 'ENCODE_CRISPR_' + e.cell; e['cond'] = 'all'; e['pct_orig'] = e.pct; e['target_resid'] = 2.0 ** e.target_lfc; e['arm'] = 'nuclease'; e['grade'] = 'strong'
    obs.append(e.drop(columns='target_lfc'))
    # ---- same-study knockdown arms (S5), delivered with the same transform
    for n, cell in WITHIN.items():
        o = lane_a(n, par_grp); o['cell'] = cell + '_within'; o['arm'] = 'CRISPRi'; o['grade'] = 'strong'; obs.append(o)
    nuc = pd.concat(obs, ignore_index=True)
    # ---- knockdown atlases
    cals = []
    lvl = pd.read_csv(P.root / 'work' / 'colab_out' / 'tadD34' / 'replogle_var.tsv', sep='\t').set_index('gene_id')['mean'].to_dict()
    for cell, name in ATLAS.items():
        tset = set(nuc[(nuc.arm == 'nuclease') & (nuc.cell == cell)].target_ens)
        o, cal = atlas(name, cell, par_grp, tset, level=lvl if name == 'replogle_k562_gwps' else None); obs.append(o); cals.append(cal)
        print(name, 'calibration', {k: (round(v, 4) if isinstance(v, float) else v) for k, v in cal.items()}, flush=True)
    oz, cz = zhu(par_grp, set(nuc[nuc.cell.isin(['CD4T', 'CD8T'])].target_ens)); cals += cz
    for cc in cz: print('calibration', {k: (round(v, 4) if isinstance(v, float) else v) for k, v in cc.items()}, flush=True)
    cal = pd.DataFrame(cals)
    assert cal.random_top5.between(0.04, 0.06).all(), 'ruler not calibrated: stop (rules, D3x)'
    run.table('d3x_calibration', cal, note='D3x: top-5% share of 2,000 random genes over all rows of each transformed CRISPRi matrix, overall and by decile')
    oz4 = oz.assign(cell='CD4T'); oz8 = oz.assign(cell='CD8T')
    oz4 = oz4[oz4.target_ens.isin(set(nuc[nuc.cell == 'CD4T'].target_ens))]; oz8 = oz8[oz8.target_ens.isin(set(nuc[nuc.cell == 'CD8T'].target_ens))]
    allo = pd.concat(obs + [oz4, oz8], ignore_index=True)
    run.table('d3x_obs', allo, note='D3x: perturbation row x paralog of the target (identity >= 50%, other chromosomes); pct = within-row percentile on the gene-wise calibrated matrix, pct_orig = on the original definition')
    # ---- analyses
    main_cells = ['K562', 'HepG2', 'CD4T']; A = allo[allo.cell.isin(main_cells)]; S = A[A.grade == 'strong']; res = []
    W = pair_level(S); run.table('d3x_pairs', W, note='D3x primary set: one row per cell type and target-paralog pair with the mean top/bottom-5% indicator in each arm')
    res.append(stat(W, 'PRIMARY: K562 + HepG2 + CD4 T, strong datasets'))
    for cell in main_cells: res.append(stat(W[W.cell == cell], f'component: {cell}'))
    res.append(stat(W[W.pid_max < 70], 'component: identity 50-70%')); res.append(stat(W[W.pid_max >= 70], 'component: identity >=70%'))
    res.append(stat(pair_level(A), 'S1: weak datasets added (Memento in CD4 T)'))
    f2 = S[((S.arm == 'nuclease') & (S.target_resid <= 0.71)) | ((S.arm == 'CRISPRi') & ((S.dataset == 'zhu_cd4t') | (S.target_resid <= 0.5)))]
    res.append(stat(pair_level(f2), 'S2: target reduced in both arms (nuclease residual <= 0.71, CRISPRi <= 0.5)'))
    res.append(stat(pair_level(S, 'pct_orig'), 'S3: original definitions (effect_f16; author z within-row rank)'))
    res.append(stat(pair_level(S[~((S.dataset == 'GSE256096_K562_WT') & (S.target == 'RPL22L1'))]), 'S4: GSE256096 RPL22L1 row dropped'))
    # S5 within study, day-matched
    for cell, lab in [('K562', 'S5a: Drepanos K562 nuclease vs own CRISPRi arm, day-matched'), ('A549', 'S5c: Drepanos A549 nuclease vs own CRISPRi arm')]:
        a = allo[(allo.dataset == f'Drepanos2026_{cell}_nuclease')].assign(cell='w'); b = allo[allo.dataset == f'Drepanos2026_{cell}_CRISPRi'].assign(cell='w')
        key = ['target_ens', 'cond']; common = a[key].drop_duplicates().merge(b[key].drop_duplicates())
        a = a.merge(common); b = b.merge(common); res.append(stat(pair_level(pd.concat([a, b])), lab))
        if cell == 'K562': res.append(stat(pair_level(pd.concat([a[a.cond == 'Day14'], b[b.cond == 'Day14']])), 'S5b: Drepanos K562, day 14 only (separate controls per arm)'))
    for cell in ['Jurkat', 'HEK', 'CD8T']: res.append(stat(pair_level(allo[allo.cell == cell]), f'S6 (record only): {cell}, weak nuclease data'))
    res.append(stat(pair_level(S[(S.cell == 'K562') & S.dataset.isin(['ENCODE_CRISPR_K562', 'replogle_k562_gwps'])]), 'S7: day-1 K562 pairs (ENCODE only) on the new CRISPRi ruler'))
    for ds in ['ENCODE_CRISPR_K562', 'GSE256096_K562_WT', 'Drepanos2026_K562_nuclease']:
        res.append(stat(pair_level(S[(S.cell == 'K562') & S.dataset.isin([ds, 'replogle_k562_gwps'])]), f'K562 by nuclease dataset: {ds}'))
    res = pd.DataFrame(res); run.table('d3x_results', res, note='D3x: paired difference in top-5% share, nuclease knockout minus CRISPRi knockdown, target-clustered bootstrap; primary, components and prespecified sensitivities')
    pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 80)
    print(res[['analysis', 'pairs', 'targets', 'top5_nuclease', 'top5_CRISPRi', 'diff_top5', 'ci_lo', 'ci_hi', 'half_width', 'diff_bottom5', 'bottom_ci_lo', 'bottom_ci_hi']].round(3).to_string(index=False))
    print(cal.round(4).to_string(index=False))
    print(allo.groupby(['cell', 'arm', 'dataset', 'grade']).agg(obs=('pct', 'size'), targets=('target_ens', 'nunique')).to_string())
P.manifest()
