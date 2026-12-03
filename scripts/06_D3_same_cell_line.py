"""D3: same cell line, nuclease knockout (ENCODE CRISPR RNA-seq) versus knockdown without a mutant transcript
(Replogle 2022 K562 genome-wide CRISPRi), paired by target -> paralog pair; ENCODE shRNA arm as a secondary comparison.
Rules: notes/D_tests_operational_2026-11-30.md (written before this ran)."""
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
import numpy as np, pandas as pd
from rdata.proj import Project
from lib.stats import add_bin, group_table, contrast
from lib.pairs import load_human_paralogs, observations, null_top5

P = Project(__file__)
RAW = P.root / 'raw' / 'ensembl_paralogs_jun2026'; D = P.root / 'work' / 'colab_out' / 'tadD34'

def paired(d, a, b, key='target_ens', n_boot=2000, seed=20261130):
    """d: one row per (pair, arm) with mean top-5% indicator; paired difference a - b over pairs present in both arms"""
    w = d.pivot_table(index=['target_ens', 'pg', 'bin'], columns='arm', values='top', observed=True).dropna(subset=[a, b]).reset_index()
    wb = d.pivot_table(index=['target_ens', 'pg', 'bin'], columns='arm', values='bot', observed=True).dropna(subset=[a, b]).reset_index()
    est = (w[a] - w[b]).mean(); estb = (wb[a] - wb[b]).mean()
    rng = np.random.default_rng(seed); keys = w[key].unique(); idx = w.groupby(key).indices
    diff = (w[a] - w[b]).values; diffb = (wb[a] - wb[b]).values; bs = []; bsb = []
    for _ in range(n_boot):
        rows = np.concatenate([idx[k] for k in rng.choice(keys, len(keys), replace=True)]); bs.append(diff[rows].mean()); bsb.append(diffb[rows].mean())
    return dict(contrast=f'{a} minus {b} (paired)', pairs=len(w), targets=len(keys), top5_a=w[a].mean(), top5_b=w[b].mean(), diff_top5=est,
                ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5), bottom5_a=wb[a].mean(), bottom5_b=wb[b].mean(), diff_bottom5=estb,
                bottom_ci_lo=np.percentile(bsb, 2.5), bottom_ci_hi=np.percentile(bsb, 97.5))

with P.run(__file__, params={'rank_universe': 'genes with TPM >= 1 in either group (ENCODE); all 8,248 measured genes (Replogle)', 'encode_rank': 'expression-matched percentile (20 level bins); see notes/deviations.md',
                             'knockdown_filter_sensitivity': 'ENCODE target log2 change <= -0.5; Replogle pct_expr <= -0.5 (no on-target z in the release)'}) as run:
    for f in ['encode_ko_log2tpm_f16.npy', 'encode_ctrl_log2tpm_f16.npy', 'encode_rows.tsv', 'replogle_k562_gwps_z_f16.npy', 'manifest_A.json', 'manifest_B.json']:
        run.input(f'colab:tadD34:{f}', path=str(D / f))
    par, sym2ens, chrom = load_human_paralogs(RAW)
    # ---- ENCODE
    KO = np.load(D / 'encode_ko_log2tpm_f16.npy', mmap_mode='r'); CT = np.load(D / 'encode_ctrl_log2tpm_f16.npy', mmap_mode='r')
    genes = pd.read_csv(D / 'encode_genes.tsv', sep='\t').gene_id.values; rows = pd.read_csv(D / 'encode_rows.tsv', sep='\t')
    tens = [sym2ens.get(t) for t in rows.target]
    o, meta = observations(KO, CT, genes, rows, tens, par)
    rows = pd.concat([rows, meta], axis=1); rows['target_ens'] = tens
    o = o.merge(rows[['exp', 'modality', 'cell', 'target']], left_on='row', right_index=True)
    o['arm'] = o.modality.map({'CRISPR': 'nuclease_knockout', 'shRNA': 'shRNA_knockdown', 'CRISPRi': 'encode_CRISPRi', 'siRNA': 'siRNA_knockdown'})
    run.table('d3_encode_experiments', rows, note='ENCODE perturbation experiments used: modality, cell line, target level in controls and its log2 change')
    run.table('d3_encode_pairs', o, note='ENCODE: experiment x paralog of the target (other chromosomes), log2 change and within-experiment rank')
    # ---- Replogle K562 CRISPRi
    Z = np.load(D / 'replogle_k562_gwps_z_f16.npy', mmap_mode='r'); ob = pd.read_csv(D / 'replogle_obs.tsv', sep='\t'); va = pd.read_csv(D / 'replogle_var.tsv', sep='\t')
    ob['target_ens'] = ob.gene_transcript.str.extract(r'(ENSG\d+)')[0]; gi = {g: i for i, g in enumerate(va.gene_id)}
    grp = {k: v for k, v in par[par.pg.isin(gi)].groupby('g')}; out = []
    for r in ob.itertuples():
        p = grp.get(r.target_ens)
        if p is None: continue
        z = np.asarray(Z[r.Index], dtype=np.float32); rk = z.argsort().argsort() / (len(z) - 1)
        for pg, pid in zip(p.pg, p.pid_max): out.append((r.Index, r.target_ens, pg, pid, float(z[gi[pg]]), float(rk[gi[pg]]), r.pct_expr))
    k = pd.DataFrame(out, columns=['row', 'target_ens', 'pg', 'pid_max', 'z', 'pct', 'target_pct_expr']); k['arm'] = 'CRISPRi_knockdown'; k['cell'] = 'K562'
    run.table('d3_replogle_pairs', k, note='Replogle K562 CRISPRi: perturbation x paralog of the target (other chromosomes), z and within-perturbation rank')
    # ---- unpaired view, per arm and cell line
    allo = pd.concat([o.assign(sym=o.target_ens)[['arm', 'cell', 'sym', 'target_ens', 'pg', 'pid_max', 'pct', 'target_lfc']],
                      k.assign(sym=k.target_ens, target_lfc=np.nan)[['arm', 'cell', 'sym', 'target_ens', 'pg', 'pid_max', 'pct', 'target_lfc']]], ignore_index=True)
    d = add_bin(allo); d['arm_cell'] = d.arm + '|' + d.cell
    tab = group_table(d, 'arm_cell'); run.table('d3_groups', tab, note='D3: paralog top/bottom 5% shares by perturbation type and cell line (identity >= 50%)')
    print(tab[tab.bin == 'all>=50'].round(3).to_string(index=False))
    # null: the same paralog genes in unrelated ENCODE experiments of the same cell line and modality
    nul = []
    for (mod, cell), x in o[o.pid_max >= 50].groupby(['modality', 'cell']):
        mask = ((rows.modality == mod) & (rows.cell == cell)).values
        v, vraw, n = null_top5(KO, CT, genes, mask, x.pg.unique()); nul.append(dict(modality=mod, cell=cell, null_top5=v, null_top5_raw_rank=vraw, n=n))
    nul = pd.DataFrame(nul); run.table('d3_encode_null', nul, note='ENCODE: top-5% share of the same paralog genes across all experiments of that modality and cell line (mostly unrelated targets)')
    print(nul.round(3).to_string(index=False))
    res = []
    # ---- primary: paired, K562, nuclease knockout versus CRISPRi knockdown
    d['top'] = (d.pct > 0.95).astype(float); d['bot'] = (d.pct < 0.05).astype(float)
    k562 = d[d.cell == 'K562'].groupby(['arm', 'target_ens', 'pg', 'bin'], observed=True)[['top', 'bot']].mean().reset_index()
    res.append(paired(k562, 'nuclease_knockout', 'CRISPRi_knockdown'))
    res.append(paired(k562, 'shRNA_knockdown', 'CRISPRi_knockdown'))
    # sensitivity: target actually reduced in both arms
    ds = d[((d.arm != 'CRISPRi_knockdown') & (d.target_lfc <= -0.5)) | (d.arm == 'CRISPRi_knockdown')]
    kk = k[k.target_pct_expr <= -0.5][['target_ens']].drop_duplicates()
    ds = ds[(ds.arm != 'CRISPRi_knockdown') | ds.target_ens.isin(kk.target_ens)]
    k562s = ds[ds.cell == 'K562'].groupby(['arm', 'target_ens', 'pg', 'bin'], observed=True)[['top', 'bot']].mean().reset_index()
    r = paired(k562s, 'nuclease_knockout', 'CRISPRi_knockdown'); r['contrast'] += ' [target reduced in both]'; res.append(r)
    r = paired(k562s, 'shRNA_knockdown', 'CRISPRi_knockdown'); r['contrast'] += ' [target reduced in both]'; res.append(r)
    res = pd.DataFrame(res); run.table('d3_paired', res, note='D3 primary: paired difference in top-5% share for the same target-paralog pairs in K562')
    print(res.round(3).to_string(index=False))
    # ---- secondary: unpaired, same laboratory and cell lines, nuclease knockout versus shRNA
    e = d[d.arm.isin(['nuclease_knockout', 'shRNA_knockdown'])]
    un = [contrast(e, 'arm', 'nuclease_knockout', 'shRNA_knockdown')]
    es = e[e.target_lfc <= -0.5]; r = contrast(es, 'arm', 'nuclease_knockout', 'shRNA_knockdown'); r['contrast'] += ' [target log2 change <= -0.5]'; un.append(r)
    un = pd.DataFrame(un); run.table('d3_unpaired_encode', un, note='D3 secondary: nuclease knockout minus shRNA knockdown within ENCODE (same laboratory, K562 and HepG2)')
    print(un.round(3).to_string(index=False))
    print('median target log2 change:', rows.groupby('modality').target_lfc.median().round(2).to_dict(), '| Replogle median pct_expr', round(ob.pct_expr.median(), 2))
P.manifest()
