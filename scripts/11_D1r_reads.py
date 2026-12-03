"""D1r: D1 repeated with the target transcript status called from public reads (lane C) instead of the allele text.
Rules: notes/D_tests_operational_2026-11-30.md, section 'D1r' (commit fc9a072, written before any read-based class existed)
and 'D1r 执行前补充' (commit 4ff1ec7, written after the class table and the null were seen, before any paralog result by read class)."""
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
import numpy as np, pandas as pd
from rdata.proj import Project
from lib.stats import add_bin, group_table, contrast

P = Project(__file__)
WR = P.root / 'work' / 'reads'
SEED = 20261130; NB = 2000
TEXT_OUT = {'ptc_transcript', 'trap_reporter', 'knockin_other'}      # text classes kept out of the no-transcript group


def excess(d, label, key='sym'):
    """top-5% share of the group's paralog observations minus the share of the same paralog genes in knockouts of
    unrelated targets (probe_ko_null.null_top5 averaged over the observations); target-clustered bootstrap"""
    out = []
    for b in ['all>=50', '50-70', '>=70']:
        x = d if b == 'all>=50' else d[d.bin == b]
        if len(x) == 0: continue
        top = (x.pct > 0.95).values.astype(float); nul = x.null_top5.values; bot = (x.pct < 0.05).values.astype(float)
        keys = x[key].values; uk, inv = np.unique(keys, return_inverse=True)
        st = np.zeros(len(uk)); sn = np.zeros(len(uk)); sb = np.zeros(len(uk)); cn = np.zeros(len(uk))
        np.add.at(st, inv, top); np.add.at(sn, inv, nul); np.add.at(sb, inv, bot); np.add.at(cn, inv, 1)
        rng = np.random.default_rng(SEED); bs = []; bt = []; bb = []
        for _ in range(NB):
            i = rng.integers(0, len(uk), len(uk)); n = cn[i].sum()
            bt.append(st[i].sum() / n); bs.append((st[i].sum() - sn[i].sum()) / n); bb.append(sb[i].sum() / n)
        out.append(dict(group=label, bin=b, n=len(x), series=x.gse.nunique(), targets=len(uk), top5=top.mean(),
                        top5_lo=np.percentile(bt, 2.5), top5_hi=np.percentile(bt, 97.5), matched_null=nul.mean(),
                        excess=top.mean() - nul.mean(), excess_lo=np.percentile(bs, 2.5), excess_hi=np.percentile(bs, 97.5),
                        bottom5=bot.mean(), bottom5_lo=np.percentile(bb, 2.5), bottom5_hi=np.percentile(bb, 97.5)))
    return out


with P.run(__file__, params={'rules': 'D1r (fc9a072) + execution details (4ff1ec7)', 'statistic': 'stratified difference in top-5% share, target-clustered bootstrap',
                             'n_boot': NB, 'seed': SEED}) as run:
    for f in ['series_transcript_status.tsv', 'null_calibration_by_series.tsv', 'sample_qc.tsv', 'exon_coverage.parquet', 'segment_coverage.parquet']:
        run.input(f'laneC:{f}', path=str(WR / f))
    st = pd.read_csv(WR / 'series_transcript_status.tsv', sep='\t')
    nul = pd.read_csv(WR / 'null_calibration_by_series.tsv', sep='\t')
    qc = pd.read_csv(WR / 'sample_qc.tsv', sep='\t')
    assert len(st) == 1254 and not st.duplicated(['gse', 'sym']).any()

    # pre-check 1: null (control halves) must call no_transcript or exon_loss in at most 5% of splits
    false_rate = (nul.null_false_no_transcript.sum() + nul.null_false_exon_loss.sum()) / nul.null_splits.sum()
    print(f'null: {int(nul.null_splits.sum())} splits, false no_transcript {int(nul.null_false_no_transcript.sum())}, false exon_loss {int(nul.null_false_exon_loss.sum())}, combined {false_rate:.4f}')
    assert false_rate <= 0.05, 'read classes not usable under the committed rule'

    with P.connect(read_only=True) as c:
        txt = c.execute("select gse, target sym, series_class text_class from d1x_series_class").df()
        ko = c.execute("select k.*, n.null_top5 from probe_ko_pairs k join probe_ko_null n using(pg) where not k.same_chr and k.pid_max >= 50").df()
    s = st.merge(txt, on=['gse', 'sym'], how='left'); s['text_class'] = s.text_class.fillna('none')
    s = s.merge(nul[['gse', 'sym', 'null_false_exon_loss', 'null_false_no_transcript']], on=['gse', 'sym'], how='left')
    rc = s.read_class
    no_tx = (rc == 'no_transcript') & ~s.text_class.isin(TEXT_OUT)
    tx = (rc == 'exon_loss') | (rc.isin(['intact', 'reduced']) & (s.text_class == 'ptc_transcript'))
    s['grp'] = np.select([no_tx, tx], ['no_transcript', 'transcript'], 'other')
    s['other_kind'] = np.select([s.grp != 'other', rc == 'not_assessable', rc == 'no_transcript'],
                                ['', 'not_assessable', 'reads_none_text_transcript'], 'reads_present_text_not_ptc')
    # pre-check 2: read class x text class (reported, no threshold)
    print(pd.crosstab(s.text_class, s.read_class, margins=True).to_string())
    print(pd.crosstab(s.grp, s.loss, margins=True).to_string())

    d = add_bin(ko.merge(s[['gse', 'sym', 'grp', 'other_kind', 'read_class', 'text_class', 'null_false_exon_loss']], on=['gse', 'sym']))
    assert d[['gse', 'sym']].drop_duplicates().shape[0] == 1254

    def sens(mask_rows, name, a='transcript', b='no_transcript', col='grp', frame=None):
        x = (d if frame is None else frame)[mask_rows]; r = contrast(x, col, a, b); r['contrast'] = name; return r

    res = [sens(slice(None), 'PRIMARY transcript-bearing minus no-transcript (read-based)')]
    # R1 strictest: both lines of evidence agree
    d['grp_r1'] = np.where((d.grp == 'no_transcript') & (d.text_class == 'no_target_transcript'), 'no_transcript',
                           np.where(d.read_class == 'exon_loss', 'transcript', 'other'))
    res.append(sens(slice(None), 'R1 strictest (no-transcript also by text; transcript-bearing = read exon_loss)', col='grp_r1'))
    res.append(sens((d.loss == 'germline').values, 'R2 germline knockouts only'))
    res.append(sens((d.loss == 'conditional').values, 'complement of R2: conditional knockouts only'))
    d['grp_r3'] = np.where(d.read_class == 'no_transcript', 'no_transcript', np.where(d.grp == 'transcript', 'transcript', 'other'))
    res.append(sens(slice(None), 'R3 pure read definition of no-transcript', col='grp_r3'))
    keep = ~((d.grp == 'transcript') & (d.read_class == 'exon_loss') & (d.null_false_exon_loss.fillna(0) >= 1))
    res.append(sens(keep.values, 'P1 post hoc: drop exon_loss series with a false exon_loss in the null'))
    res = pd.DataFrame(res)

    tab = group_table(d, 'grp')
    ex = []
    ex += excess(d[d.grp == 'no_transcript'], 'no_transcript (primary)')
    ex += excess(d[d.grp == 'transcript'], 'transcript-bearing (primary)')
    ex += excess(d[(d.grp == 'no_transcript') & (d.loss == 'germline')], 'no_transcript, germline only')
    ex += excess(d[(d.grp == 'no_transcript') & (d.loss == 'conditional')], 'no_transcript, conditional only')
    ex += excess(d[(d.grp == 'transcript') & (d.loss == 'germline')], 'transcript-bearing, germline only')
    ex += excess(d[d.grp_r1 == 'no_transcript'], 'no_transcript, R1 (text agrees)')
    ex += excess(d[d.grp_r3 == 'no_transcript'], 'no_transcript, R3 (pure reads)')
    ex += excess(d[(d.grp == 'transcript') & (d.read_class == 'exon_loss')], 'transcript-bearing: read exon_loss')
    ex += excess(d[(d.grp == 'transcript') & (d.read_class != 'exon_loss')], 'transcript-bearing: read intact/reduced + text premature stop')
    for k in ['reads_present_text_not_ptc', 'reads_none_text_transcript', 'not_assessable']:
        ex += excess(d[d.other_kind == k], f'not in the comparison: {k}')
    ex = pd.DataFrame(ex)

    run.table('reads_series_status', st, note='lane C: transcript status of the target gene called from public reads, one row per knockout series (rules v2, frozen before the full run)')
    run.table('reads_null_calibration', nul, note='lane C: control samples split at random into halves, 8 splits per series; false no_transcript / exon_loss calls')
    run.table('reads_sample_qc', qc, note='lane C: per-sample read counts, normalisation and QC flags')
    run.table('d1r_series_groups', s[['gse', 'sym', 'loss', 'read_class', 'text_class', 'grp', 'other_kind', 'null_false_exon_loss', 'gene_ratio', 'evidence', 'flags']],
              note='D1r: series-level group (read class + text class) under the committed rule')
    run.table('d1r_obs', d[['gse', 'sym', 'loss', 'pg', 'psym', 'pid_max', 'bin', 'pct', 'logfc', 't', 'fdr', 'target_logfc', 'null_top5', 'grp', 'other_kind', 'read_class', 'text_class']].astype({'bin': str}),
              note='D1r: target x paralog observations (identity >= 50%, other chromosomes) with the read-based group')
    run.table('d1r_groups', tab, note='D1r: paralog top/bottom 5% shares by read-based group and identity stratum')
    run.table('d1r_contrast', res, note='D1r: transcript-bearing minus no-transcript (read-based), stratified difference in top-5% share; primary, R1-R3, post hoc P1')
    run.table('d1r_excess', ex, note='D1r: top-5% share of each group minus the share of the same paralog genes in knockouts of unrelated targets')
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
    print(tab.round(3).to_string(index=False)); print(res.round(3).to_string(index=False)); print(ex.round(3).to_string(index=False))
P.manifest()
