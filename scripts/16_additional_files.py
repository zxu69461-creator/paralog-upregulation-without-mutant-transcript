"""Export the additional files of the manuscript from the project database (manuscript/additional/)."""
import sys, re
import pandas as pd
from rdata.proj import Project

P = Project(__file__); OUT = P.root / 'manuscript' / 'additional'; OUT.mkdir(parents=True, exist_ok=True)
RC = {'no_transcript': 'lost', 'exon_loss': 'lacking exons', 'intact': 'intact', 'reduced': 'reduced', 'not_assessable': 'not assessed'}
TC = {'ptc_transcript': 'premature stop codon', 'no_target_transcript': 'no transcript of the targeted sequence', 'trap_reporter': 'gene trap or reporter insertion',
      'knockin_other': 'other knock-in', 'mixed': 'alleles of more than one kind', 'unclassified': 'unclassified', 'none': 'no linked allele', 'not_in_mousemine': 'no linked allele'}
GR = {'no_transcript': 'transcript-lost', 'transcript': 'transcript-retaining', 'other': 'not in the comparison'}
SCREEN = {'replogle_k562_gwps': 'K562 genome-scale (Replogle 2022)', 'replogle_k562_essential': 'K562 essential genes (Replogle 2022)', 'replogle_rpe1_essential': 'RPE1 essential genes (Replogle 2022)',
          'nadig_hepg2': 'HepG2 essential genes (Nadig 2025)', 'nadig_jurkat': 'Jurkat essential genes (Nadig 2025)', 'xatlas_hct116': 'HCT116 genome-scale (Huang 2025)',
          'xatlas_hek293t': 'HEK293T genome-scale (Huang 2025)', 'kolf_ipsc': 'induced pluripotent stem cells genome-scale (Nourreddine 2026)', 'zhu_cd4t': 'primary CD4+ T cells genome-scale (Zhu 2026)'}
DS = {'GSE256096_K562_WT': 'K562 Perturb-seq (El-Brolosy 2026)', 'Drepanos2026_K562_nuclease': 'K562 Perturb-seq (Drepanos 2026)', 'ENCODE_CRISPR_K562': 'K562 RNA-seq (ENCODE)',
      'ENCODE_CRISPR_HepG2': 'HepG2 RNA-seq (ENCODE)', 'GSE271788_CD4T': 'primary CD4+ T cells, arrayed (Weinstock 2024)', 'GSE171677_CD4T': 'primary CD4+ T cells, arrayed (Freimer 2022)',
      'Memento2024_CD4T': 'primary CD4+ T cells, pooled (Kim 2024)', **SCREEN}
pc = lambda x: (x * 100).round(1)
with P.connect(read_only=True) as c:
    q = lambda s: c.execute(s).df()
    obs3 = q("select * from d3x_obs"); res3 = q("select * from d3x_results"); grad = q("select * from crispri_atlas_gradient"); ko = q("select * from x_excess_by_dataset")
    con = q("select * from d1r_contrast"); ex = q("select * from d1r_excess"); ph = q("select * from d1r_posthoc")
    ob = q("select o.*, s.gene_ratio from d1r_obs o join d1r_series_groups s using(gse, sym)")
    st = q("select r.*, g.grp, g.text_class from reads_series_status r join d1r_series_groups g using(gse, sym)")
    rec = q("select * from crispri_recurrent_pairs"); rc = q("select * from crispri_recurrence")
    gsrc = q("select * from ko_gradient_by_source"); nact = q("select * from d1r_without_actb"); cd4ref = q("select identity, matched_null_top5 from cd4t_matched_reference").set_index('identity').matched_null_top5
    allobs = q("select k.gse, k.sym, k.loss, k.n_ko, k.n_ctrl, k.target_logfc, k.psym, k.pg, k.pid_max, k.logfc, k.fdr, k.pct, s.source, g.grp, g.read_class from probe_ko_pairs k join ko_series_source s using(gse, sym) left join d1r_series_groups g using(gse, sym) where not k.same_chr")
# S1 datasets of the matched comparison
s1 = obs3[obs3.dataset.isin(DS) & obs3.cell.isin(['K562', 'HepG2', 'CD4T'])].groupby(['arm', 'cell', 'dataset', 'grade']).agg(observations=('pct', 'size'), targets=('target', 'nunique')).reset_index()
s1['dataset'] = s1.dataset.map(DS); s1['analysis'] = s1.grade.map({'strong': 'primary', 'weak': 'sensitivity only'})
s1 = s1.rename(columns={'arm': 'perturbation', 'cell': 'cell type'}).drop(columns='grade').replace({'CD4T': 'primary CD4+ T cells'})
# S2 shares by identity class
a = ko[ko.dataset.isin(['knockout mice (compendium)', 'CD4 T CRISPRi (Zhu)'])].copy()
allref = gsrc[gsrc.source == 'all series'].set_index('identity').matched_null        # computed for the classes of 50% identity or more
a['matched_null_top5'] = [cd4ref.get(i, float('nan')) if d.startswith('CD4') else allref.get(i, float('nan')) for d, i in zip(a.dataset, a.identity)]
a['dataset'] = a.dataset.map({'knockout mice (compendium)': 'mouse knockout series', 'CD4 T CRISPRi (Zhu)': SCREEN['zhu_cd4t']})
b = grad.copy(); b['dataset'] = b.dataset.map(SCREEN)
g2 = gsrc[gsrc.source != 'all series'].rename(columns={'matched_null': 'matched_null_top5'}); g2['dataset'] = 'mouse knockout series: ' + g2.source; g2['bottom5'] = float('nan')
s2 = pd.concat([a, g2[['dataset', 'identity', 'n', 'targets', 'top5', 'ci_lo', 'ci_hi', 'bottom5', 'matched_null_top5']], b[['dataset', 'identity', 'n', 'targets', 'top5', 'ci_lo', 'ci_hi', 'bottom5', 'matched_null_top5']]], ignore_index=True)
for k in ['top5', 'ci_lo', 'ci_hi', 'bottom5', 'matched_null_top5']: s2[k] = pc(s2[k])
s2 = s2.rename(columns={'identity': 'protein identity class (%)', 'n': 'target-paralog observations', 'top5': 'upregulated, top 5% (%)', 'ci_lo': '95% CI lower', 'ci_hi': '95% CI upper',
                        'bottom5': 'bottom 5% (%)', 'matched_null_top5': 'matched reference (%)'})
# S3 read-based comparison
LAB = [('PRIMARY', 'primary comparison'), ('R1', 'allele description of the transcript-lost group agrees with the reads; transcript-retaining group restricted to series lacking exons'), ('R2', 'germline knockouts only'),
       ('complement', 'conditional knockouts only'), ('R3', 'transcript-lost group defined by reads alone'), ('P1', 'exon-lacking series with the same call in a random split of the controls removed (post hoc)')]
nact = nact.assign(contrast='NOACTB'); LAB.append(('NOACTB', 'Actb removed (post hoc)')); con = pd.concat([con, nact], ignore_index=True)
con['analysis'] = [next(v for k, v in LAB if x.startswith(k)) for x in con.contrast]
s3a = con[['analysis', 'n_a', 'targets_a', 'n_b', 'targets_b', 'diff_top5', 'ci_lo', 'ci_hi']].copy()
for k in ['diff_top5', 'ci_lo', 'ci_hi']: s3a[k] = pc(s3a[k])
s3a.columns = ['analysis', 'observations, transcript-retaining', 'targets, transcript-retaining', 'observations, transcript-lost', 'targets, transcript-lost',
               'difference (percentage points)', '95% CI lower', '95% CI upper']
ex['group'] = (ex['group'].str.replace('no_transcript', 'transcript-lost').str.replace('transcript-bearing', 'transcript-retaining').str.replace(r', R1 \(text agrees\)', ', allele description agrees', regex=True)
               .str.replace(r', R3 \(pure reads\)', ', by reads alone', regex=True).str.replace(' (primary)', '', regex=False)
               .str.replace('reads_present_text_not_ptc', 'transcript present, allele not described as premature stop').str.replace('reads_none_text_transcript', 'no transcript in reads, allele described as transcript-bearing')
               .str.replace('not_assessable', 'not assessed').str.replace('read exon_loss', 'transcript lacking exons').str.replace('read intact/reduced + text premature stop', 'transcript present, premature stop by description'))
ph = ph[~ph['group'].isin(['E1 no-transcript group, all', 'E2 germline: no transcript'])].copy()      # the same rows as the primary and the germline analysis
ph['group'] = (ph['group'].str.replace(r'^E\d ', '', regex=True).str.replace('no-transcript', 'transcript-lost').str.replace('no transcript', 'transcript lost')); ph['bin'] = 'all>=50'
s3b = pd.concat([ex, ph.assign(group='exploratory: ' + ph.group)], ignore_index=True)[['group', 'bin', 'n', 'series', 'targets', 'top5', 'matched_null', 'excess', 'excess_lo', 'excess_hi']]
for k in ['top5', 'matched_null', 'excess', 'excess_lo', 'excess_hi']: s3b[k] = pc(s3b[k])
s3b['bin'] = s3b.bin.str.replace('all>=50', '>=50')
s3b.columns = ['group', 'protein identity class (%)', 'observations', 'series', 'targets', 'upregulated, top 5% (%)', 'matched reference (%)', 'excess (percentage points)', '95% CI lower', '95% CI upper']
# S4 Actb
s4 = ob[ob.sym == 'Actb'][['gse', 'psym', 'pid_max', 'read_class', 'gene_ratio', 'logfc', 'fdr', 'pct']].sort_values(['gse', 'psym']).copy()
s4['read_class'] = s4.read_class.map(RC); s4['fdr'] = [float(f'{v:.3g}') for v in s4.fdr]; s4['fold'] = (2 ** s4.logfc).round(2); s4['pct'] = pc(s4.pct); s4 = s4.drop(columns='logfc').round({'pid_max': 1, 'gene_ratio': 3})
s4.columns = ['GEO series', 'paralog', 'identity (%)', 'Actb transcript in reads', 'Actb coverage, knockout / control', 'FDR', 'percentile of the paralog', 'fold change']
# S5 matched comparison
M = [('PRIMARY', 'primary: K562, HepG2 and CD4+ T cells'), ('component: K562', 'K562'), ('component: HepG2', 'HepG2'), ('component: CD4T', 'primary CD4+ T cells'), ('component: identity 50-70%', 'identity 50-70%'),
     ('component: identity >=70%', 'identity >=70%'), ('S1', 'datasets with weaker knockout added'), ('S2', 'target reduced in both arms'), ('S3', 'original scale of each dataset'), ('S4', 'one perturbation flagged in the calibration check removed')]
s5 = res3[[any(x.startswith(k) for k, _ in M) for x in res3.analysis]].copy(); s5['analysis'] = [next(v for k, v in M if x.startswith(k)) for x in s5.analysis]
s5 = s5[['analysis', 'pairs', 'targets', 'top5_nuclease', 'top5_CRISPRi', 'diff_top5', 'ci_lo', 'ci_hi']]
for k in ['top5_nuclease', 'top5_CRISPRi', 'diff_top5', 'ci_lo', 'ci_hi']: s5[k] = pc(s5[k])
s5.columns = ['analysis', 'pairs', 'targets', 'nuclease knockout (%)', 'CRISPR interference (%)', 'difference (percentage points)', '95% CI lower', '95% CI upper']
readme = pd.DataFrame({'table': ['S1', 'S2a', 'S2b', 'S3', 'S4', 'S5'], 'content': [
    'Frequency of upregulated paralogs (top 5% of expressed genes) by identity class, in mouse knockout series (all and by sample source) and in each CRISPR interference screen; for all mouse series the matched reference was computed for the classes of 50% identity or more',
    'Transcript-retaining minus transcript-lost knockouts: primary comparison, the sensitivity analyses specified in advance and two post hoc analyses',
    'Frequency of upregulated paralogs in each group, with the matched reference (same genes in knockouts of unrelated targets); exploratory analyses marked',
    'Actb knockout series: transcript status and paralog response',
    'Datasets of the matched comparison of nuclease knockout and CRISPR interference',
    'Matched comparison: primary result, components and sensitivity analyses']})
with pd.ExcelWriter(OUT / 'Additional file 1.xlsx') as w:
    for name, df in [('Contents', readme), ('S1', s2), ('S2a', s3a), ('S2b', s3b), ('S3', s4), ('S4', s1), ('S5', s5)]: df.to_excel(w, sheet_name=name, index=False)
# Additional file 2: recurrent pairs
r2 = rec[['target', 'paralog', 'pid_max', 'atlases_measured', 'atlases_hit', 'hit_in', 'target_ens', 'pg']].copy(); r2['pid_max'] = r2.pid_max.round(1)
r2['hit_in'] = r2.hit_in.str.replace('K562e', 'K562 (essential-gene screen)')
r2.columns = ['target', 'paralog', 'identity (%)', 'screens measured', 'screens with response', 'responding screens', 'target Ensembl gene', 'paralog Ensembl gene']
r2.to_csv(OUT / 'Additional file 4.csv', index=False)
# Additional file 3: transcript status per series
a3 = st[['gse', 'sym', 'ensembl_gene', 'loss', 'tissue', 'read_class', 'grp', 'text_class', 'gene_ratio', 'assessable_bp', 'total_bp', 'lost_bp_fraction', 'kept_bp_fraction', 'lost_exons', 'n_ko', 'n_ctrl']].copy()
a3['read_class'] = a3.read_class.map(RC); a3['grp'] = a3.grp.map(GR); a3['text_class'] = a3.text_class.map(TC); a3 = a3.round({'gene_ratio': 4, 'lost_bp_fraction': 3, 'kept_bp_fraction': 3})
a3.columns = ['GEO series', 'target', 'target Ensembl gene', 'loss', 'tissue', 'transcript in reads', 'group in the comparison', 'allele description', 'coverage, knockout / control',
              'assessable length (bp)', 'transcript length (bp)', 'lost fraction', 'retained fraction', 'lost exons', 'knockout samples', 'control samples']
a3.to_csv(OUT / 'Additional file 3.csv', index=False)
# Additional file 2: all target-paralog observations
a2 = allobs.copy(); a2['grp'] = a2.grp.map(GR); a2['read_class'] = a2.read_class.map(RC); a2 = a2.round({'pid_max': 1, 'logfc': 3, 'pct': 4, 'target_logfc': 3})
a2.columns = ['GEO series', 'target', 'loss', 'knockout samples', 'control samples', 'log2 fold change of the target', 'paralog', 'paralog Ensembl gene', 'protein identity (%)', 'log2 fold change', 'FDR',
              'percentile within series', 'sample source', 'group in the read-based comparison', 'target transcript in reads']
a2.to_csv(OUT / 'Additional file 2.csv', index=False); a4 = a2
for n, d in [('S1', s2), ('S2a', s3a), ('S2b', s3b), ('S3', s4), ('S4', s1), ('S5', s5), ('file 2', a2), ('file 3', a3), ('file 4', r2)]: print(n, d.shape)
print(s1.to_string(index=False)); print(s5.to_string(index=False)); print(s3a.to_string(index=False))
