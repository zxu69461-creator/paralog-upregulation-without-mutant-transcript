"""Analyses added after the first full draft was read by a copy editor (2026-12-02; all post hoc and reported as such):
(a) source of the samples of each knockout series (tissue or primary cells / embryonic fibroblasts / cell or stem-cell lines; keyword rule
    on the sample description of the analysed comparison) and the identity gradient within tissues and primary cells;
(b) share of series with at least one upregulated paralog against the share expected from the matched reference;
(c) read-based comparison without Actb; (d) residual target expression in the two arms of the matched comparison."""
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
import numpy as np, pandas as pd
from rdata.proj import Project
from lib.stats import add_bin, contrast

P = Project(__file__); FK = 'data/knockout_compendium/compendium.duckdb'
SEED = 20261130; NB = 2000
LINE = (r"\b(es cells?|escs?|mescs?|embryonic stem|ips cells?|ipscs?|induced pluripotent|pluripotent|epiblast stem|episcs?|trophoblast stem|tscs?|xen|embryoid|gastruloid|"
        r"organoids?|cell lines?|3t3|c2c12|raw ?264|n2a|neuro-?2a|mc38|b16|4t1|ct26|hepa1|aml12|min6|el4|ch12|ba/?f3|hoxb8|bv-?2|imcd|nmumg|mc3t3|atdc5|10t1/2|"
        r"immortali[sz]ed|leukemi[ac] cells|lymphoma cells|tumou?r cells?|cancer cells?|myeloma|hybridoma|haploid)\b")
MEF = r"\b(mefs?|embryonic fibroblasts?)\b"


def share_ci(x, key='sym'):
    top = (x.pct > 0.95).values.astype(float); uk, inv = np.unique(x[key].values, return_inverse=True)
    st = np.zeros(len(uk)); cn = np.zeros(len(uk)); np.add.at(st, inv, top); np.add.at(cn, inv, 1)
    rng = np.random.default_rng(SEED); b = []
    for _ in range(NB):
        i = rng.integers(0, len(uk), len(uk)); b.append(st[i].sum() / cn[i].sum())
    return top.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


with P.run(__file__, params={'post_hoc': True, 'source_rule': 'keywords on the sample description of the analysed comparison', 'n_boot': NB, 'seed': SEED}) as run:
    run.input('flankko_db', path=FK)
    with P.connect(read_only=True) as c:
        c.execute(f"attach '{FK}' as fk (read_only)")
        ko = c.execute("select k.*, n.null_top5 from probe_ko_pairs k left join probe_ko_null n using(pg) where not k.same_chr").df()
        ts = c.execute("select gse, any_value(tissue) tissue, count(*) n from fk.contrasts where analysed group by 1").df()
        funnel = c.execute("select count(*) n, count(distinct targets) t from fk.flank_matched_conf where status='measured' and target_expressed").df()
        d1 = c.execute("select * from d1r_obs").df()
        d3 = c.execute("select * from d3x_obs").df(); pr = c.execute("select * from d3x_pairs").df()
    ser = ko[['gse', 'sym']].drop_duplicates().merge(ts[['gse', 'tissue']], on='gse', how='left'); assert ser.tissue.notna().all()
    low = ser.tissue.str.lower()
    ser['source'] = 'tissue or primary cells'
    ser.loc[low.str.contains(MEF, regex=True), 'source'] = 'embryonic fibroblasts'
    ser.loc[low.str.contains(LINE, regex=True), 'source'] = 'cell or stem-cell lines'
    k = ko.merge(ser[['gse', 'sym', 'source']], on=['gse', 'sym'])
    k['bin4'] = pd.cut(k.pid_max, [0, 30, 50, 70, 101], labels=['<30', '30-50', '50-70', '>=70'], right=False)
    rows = []
    for src, x in [('all series', k)] + list(k.groupby('source')):
        for b in ['<30', '30-50', '50-70', '>=70']:
            y = x[x.bin4 == b]
            if len(y) < 20: continue
            s, lo, hi = share_ci(y); rows.append(dict(source=src, identity=b, n=len(y), series=y[['gse', 'sym']].drop_duplicates().shape[0], targets=y.sym.nunique(), top5=s, ci_lo=lo, ci_hi=hi,
                                                      matched_null=y.null_top5.mean() if y.null_top5.notna().all() else np.nan))
    grad = pd.DataFrame(rows)
    cnt = ser.source.value_counts().rename_axis('source').reset_index(name='series')
    # (b) series with at least one upregulated paralog (identity >= 50%) against the matched expectation
    h = ko[ko.pid_max >= 50]; g = h.groupby(['gse', 'sym'])
    obs = g.pct.apply(lambda v: (v > 0.95).any()); exp = g.null_top5.apply(lambda v: 1 - np.prod(1 - v.values))
    tg = h.assign(top=h.pct > 0.95).groupby('sym').top.max()
    sl = pd.DataFrame([dict(series=len(obs), series_hit=int(obs.sum()), share=obs.mean(), expected_share=exp.mean(), targets=len(tg), targets_hit=int(tg.sum()),
                            paralogs_per_series=h.groupby(['gse', 'sym']).size().mean())])
    # (c) read-based comparison without Actb
    dd = add_bin(d1[d1.sym != 'Actb'].copy().assign(bin=None).drop(columns='bin'))
    r = contrast(dd, 'grp', 'transcript', 'no_transcript'); r['contrast'] = 'transcript-bearing minus transcript-free, without Actb'
    na = pd.DataFrame([r])
    # (d) residual target expression of the perturbations behind the primary pairs
    keyp = set(zip(pr.cell, pr.target_ens, pr.pg))
    u = d3[(d3.grade == 'strong') & d3.cell.isin(['K562', 'HepG2', 'CD4T'])]; u = u[[(a, b, c_) in keyp for a, b, c_ in zip(u.cell, u.target_ens, u.pg)]]
    rs = u.drop_duplicates(['dataset', 'row_id']).groupby('arm').target_resid.describe(percentiles=[.25, .5, .75]).reset_index()
    run.table('ko_series_source', ser, note='post hoc: sample source of each knockout series by keywords on the sample description (tissue or primary cells / embryonic fibroblasts / cell or stem-cell lines)')
    run.table('ko_source_counts', cnt, note='post hoc: number of knockout series by sample source')
    run.table('ko_gradient_by_source', grad, note='post hoc: share of paralogs above the 95th percentile by identity class, all series and by sample source')
    run.table('ko_series_level', sl, note='post hoc: series with at least one paralog (identity >= 50%) above the 95th percentile, against the expectation from the matched reference')
    run.table('d1r_without_actb', na, note='post hoc: read-based comparison after removing Actb')
    run.table('d3x_target_residual', rs, note='post hoc: residual expression of the target (fraction of control) over the perturbations behind the primary pairs, by arm')
    run.table('ko_funnel', funnel, note='comparisons with a single placed target that passed the expression filter (sister project table), series and targets')
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
    print(cnt.to_string(index=False)); print(grad.round(3).to_string(index=False)); print(sl.round(3).to_string(index=False)); print(na.round(3).to_string(index=False)); print(rs.round(3).to_string(index=False)); print(funnel.to_string(index=False))
