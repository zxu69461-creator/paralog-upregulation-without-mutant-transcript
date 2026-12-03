"""D1x (post hoc power extension, rule in notes/D_tests_operational_2026-11-30.md): resolve 'mixed' series by matching the
series' loss type (conditional / germline) to the MGI 'Conditional ready' attribute, then repeat the D1 contrast."""
import sys, re
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
import numpy as np, pandas as pd
from rdata.proj import Project
from lib.stats import add_bin, group_table, contrast

P = Project(__file__)
with P.run(__file__, params={'post_hoc': True, 'rule': 'conditional series keep Conditional-ready alleles; germline series drop them'}) as run:
    with P.connect(read_only=True) as c:
        sa = c.execute("select * from d1_series_alleles").df()
        ko = c.execute("select * from probe_ko_pairs where not same_chr").df()
    cond_ready = sa['attrs'].fillna('').str.contains('Conditional ready') | sa.symbol.fillna('').str.contains(r'<tm\d+c\(')
    keep = np.where(sa.loss == 'conditional', cond_ready, ~cond_ready)
    s2 = sa[keep]
    ser = s2.groupby(['gse', 'target', 'loss']).agg(n_alleles=('symbol', 'size'), classes=('cls', lambda x: '|'.join(sorted(set(x))))).reset_index()
    ser['series_class'] = ser.classes.where(~ser.classes.str.contains(r'\|'), 'mixed')
    run.table('d1x_series_class', ser, note='post hoc: series-level allele class after matching loss type to the Conditional-ready attribute')
    print(ser.series_class.value_counts().to_string())
    o = ko.merge(ser[['gse', 'target', 'series_class']], left_on=['gse', 'sym'], right_on=['gse', 'target'])
    d = add_bin(o); tab = group_table(d, 'series_class')
    res = [contrast(d, 'series_class', 'ptc_transcript', 'no_target_transcript')]
    for loss in ['germline', 'conditional']:
        r = contrast(d[d.loss == loss], 'series_class', 'ptc_transcript', 'no_target_transcript'); r['contrast'] += f' ({loss} only)'; res.append(r)
    res = pd.DataFrame(res)
    run.table('d1x_groups', tab, note='D1x: paralog top/bottom 5% shares by resolved allele class'); run.table('d1x_contrast', res, note='D1x: contrast after resolving mixed series (post hoc)')
    print(tab[tab.bin == 'all>=50'].round(3).to_string(index=False)); print(res.round(3).to_string(index=False))
P.manifest()
