"""D1: paralog response in knockout series whose linked alleles keep a target-sequence transcript with a premature stop
versus series whose alleles leave no target-sequence transcript. Classes from scripts/03 (text rules v3, fixed before this ran)."""
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
import numpy as np, pandas as pd
from rdata.proj import Project
from lib.stats import add_bin, group_table, contrast

P = Project(__file__)
with P.run(__file__, params={'classes': 'd1_series_class (rules v3)', 'statistic': 'stratified difference in top-5% share, target-clustered bootstrap'}) as run:
    with P.connect(read_only=True) as c:
        o = c.execute("""select k.*, s.series_class from probe_ko_pairs k join d1_series_class s on s.gse=k.gse and s.target=k.sym where not k.same_chr""").df()
        g = c.execute("select gene, nmd_immune from mouse_gene_structure").df()
    d = add_bin(o)
    tab = group_table(d, 'series_class')
    res = [contrast(d, 'series_class', 'ptc_transcript', 'no_target_transcript')]
    for loss in ['germline', 'conditional']:
        r = contrast(d[d.loss == loss], 'series_class', 'ptc_transcript', 'no_target_transcript'); r['contrast'] += f' ({loss} only)'; res.append(r)
    res = pd.DataFrame(res)
    run.table('d1_groups', tab, note='D1: paralog top/bottom 5% shares by allele class of the series')
    run.table('d1_contrast', res, note='D1: transcript-bearing (premature stop) minus no-target-transcript alleles, stratified difference in top-5% share')
    print(tab[tab.bin == 'all>=50'].round(3).to_string(index=False)); print(tab[tab.series_class.isin(['ptc_transcript', 'no_target_transcript']) & (tab.bin != 'all>=50')].round(3).to_string(index=False))
    print(res.round(3).to_string(index=False))
P.manifest()
