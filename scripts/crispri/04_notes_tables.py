#!/usr/bin/env python3
"""Render the ruler and QC tables as markdown and put them between the markers in notes/crispri.md (numbers are never retyped)."""
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]; W = ROOT / 'work' / 'crispri'; OUTR = W / 'ruler'; NOTE = ROOT / 'notes' / 'crispri.md'
NAMES = {'replogle_k562_gwps': 'K562 全基因组（Replogle 2022；主会话副本）', 'replogle_k562_essential': 'K562 必需基因库（Replogle 2022）',
         'replogle_rpe1_essential': 'RPE1 必需基因库（Replogle 2022）', 'nadig_hepg2': 'HepG2 必需基因库（Nadig 2025）', 'nadig_jurkat': 'Jurkat 必需基因库（Nadig 2025）',
         'xatlas_hct116': 'HCT116 全基因组（X-Atlas/Orion）', 'xatlas_hek293t': 'HEK293T 全基因组（X-Atlas/Orion）', 'kolf_ipsc': 'KOLF2.1J iPSC 基因组尺度（Nat Biotechnol 2026）'}
BINS = ['<30', '30-50', '50-70', '>=70', '>=50']
ruler = pd.read_csv(OUTR / 'ruler_all.tsv', sep='\t'); qc = pd.read_csv(OUTR / 'qc.tsv', sep='\t').set_index('dataset')
pc = lambda x: f'{100 * x:.1f}'
out = []
out.append('### 每个数据集的规模和过滤（"表达" = 靶基因对照表达 ≥0.1 UMI/细胞）\n')
out.append('| 数据集 | 靶向扰动行 | 靶基因 | 矩阵基因 | 每扰动细胞中位数 | 表达的靶 | 其中剩余≤50% | 主要集合 | 主要集合剩余表达中位数 | 随机基因进前5%（校准） |')
out.append('|---|---|---|---|---|---|---|---|---|---|')
for n in NAMES:
    if n not in qc.index: continue
    r = qc.loc[n]
    out.append(f'| {NAMES[n]} | {int(r.perturbations)} | {int(r.targets)} | {int(r.genes)} | {r.median_cells:.0f} | {int(r.target_expressed)} | {int(r.residual_le_half_among_expressed)} | {int(r.primary)} | {pc(r.median_residual_primary)}% | {pc(r.random_gene_top5)}%（{"过" if r.calibration_pass else "不过"}） |')
out.append('\n### 固定尺子：同源基因（不同染色体）进"上调最强 5%"的比例，%（95% 区间：按靶基因自助法）\n')
for n in NAMES:
    t = ruler[ruler.dataset == n]
    if not len(t): continue
    out.append(f'**{NAMES[n]}** (`{n}`)\n')
    out.append('| 相似度 | 主要：n（靶） | 上调前5% | 下调前5% | 匹配零分布 | 未过滤：n（靶） | 上调前5% | 下调前5% |')
    out.append('|---|---|---|---|---|---|---|---|')
    for b in BINS:
        p = t[(t.set == 'primary') & (t.identity == b)]; u = t[(t.set == 'unfiltered') & (t.identity == b)]
        if not len(p) or not len(u): continue
        p = p.iloc[0]; u = u.iloc[0]
        out.append(f'| {b} | {int(p.n)}（{int(p.targets)}） | {pc(p.top5)} ({pc(p.ci_lo)}–{pc(p.ci_hi)}) | {pc(p.bottom5)} | {pc(p.matched_null_top5)} | {int(u.n)}（{int(u.targets)}） | {pc(u.top5)} ({pc(u.ci_lo)}–{pc(u.ci_hi)}) | {pc(u.bottom5)} |')
    out.append('')
block = '\n'.join(out)
s = NOTE.read_text(); a, b = '<!-- TABLES BEGIN -->', '<!-- TABLES END -->'
if a in s:
    s = s[:s.index(a) + len(a)] + '\n' + block + '\n' + s[s.index(b):]
else:
    s = s + '\n' + a + '\n' + block + '\n' + b + '\n'
NOTE.write_text(s)
print(block)

# ---- compact summary table for the top of the notes (primary set)
sh = ['| 数据集 | <30% | 30–50% | 50–70% | ≥70%（95% 区间） | ≥70% 匹配零分布 | ≥70% 下调前5% | ≥70% n（靶） | 四档点估计单调递增 | ≥70% 区间高于零分布 | 未过滤 ≥70%（区间） |',
      '|---|---|---|---|---|---|---|---|---|---|---|']
SHORT = {'replogle_k562_gwps': 'K562 全基因组', 'replogle_k562_essential': 'K562 必需库', 'replogle_rpe1_essential': 'RPE1 必需库', 'nadig_hepg2': 'HepG2 必需库',
         'nadig_jurkat': 'Jurkat 必需库', 'xatlas_hct116': 'HCT116 全基因组', 'xatlas_hek293t': 'HEK293T 全基因组', 'kolf_ipsc': 'KOLF2.1J iPSC'}
for n, lab in SHORT.items():
    t = ruler[(ruler.dataset == n) & (ruler.set == 'primary')].set_index('identity')
    if not len(t): continue
    u = ruler[(ruler.dataset == n) & (ruler.set == 'unfiltered')].set_index('identity').loc['>=70']
    v = [t.loc[b].top5 for b in ['<30', '30-50', '50-70', '>=70']]; h = t.loc['>=70']
    sh.append(f'| {lab} | {pc(v[0])} | {pc(v[1])} | {pc(v[2])} | **{pc(h.top5)}**（{pc(h.ci_lo)}–{pc(h.ci_hi)}） | {pc(h.matched_null_top5)} | {pc(h.bottom5)} | {int(h.n)}（{int(h.targets)}） | '
              f'{"是" if all(a < b for a, b in zip(v, v[1:])) else "否"} | {"是" if h.ci_lo > h.matched_null_top5 else "否"} | {pc(u.top5)}（{pc(u.ci_lo)}–{pc(u.ci_hi)}） |')
s = NOTE.read_text(); a, b = '<!-- SUMMARY BEGIN -->', '<!-- SUMMARY END -->'
if a in s:
    NOTE.write_text(s[:s.index(a) + len(a)] + '\n' + '\n'.join(sh) + '\n' + s[s.index(b):])
print('\n'.join(sh))
