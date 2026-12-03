"""Merge the two reading passes into contrasts.
A contrast is kept as 'agreed' when both passes call the series knockout_vs_control, name the same target gene(s), and report a
contrast with the same knockout and control sample sets (as sets of GSM ids present in ARCHS4) and the same germline / conditional
loss. Each agreed contrast carries both passes' allele method and control genotype. The analysed contrast of a series is the agreed
germline or conditional contrast with the largest smaller group (ties: the earlier one in pass 1), fixed before any expression is read.
Tables: series_reading (one row per series and pass), contrasts (agreed contrasts with the analysed flag).
Usage: 04_contrasts.py --p1 haiku_p1_pilot[,haiku_p1_conf] --p2 haiku_p2_pilot[,haiku_p2_conf]  (all sets at once: the tables are rewritten)"""
import argparse, json, sys
import duckdb, pandas as pd
from rdata.proj import Project
ap = argparse.ArgumentParser(); ap.add_argument('--p1', required=True); ap.add_argument('--p2', required=True); a = ap.parse_args()
P = Project(__file__); W = P.root / 'work' / 'reader'


def load(tags):
    """One pass = one or more reader outputs (comma-separated tags, e.g. haiku_p1_pilot,haiku_p1_conf); a series sits in one set only."""
    out = {}
    for tag in tags.split(','):
        for l in open(W / f'{tag}.jsonl'): r = json.loads(l); out[r['gse']] = r['reading']
    return out


with P.run(__file__, params={'p1': a.p1, 'p2': a.p2}) as run:
    c = duckdb.connect(str(P.db), read_only=True)
    gsm = dict(c.execute("select geo_accession, a4_index from a4_samples").fetchall()); fs = dict(c.execute('select gse, "set" from frame_series').fetchall()); c.close()
    R1, R2 = load(a.p1), load(a.p2); rows, cons = [], []
    for name, R in (('p1', R1), ('p2', R2)):
        for g, r in R.items():
            rows.append({'gse': g, 'pass': name, 'design': r.get('design'), 'why_other': r.get('why_other'), 'target_genes': json.dumps(r.get('target_genes')), 'allele_text': r.get('allele_text'),
                         'allele_method': r.get('allele_method'), 'conditional': r.get('conditional'), 'cre': r.get('cre'), 'background': r.get('background'),
                         'n_contrasts': len(r.get('contrasts') or []), 'confident': r.get('confident')})
    norm = lambda xs: frozenset(x for x in (xs or []) if x in gsm)
    for g in sorted(set(R1) & set(R2)):
        r1, r2 = R1[g], R2[g]
        if r1.get('design') != 'knockout_vs_control' or r2.get('design') != 'knockout_vs_control': continue
        t1, t2 = sorted(r1.get('target_genes') or []), sorted(r2.get('target_genes') or [])
        if not t1 or t1 != t2: continue
        c2 = {(norm(x.get('knockout')), norm(x.get('control')), x.get('loss')): x for x in r2.get('contrasts') or [] if isinstance(x, dict)}
        k = 0
        for i, x in enumerate(r1.get('contrasts') or []):
            if not isinstance(x, dict): continue
            key = (norm(x.get('knockout')), norm(x.get('control')), x.get('loss')); y = c2.get(key)
            if y is None or len(key[0]) < 2 or len(key[1]) < 2 or key[0] & key[1]: continue
            cons.append({'gse': g, 'set': fs.get(g), 'order_p1': i, 'target_genes': json.dumps(t1), 'label': x.get('label'), 'tissue': x.get('tissue'), 'condition': x.get('condition'),
                         'loss': x.get('loss'), 'control_genotype_p1': x.get('control_genotype'), 'control_genotype_p2': y.get('control_genotype'),
                         'allele_method_p1': r1.get('allele_method'), 'allele_method_p2': r2.get('allele_method'), 'allele_text': r1.get('allele_text') or r2.get('allele_text'),
                         'background': r1.get('background'), 'knockout': json.dumps(sorted(key[0])), 'control': json.dumps(sorted(key[1])),
                         'n_ko': len(key[0]), 'n_ctrl': len(key[1]), 'min_n': min(len(key[0]), len(key[1]))})
    sr = pd.DataFrame(rows); ct = pd.DataFrame(cons)
    ct['analysed'] = False
    if len(ct):
        best = ct.sort_values(['gse', 'min_n', 'order_p1'], ascending=[True, False, True]).groupby('gse').head(1).index; ct.loc[best, 'analysed'] = True
    run.table('series_reading', sr, note='Series reader output, one row per series and pass (design, target genes, allele, conditional, background)')
    run.table('contrasts', ct, note='Knockout-vs-control contrasts agreed by both passes (same target, same knockout and control GSM sets in ARCHS4, same germline/conditional loss); analysed = one per series')
    both = set(R1) & set(R2); d1 = {g: R1[g].get('design') for g in both}; d2 = {g: R2[g].get('design') for g in both}
    print('series read twice', len(both), '| design agreement', f"{sum(d1[g] == d2[g] for g in both) / max(1, len(both)):.1%}",
          '| both knockout_vs_control', sum(d1[g] == d2[g] == 'knockout_vs_control' for g in both))
    if len(ct):
        an = ct[ct.analysed]
        print('agreed contrasts', len(ct), 'in', ct.gse.nunique(), 'series | analysed', len(an), '| loss', an.loss.value_counts().to_dict())
        print('allele method (pass 1, analysed):', an.allele_method_p1.value_counts().to_dict())
        print('control genotype (pass 1, analysed):', an.control_genotype_p1.value_counts().to_dict())
P.manifest()
