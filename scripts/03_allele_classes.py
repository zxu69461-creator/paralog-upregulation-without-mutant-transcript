"""D1 step 1: classify MGI alleles by their molecular description (deterministic text rules, no expression data read here).
Rule text: notes/D_tests_operational_2026-11-30.md, section D1."""
import sys, re
import duckdb, pandas as pd
from rdata.proj import Project

P = Project(__file__)
RAW = P.root / 'raw' / 'mgi'
FK = 'data/knockout_compendium/compendium.duckdb'

DEL = r'(delet\w*|replac\w*|remov\w*|excis\w*|eliminat\w*|ablat\w*)'
DELV = r'(delet|remov|replac|excis|ablat|eliminat)(ed|es|ing)\b'
WHOLE = r'(coding (region|sequence)|open reading frame|orf|gene|locus|cds)\b'
# rule version 3 (2026-11-30): v1 check 49/60; v2 check 53/60 but 'cre' in the reporter list wrongly excluded Cre-deleted alleles, so v3 fixes that
# plus humanised / isoform knock-ins, lox-stop cassettes and small deletions inside exon 1; every change made from the note text only
NO_TX_STRONG = [   # whole gene / whole coding region / promoter / transcription start site
    rf'(entire|whole|complete|full)[\w\s,-]{{0,40}}{WHOLE}[^.]{{0,120}}{DEL}', rf'{DEL}[^.]{{0,120}}(entire|whole|complete|full)[\w\s,-]{{0,40}}{WHOLE}',
    rf'{DELV} the (coding (region|sequence)|open reading frame|orf)\b', rf'the (coding (region|sequence)|open reading frame|orf) (was|were|is) {DELV}',
    rf'all (of the )?(coding )?exons[^.]{{0,80}}{DEL}', rf'{DEL}[^.]{{0,80}}all (of the )?(coding )?exons',
    rf'(endogenous |proximal |core |minimal )?promoter( region| sequence)?,?[^.]{{0,60}}(and|as well as|plus|through)[^.]{{0,60}}exon[^.]{{0,100}}({DEL}|flank\w*|flox\w*)',
    rf'{DEL}[^.]{{0,100}}(the )?(endogenous |proximal |core |minimal |gene )?promoter( region| sequence)? (and|,|as well as|plus|through)',
    rf'{DEL}[^.]{{0,100}}(including|includes|encompassing|containing|spanning)[^.]{{0,40}}(the |part of the )?(proximal |core |minimal )?promoter',
    rf'{DELV}(?:(?!upstream of|downstream of)[^.]){{0,60}}transcription(al)? (start|initiation) site',
    rf'loxp[^.]{{0,80}}upstream of (the )?(\w+ )?(transcription(al)? (start|initiation)|promoter|coding region|open reading frame|orf)',
]
EX1 = r'(exon 1\b|exon one\b|exon i\b|first exon|exons 1\b)'
NO_TX_EXON1 = [    # first exon removed, replaced or floxed
    rf'{EX1}[^.]{{0,140}}({DEL}|flox\w*|flank\w*)', rf'({DEL}|flox\w*|flank\w*)[^.]{{0,140}}{EX1}',
    rf"loxp[^.]{{0,80}}(upstream of|5' (to|of)) (the )?{EX1}", r"loxp[^.]{0,80}5' untranslated region",
]
PTC = [
    r'frame[- ]?shift', r'premature (stop|termination|translation(al)? (stop|termination))', r'nonsense', r'out[- ]of[- ]frame', r'\bfsx?\*?\d+', r'\bfster',
    r'stop codons? (was|were|is|are)?\s*(introduced|inserted|created|generated)', r'\b\d+[- ]?(bp|nt|nucleotides?|base pairs?) (deletion|insertion|indel)',
    r'(deletion|insertion) of \d+ ?(bp|nt|nucleotides?|base pairs?)', r'(delet\w*|insert\w*) (a |an )?\d+[- ]?(bp|nt|nucleotides?|base pairs?)', r'\bindels?\b',
    rf'(critical exon|exons? ([2-9]|[1-9]\d)\b)[^.]{{0,160}}({DEL}|flank\w*|flox\w*|loxp)', rf'({DEL}|flank\w*|flox\w*|loxp)[^.]{{0,160}}(critical exon|exons? ([2-9]|[1-9]\d)\b)',
    r'loxp[^.]{0,200}intron \d+',
]
REPORTER = r'(lacz|beta-?geo|\be?gfp\b|\beyfp\b|\becfp\b|tdtomato|tomato|\bvenus\b|luciferase|cre recombinase (gene|coding|cdna|sequence)|ires[- ]cre|\bcreert|gfp[-/ ]cre|mcherry|\bdsred|emerald|reporter|alkaline phosphatase|diphtheria toxin|\bdtr\b|\bdta\b)'
TRAP = [r'gene[- ]?trap', r'splice acceptor', r'knock(ed)?[- ]?in', REPORTER, r'poly ?\(?a\)? (signal|sequence|trap)']
KNOCKIN = [r'substitution', r'point mutations?', r'missense', r'\bp\.[a-z]{1,3}\d+[a-z]{1,3}\b', r'minigene', r'\bcdna\b', r'humani[sz]ed', r'\b[a-z]\d{1,4}[a-z]\b (mutation|mutant|allele)',
           r'(tag|epitope|flag|\bha\b|myc|v5|avi)[- ]?tag', r'in[- ]frame (with|fusion)',
           r'human (coding )?(sequence|cdna|gene|ortholog\w*|counterpart)', r'replaced (with|by) (the |a |an |one )?[^.]{0,40}(human|encoding|mutant|modified)',
           r'stop cassette|lox[- ]?stop[- ]?lox|\blsl\b|transcription(al)? stop']


def classify(symbol, atype, note):
    t = (note or '').lower()
    s = symbol or ''
    if re.search(r'<tm\d+[ae]\(', s): return 'trap_reporter'            # knockout-first / targeted trap (consortium)
    if re.search(r'<tm\d+b\(', s): return 'trap_reporter'               # reporter-tagged deletion
    if re.search(r'<tm\d+[cd]\(', s): return 'ptc_transcript'           # consortium floxed / Cre-deleted critical exon
    if atype == 'Gene trapped': return 'trap_reporter'
    if len(t.strip('" ')) < 5: return 'unclassified'
    ptc_word = bool(re.search(r'frame[- ]?shift|premature (stop|termination)|nonsense|\bfsx?\*?\d+', t))
    if any(re.search(p, t) for p in KNOCKIN) and not ptc_word: return 'knockin_other'
    if any(re.search(p, t) for p in NO_TX_STRONG): return 'no_target_transcript'
    reporter = bool(re.search(REPORTER, t))
    small = bool(re.search(r'\b\d{1,3}[- ]?(bp|nt|nucleotides?|base pairs?)\b', t)) and not re.search(r'\bkb\b|promoter', t)
    if any(re.search(p, t) for p in NO_TX_EXON1) and not small:
        return 'trap_reporter' if reporter else 'no_target_transcript'  # exon 1 swapped for a reporter: ambiguous, kept out of the main contrast
    ptc = any(re.search(p, t) for p in PTC)
    trap = any(re.search(p, t) for p in TRAP)
    if ptc and not trap: return 'ptc_transcript'
    if ptc and trap:                                                      # floxed exon with a removable selection cassette versus a true trap or reporter
        return 'ptc_transcript' if re.search(r'(flank\w*|flox\w*|loxp)', t) and not re.search(r'gene[- ]?trap|splice acceptor|in[- ]frame|ires', t) and not re.search(r'(lacz|beta-?geo|gfp|tomato|venus|luciferase|mcherry)', t) else 'trap_reporter'
    if trap: return 'trap_reporter'
    return 'unclassified'


if __name__ == '__main__':
    with P.run(__file__, params={'rule': 'text rules v3 on MGI molecular notes (see notes/D_tests_operational and d1 check log)'}) as run:
        fr = []
        for t in ['Targeted', 'Endonuclease-mediated', 'Gene_trapped']:
            f = RAW / f'mousemine_alleles_{t}.tsv'; run.input(f'mousemine_{t}', path=str(f), url='https://www.mousemine.org/mousemine/service/query/results')
            fr.append(pd.read_csv(f, sep='\t', header=None, names=['mgi', 'symbol', 'type', 'attrs', 'gene', 'note'], quoting=3))
        al = pd.concat(fr, ignore_index=True)
        al['cls'] = [classify(s, t, n) for s, t, n in zip(al.symbol, al.type, al.note)]
        fk = duckdb.connect(FK, read_only=True)
        link = fk.execute("select gse, targets, loss, alleles, allele_types, link_class, made_here from allele_link_conf").df(); fk.close()
        rows = []
        for r in link.itertuples():
            for a in str(r.alleles).split('|') if r.alleles else []:
                rows.append((r.gse, r.targets, r.loss, a))
        sa = pd.DataFrame(rows, columns=['gse', 'target', 'loss', 'symbol']).merge(al[['symbol', 'type', 'attrs', 'cls', 'note']], on='symbol', how='left')
        sa['cls'] = sa.cls.fillna('not_in_mousemine')
        run.table('d1_series_alleles', sa, note='series x linked MGI allele of the target gene with the text-rule class and the molecular note')
        ser = sa.groupby(['gse', 'target', 'loss']).agg(n_alleles=('symbol', 'size'), classes=('cls', lambda x: '|'.join(sorted(set(x))))).reset_index()
        ser['series_class'] = ser.classes.where(~ser.classes.str.contains(r'\|'), 'mixed')
        run.table('d1_series_class', ser, note='series-level allele class: a single class when every linked allele agrees, else mixed')
        print('alleles classified:', al.cls.value_counts().to_dict())
        print('linked series:', len(ser)); print(ser.series_class.value_counts().to_string())
        print(pd.crosstab(ser.series_class, ser.loss).to_string())
    P.manifest()
