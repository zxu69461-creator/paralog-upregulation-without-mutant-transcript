#!/usr/bin/env python3
"""Put the K562 genome-wide CRISPRi pseudobulk that the main session already processed (Colab job tadD34, read-only)
into the week-plan output contract, as the same-cell-type comparator for lane A. No new computation: the released
normalised pseudobulk is used as released; non-finite entries become NaN (notes/crispri.md)."""
import hashlib, json, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]; D = ROOT / 'work' / 'colab_out' / 'tadD34'; OUT = ROOT / 'work' / 'crispri' / 'replogle_k562_gwps'


def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()


X = np.load(D / 'replogle_k562_gwps_z_f16.npy'); ob = pd.read_csv(D / 'replogle_obs.tsv', sep='\t'); va = pd.read_csv(D / 'replogle_var.tsv', sep='\t')
src = json.loads((D / 'manifest_B.json').read_text())
assert list(X.shape) == src['shape'] and len(ob) == X.shape[0] and len(va) == X.shape[1]
nonfin = int((~np.isfinite(X)).sum()); posinf = int(np.isposinf(X).sum()); genes_inf = int((~np.isfinite(X)).any(0).sum()); rows_inf = int((~np.isfinite(X)).any(1).sum())
X = np.where(np.isfinite(X), X, np.nan).astype(np.float16)
pid = ob.gene_transcript.astype(str)
rows = pd.DataFrame(dict(perturbation_id=pid, target_symbol=pid.str.split('_').str[1], target_ensembl=pid.str.extract(r'(ENSG\d+)')[0], modality='CRISPRi',
                         cell_type='K562', n_cells=ob.num_cells_filtered, on_target_effect=ob.fold_expr, control_expr=ob.control_expr, is_control=pid.str.contains('non-targeting')))
genes = pd.DataFrame(dict(ensembl_gene=va.gene_id, symbol=va.gene_name)); gi = {g: i for i, g in enumerate(genes.ensembl_gene)}
rows['on_target_z'] = [float(X[i, gi[t]]) if isinstance(t, str) and t in gi else np.nan for i, t in enumerate(rows.target_ensembl)]
rows['primary'] = (~rows.is_control) & rows.target_ensembl.notna() & (rows.control_expr >= 0.1) & (rows.on_target_effect <= 0.5) & (rows.n_cells >= 10)
rows = rows[['perturbation_id', 'target_symbol', 'target_ensembl', 'modality', 'cell_type', 'n_cells', 'on_target_effect', 'on_target_z', 'control_expr', 'is_control', 'primary']]
OUT.mkdir(parents=True, exist_ok=True)
np.save(OUT / 'effect_f16.npy', X); rows.to_csv(OUT / 'rows.tsv', sep='\t', index=False); genes.to_csv(OUT / 'genes.tsv', sep='\t', index=False)
man = dict(dataset='replogle_k562_gwps', source='Replogle et al. 2022 Cell (figshare 20029387, file 35773217)', accession='figshare:20029387', cell_type='K562', modality='CRISPRi',
           raw_files=[dict(url='https://ndownloader.figshare.com/files/35773217', file='K562_gwps_normalized_bulk_01.h5ad', bytes=src['bytes'], md5=src['md5'], source_checksum='md5 (figshare)')],
           imported_from=dict(job='tadD34 (main session)', files={f: dict(bytes=(D / f).stat().st_size, md5=md5(D / f)) for f in ['replogle_k562_gwps_z_f16.npy', 'replogle_obs.tsv', 'replogle_var.tsv']}),
           effect_definition='released normalised pseudobulk used as released (z relative to non-targeting control cells within gem group, mean over cells); non-finite -> NaN',
           on_target_effect_definition='fold_expr from the release (= 1 + pct_expr; fraction of target expression remaining)',
           shape=list(X.shape), nonfinite_entries_set_nan=nonfin, positive_infinite_in_release=posinf, genes_with_nonfinite=genes_inf, rows_with_nonfinite=rows_inf,
           perturbations_targeting=int((~rows.is_control).sum()), primary_perturbations=int(rows.primary.sum()),
           outputs={f: dict(bytes=(OUT / f).stat().st_size, md5=md5(OUT / f)) for f in ['effect_f16.npy', 'rows.tsv', 'genes.tsv']},
           colab_units='none (local import)', finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
(OUT / 'manifest.json').write_text(json.dumps(man, indent=1))
print(man['shape'], 'primary', man['primary_perturbations'], 'nonfinite', nonfin, 'posinf', posinf, 'genes', genes_inf, 'rows', rows_inf)
