"""Gene-wise robust z across a reference set of perturbation rows (notes/nuclease.md 1.9):
e2[p, j] = (e[p, j] - median_j) / (1.4826 * MAD_j), median and MAD taken over the reference rows only.
Use the same function on any perturbation x gene matrix (e.g. the CRISPRi arm) so both arms are treated alike.
Genes whose MAD over the reference rows is zero (more than half of the rows tie: genes with almost no counts) are scaled by
the standard deviation over the same rows instead, and set to 0 if that is zero too; their number is reported."""
import numpy as np


def recentre(E, ref_rows, chunk=1000, report=None):
    """E: perturbations x genes (any float dtype, may be a memmap); ref_rows: boolean mask or integer indices of the rows that
    define the per-gene null (unrelated perturbations of the same modality). Returns float32 matrix of the same shape."""
    ref_rows = np.asarray(ref_rows)
    idx = np.where(ref_rows)[0] if ref_rows.dtype == bool else ref_rows
    assert len(idx) >= 20, 'too few reference rows'
    out = np.empty(E.shape, dtype=np.float32)
    for s in range(0, E.shape[1], chunk):                       # column chunks keep memory low for large matrices
        block = np.asarray(E[:, s:s + chunk], dtype=np.float32)
        ref = block[idx]
        med = np.median(ref, axis=0)
        mad = np.median(np.abs(ref - med), axis=0) * 1.4826
        flat = mad == 0
        if flat.any():
            mad = mad.copy(); mad[flat] = ref[:, flat].std(axis=0, ddof=1)
        out[:, s:s + chunk] = np.where(mad > 0, (block - med) / np.where(mad > 0, mad, 1.0), 0.0)
        if report is not None:
            report['genes_mad_zero_scaled_by_sd'] = report.get('genes_mad_zero_scaled_by_sd', 0) + int((flat & (mad > 0)).sum())
            report['genes_without_spread_set_to_zero'] = report.get('genes_without_spread_set_to_zero', 0) + int((mad == 0).sum())
    return out
