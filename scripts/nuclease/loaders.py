"""Dataset loaders for job_process.py (runs on the Colab VM). Every sample / guide assignment comes from the deposited
annotation (Seurat metadata, h5ad obs, guide tables); nothing is inferred from expression."""
import re
from pathlib import Path
import numpy as np, pandas as pd
import scipy.sparse as sp
from sc_effects import need


class GeneMap:
    """gene symbol -> Ensembl id: Replogle K562 names first, then HGNC approved, then unique HGNC previous symbols"""
    def __init__(self, inp):
        r = pd.read_csv(Path(inp) / 'replogle_k562_gene_names.tsv', sep='\t')
        r = r[~r.gene_name.duplicated(keep=False)]
        h = pd.read_csv(Path(inp) / 'hgnc_symbol_map.tsv', sep='\t', dtype=str)
        self.hgnc = h
        m = {}
        for how in ['prev_symbol', 'approved']:
            q = h[h['how'] == how]; n = q.groupby('query').ensembl_gene.nunique()
            m.update(q[q['query'].isin(n[n == 1].index)].drop_duplicates('query').set_index('query').ensembl_gene.to_dict())
        m.update(dict(zip(r.gene_name, r.gene_id)))
        self.m = m
        ap = h[h['how'] == 'approved']
        self.approved = dict(zip(ap['query'], ap.ensembl_gene))
        self.replogle = dict(zip(r.gene_name, r.gene_id))

    def one(self, s):
        s = str(s)
        if re.fullmatch(r'ENSG\d{11}(\.\d+)?', s): return s.split('.')[0]    # reference features without a symbol carry the id itself
        return self.m.get(s, '')

    def many(self, symbols):
        """array of ids for a gene axis; when several symbols reach the same id only the best-ranked one keeps it
        (Replogle name > approved symbol > previous symbol)"""
        ids = np.array([self.one(s) for s in symbols], dtype=object)
        rank = np.array([0 if str(s).split('.')[0] == i or self.replogle.get(str(s)) == i else 1 if self.approved.get(str(s)) == i else 2 for s, i in zip(symbols, ids)])
        order = np.lexsort((np.arange(len(ids)), rank)); seen = set()
        for k in order:
            if not ids[k]: continue
            if ids[k] in seen: ids[k] = ''
            else: seen.add(ids[k])
        return ids


def read_seurat_export(d):
    """flat files written by the probe job's R export: (cells x genes CSR, gene symbols, metadata indexed like the matrix)"""
    d = Path(d); a = d / 'RNA'
    nf, nc, nnz = (int(x) for x in (a / 'dim.txt').read_text().split())
    x = np.fromfile(a / 'x.i32', dtype=np.int32); i = np.fromfile(a / 'i.i32', dtype=np.int32); p = np.fromfile(a / 'p.f64', dtype=np.float64).astype(np.int64)
    need(len(x) == nnz and len(i) == nnz and len(p) == nc + 1 and p[-1] == nnz, f'{d}: export inconsistent')
    X = sp.csc_matrix((x, i, p), shape=(nf, nc)).T.tocsr()
    genes = np.array((a / 'features.txt').read_text().rstrip('\n').split('\n'), dtype=object)
    cells = (a / 'cells.txt').read_text().rstrip('\n').split('\n')
    meta = pd.read_csv(d / 'meta.tsv.gz', sep='\t', low_memory=False).set_index('cell')
    need(len(genes) == nf and len(cells) == nc and meta.index.is_unique and set(cells) <= set(meta.index), f'{d}: names inconsistent')
    return X, genes, meta.loc[cells].reset_index()


def stack_by_gene(parts):
    """concatenate (X, genes, cells) blocks on the union of gene symbols; genes absent from a block get zero counts"""
    union = sorted(set().union(*[set(g) for _, g, _ in parts])); pos = {g: j for j, g in enumerate(union)}
    mats, cells = [], []
    for X, g, c in parts:
        need(len(set(g)) == len(g), 'duplicate gene symbols within a block')
        X = X.tocsr(); col = np.array([pos[s] for s in g], dtype=np.int32)
        M = sp.csr_matrix((X.data.copy(), col[X.indices], X.indptr), shape=(X.shape[0], len(union))); M.sort_indices()
        mats.append(M); cells.append(c)
    return sp.vstack(mats).tocsr(), np.array(union, dtype=object), pd.concat(cells, ignore_index=True)
