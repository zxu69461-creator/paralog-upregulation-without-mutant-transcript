#!/usr/bin/env python3
"""Colab probe (tadapt lane B): read only the structure of the KOLF2.1J genome-scale CRISPRi h5ad (figshare+ 27261219,
file 64650261, 189 GB) over HTTP range requests, to see whether it holds raw counts, batch labels and control cells."""
import os, shutil, json
import fsspec, h5py, numpy as np

URL = 'https://ndownloader.figshare.com/files/64650261'
print('disk', shutil.disk_usage('/content'), flush=True)
fs = fsspec.filesystem('http', block_size=2 ** 20, cache_type='blockcache') if False else fsspec.filesystem('http')
f = fs.open(URL, block_size=2 ** 22, cache_type='readahead')
h = h5py.File(f, 'r')
print('keys', list(h.keys()), dict(h.attrs), flush=True)


def desc(g, name, depth=0):
    if isinstance(g, h5py.Dataset):
        print('  ' * depth + name, g.shape, g.dtype, g.chunks, g.compression, flush=True)
    else:
        print('  ' * depth + name + '/', dict(g.attrs), flush=True)
        if depth < 2:
            for k in list(g.keys())[:60]: desc(g[k], k, depth + 1)


for k in h.keys(): desc(h[k], k)
X = h['X']
if isinstance(X, h5py.Group):
    d = X['data'][:4000]; print('X data sample', d[:20], 'integer', bool(np.allclose(d, np.round(d))), d.min(), d.max())
    ip = X['indptr'][:6]; print('indptr', ip)
else:
    d = X[:200]; print('X dense sample integer', bool(np.allclose(d, np.round(d))), d.max())
for k in h['obs'].keys():
    o = h['obs'][k]
    if isinstance(o, h5py.Group):
        c = o['categories'][:]; print('obs cat', k, len(c), [x for x in c[:8]], 'codes', o['codes'][:8])
    elif k == '__categories':
        for kk in o.keys(): print('obs legacy cat', kk, o[kk].shape, o[kk][:8])
    else:
        print('obs', k, o.shape, o.dtype, o[:6])
for k in h['var'].keys():
    o = h['var'][k]
    if isinstance(o, h5py.Group): print('var cat', k, len(o['categories']), o['categories'][:4])
    elif k != '__categories': print('var', k, o.shape, o.dtype, o[:5])
print('PROBE DONE', flush=True)
