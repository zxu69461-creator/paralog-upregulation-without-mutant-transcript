"""Bulk arrayed knockout series (notes/nuclease.md 2.1): GEO counts -> limma-voom moderated t per knockout versus AAVS1.
Imported by job_process.py on the Colab VM; sample annotation sheets come from the GEO sample titles."""
import gzip, re, subprocess, time
from pathlib import Path
import numpy as np, pandas as pd
from sc_effects import need, digest

R_SETUP = r'''lib <- "/content/work/Rlib"; dir.create(lib, showWarnings=FALSE, recursive=TRUE); .libPaths(c(lib, .libPaths()))
codename <- sub("VERSION_CODENAME=", "", grep("^VERSION_CODENAME=", readLines("/etc/os-release"), value=TRUE))
options(HTTPUserAgent=sprintf("R/%s R (%s)", getRversion(), paste(getRversion(), R.version["platform"], R.version["arch"], R.version["os"])),
        repos=c(CRAN=paste0("https://packagemanager.posit.co/cran/__linux__/", codename, "/latest")), Ncpus=8, timeout=900)
if (!requireNamespace("BiocManager", quietly=TRUE)) install.packages("BiocManager", lib=lib, quiet=TRUE)
for (p in c("limma", "edgeR")) if (!requireNamespace(p, quietly=TRUE)) BiocManager::install(p, lib=lib, update=FALSE, ask=FALSE, quiet=TRUE)
stopifnot(requireNamespace("limma", quietly=TRUE), requireNamespace("edgeR", quietly=TRUE))
'''

def install_r(work, log):
    p = Path(work) / 'setup_limma.R'; p.write_text(R_SETUP)
    r = subprocess.run(['Rscript', str(p)], capture_output=True, text=True)
    log('limma setup rc', r.returncode, r.stderr[-800:]); need(r.returncode == 0, 'could not install limma/edgeR')

def read_counts(path):
    skip = 0
    with gzip.open(path, 'rt') as f:
        while f.readline().startswith('#'): skip += 1
    d = pd.read_csv(path, sep='\t', skiprows=skip)
    ann = ['Geneid', 'Chr', 'Start', 'End', 'Strand', 'Length']; need(list(d.columns[:6]) == ann, f'unexpected columns {list(d.columns[:8])}')
    d = d[~d.Geneid.str.contains('_PAR_Y')]
    ids = d.Geneid.str.split('.').str[0]; need(ids.is_unique, 'duplicate gene ids after removing versions')
    m = d.iloc[:, 6:]; m.columns = [re.sub(r'\.dedup\.bam$', '', c.split('/')[-1]) for c in m.columns]; need(m.columns.is_unique, 'duplicate sample columns')
    m.index = ids.values
    return m

def run(counts_path, sheet_path, outdir, dataset, script_dir, work, hgnc, replogle, log):
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True); w = Path(work) / ('bulk_' + dataset); w.mkdir(exist_ok=True)
    m = read_counts(counts_path); sheet = pd.read_csv(sheet_path, sep='\t')
    miss = [s for s in sheet['sample'] if s not in m.columns]; need(not miss, f'{dataset}: samples missing from the count table: {miss[:6]}')
    extra = [c for c in m.columns if c not in set(sheet['sample'])]
    m = m[sheet['sample']]; need(m.shape[1] == len(sheet) and (m.values >= 0).all() and m.values.sum() > 0, 'empty or negative counts')
    m.to_csv(w / 'counts.tsv', sep='\t', index_label='gene'); sheet.to_csv(w / 'sheet.tsv', sep='\t', index=False)
    r = subprocess.run(['Rscript', str(Path(script_dir) / 'bulk_voom.R'), str(w / 'counts.tsv'), str(w / 'sheet.tsv'), str(w)], capture_output=True, text=True)
    log(r.stdout[-600:], r.stderr[-800:]); need(r.returncode == 0, f'{dataset}: limma failed')
    t = pd.read_csv(w / 't.tsv', sep='\t').set_index('gene'); lf = pd.read_csv(w / 'logfc.tsv', sep='\t').set_index('gene'); g = pd.read_csv(w / 'genes_r.tsv', sep='\t').set_index('gene')
    need(list(t.index) == list(lf.index) == list(g.index) and np.isfinite(t.values).all(), 'limma outputs inconsistent')
    ens2sym = hgnc[hgnc['how'] == 'approved'].drop_duplicates('ensembl_gene').set_index('ensembl_gene').symbol_current.to_dict()
    sym2ens = {}
    for how in ['prev_symbol', 'approved']:                                   # approved symbols override previous ones
        q = hgnc[hgnc['how'] == how]
        n = q.groupby('query').ensembl_gene.nunique(); sym2ens.update(q[q['query'].isin(n[n == 1].index)].drop_duplicates('query').set_index('query').ensembl_gene.to_dict())
    rows = []
    nrep = sheet.target.value_counts().to_dict()
    for tg in t.columns:
        e = sym2ens.get(tg, '')
        r_ = dict(perturbation_id=f'{dataset}|{tg}', target_symbol=tg, target_ensembl=e, modality='nuclease', cell_type='primary human CD4+ T cells', condition=dataset,
                  n_cells=int(nrep[tg]), n_replicates=int(nrep[tg]), on_target_effect=np.nan, on_target_z=np.nan, control_class='targeting', ge40_cells=False, reference_control='AAVS1')
        if e in t.index: r_['on_target_effect'] = float(2 ** lf.loc[e, tg]); r_['on_target_z'] = float(t.loc[e, tg]); r_['on_target_ctrl_mean_cpm'] = float(g.loc[e, 'mean_cpm_ctrl'])
        rows.append(r_)
    rows = pd.DataFrame(rows); need(len(rows) >= 20, f'{dataset}: only {len(rows)} knockouts')
    genes = pd.DataFrame(dict(ensembl_gene=t.index, symbol=[ens2sym.get(x, '') for x in t.index], mean_umi_ctrl=g.mean_cpm_ctrl.values,
                              frac_ctrl_cells_detected=g.frac_ctrl_detected.values, in_replogle_k562=[x in replogle for x in t.index]))
    E = t.values.T.astype(np.float16); need(np.isfinite(E).all(), 'float16 overflow')
    np.save(outdir / 'effect_f16.npy', E); rows.to_csv(outdir / 'rows.tsv', sep='\t', index=False); genes.to_csv(outdir / 'genes.tsv', sep='\t', index=False)
    qc = dict(samples=int(len(sheet)), count_columns_not_used=extra[:120], n_count_columns_not_used=len(extra), donors=sheet.donor.value_counts().to_dict(),
              controls=int((sheet.target == 'AAVS1').sum()), genes_input=int(m.shape[0]), genes_kept=int(len(genes)), median_library_size=float(g.libsize_median.iloc[0]),
              targets=int(len(rows)), unmapped_targets=sorted(rows[rows.target_ensembl == ''].target_symbol), replicates_per_target={str(k): int(v) for k, v in rows.n_replicates.value_counts().items()},
              on_target_remaining_median=float(rows.on_target_effect.median()), on_target_t_negative_share=float((rows.on_target_z.dropna() < 0).mean()),
              mean_umi_ctrl_column='mean CPM across AAVS1 samples (bulk)', limma_log=r.stdout[-500:])
    log(dataset, E.shape, {k: qc[k] for k in ['samples', 'controls', 'genes_kept', 'targets', 'unmapped_targets', 'on_target_remaining_median', 'on_target_t_negative_share']})
    return dict(job='process_bulk', dataset=dataset, finished=time.strftime('%F %T %Z'), qc=qc, shape=list(E.shape),
                params=dict(filter='genes with CPM >= 1 in at least 6 samples', normalisation='TMM', model='~ donor + target, AAVS1 reference', statistic='eBayes moderated t'),
                outputs={f: dict(bytes=(outdir / f).stat().st_size, md5=digest(outdir / f)[0], sha256=digest(outdir / f)[1]) for f in ['effect_f16.npy', 'rows.tsv', 'genes.tsv']})
