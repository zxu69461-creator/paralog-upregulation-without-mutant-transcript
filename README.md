# Paralog upregulation after gene loss in mammals does not require a mutant transcript

Analysis code and result tables for the manuscript of the same title (Xu, Cheng, Chen, Luo, Guo and Zhu).

The study measures how often paralogs of a knocked-out gene are upregulated in 3,958 public mouse knockout RNA-seq series, determines
from the sequencing reads of 1,254 series whether the targeted transcript is lost, lacks exons or is intact, and compares knockouts
that have lost the transcript with knockouts that retain a mutant one. In human cells it applies the same measure to nine CRISPR
interference Perturb-seq screens and compares Cas9 nuclease knockout with CRISPR interference for the same gene pairs in the same
cell type.

## Contents

| Path | What it holds |
|---|---|
| `scripts/compendium/` | Assembly of the knockout comparisons: ARCHS4 and MGI metadata, the frame of candidate series, the two reading passes of each GEO record by a large language model (the fixed instruction is in `03_reader.py`), their merge into contrasts, and limma-voom differential expression |
| `scripts/01`–`13` | The analyses, in run order (below) |
| `scripts/reads/` | Transcript status of the targeted gene from deposited reads: run plans, the cloud job that reads and aligns the reads of each sample (`vm_reads_job.py`, `kpanel.c`), normalisation, the classification rules (`10_classify.py`) and their validation |
| `scripts/crispri/` | Processing of the CRISPR interference screens into perturbation-by-gene profiles and the frequency of upregulated paralogs by identity class |
| `scripts/nuclease/` | Processing of the Cas9 nuclease datasets and the gene-wise scale shared by both arms of the matched comparison |
| `scripts/lib/` | Shared code: the gene-wise transformation and within-perturbation ranks, target–paralog observations, the bootstrap over targets |
| `scripts/16`–`20` | Additional files of the manuscript, sample source of each series, the summaries behind the recurrence figure, and the matched reference of the CD4+ T cell screen |
| `scripts/rdata/proj.py` | A minimal stand-in for the authors' provenance helper: results go to `db/tadapt.duckdb` |
| `results/` | Result tables as tab-separated files, and the four additional files of the manuscript |

## Analyses

| Script | Analysis | Result tables |
|---|---|---|
| 01 | Target–paralog observations in the mouse knockout series; frequency of paralogs in the top 5% by protein identity class, with the matched reference | `x_excess_by_dataset` |
| 03 | Classes of allele description (fixed text rules on MGI allele records) | — |
| 11 | Read-based comparison of transcript-lost and transcript-retaining knockouts, with the sensitivity analyses specified beforehand | `d1r_groups`, `d1r_excess`, `d1r_contrast`, `d1r_leave_one_target_out` |
| 12 | Exploratory analyses by residual level of the target transcript and without *Actb* | `d1r_posthoc`, `d1r_without_actb` |
| 13 | Nine CRISPR interference screens by identity class; recurrence of pairs across screens | `crispri_atlas_gradient`, `crispri_recurrence`, `crispri_recurrent_pairs` |
| 10 | Matched comparison of nuclease knockout and CRISPR interference, with components and sensitivity analyses | `d3x_results`, `d3x_pairs` |
| 20 | Matched reference of the CD4+ T cell screen by identity class | `cd4t_matched_reference` |
| 17 | Sample source of each knockout series; frequency by source; series-level summary | `ko_gradient_by_source`, `ko_series_level`, `ko_source_counts` |
| 18 | Held-out screens by number of other screens, areas under the curve, pairs by number of screens against independence | `crispri_recurrence_dose`, `crispri_recurrence_roc`, `crispri_recurrence_roc_curves`, `crispri_hit_count_dist` |
| reads/10, reads/11 | Transcript status of each series; false-positive rate from random splits of the control samples | `reads_series_status`, `reads_null_calibration` |

Scripts 02, 04–09 hold supporting and exploratory analyses that preceded the read-based comparison (comparison by allele
description, an earlier form of the matched comparison, checks of the processed nuclease datasets).

Figure-drawing scripts are not included; every number shown in the figures is in `results/`.

## Data

All inputs are public. Paths in the scripts are relative to the repository root (`data/`, `work/`, `db/`).

- Mouse RNA-seq gene counts and sample descriptions: ARCHS4 (mouse, release of 6 November 2026), https://archs4.org; series records from GEO; reads from the Sequence Read Archive (accessions of all series in `results/Additional_file_2.csv`)
- Alleles: Mouse Genome Informatics, https://www.informatics.jax.org
- Paralogs and protein identities: Ensembl Compara (archive of June 2026), https://www.ensembl.org
- CRISPR interference screens: Replogle et al. 2022 (https://doi.org/10.25452/figshare.plus.20029387), Nadig et al. 2025 (GEO GSE264667), Huang et al. 2025 (X-Atlas/Orion, https://huggingface.co/datasets/Xaira-Therapeutics/X-Atlas-Orion), Nourreddine et al. 2026 (https://doi.org/10.25452/figshare.plus.27261219), Zhu et al. 2026
- Nuclease datasets: GEO GSE256096, GSE171677, GSE271788 and GSE274751; https://zenodo.org/records/20722064; ENCODE CRISPR RNA-seq, https://www.encodeproject.org

## Environment

Python 3.12 or later with the packages in `requirements.txt`; R 4.4 or later with `limma` and `edgeR`; SRA Toolkit 3.4.1 and
HISAT2 2.2.3 for the read-level analysis. The reading of GEO records used Claude Haiku 5.5 (model `claude-haiku-5-5`) through the
Claude Code command line. Run the scripts from the repository root, for example `python3 scripts/11_D1r_reads.py`.

## License

MIT (see `LICENSE`).
