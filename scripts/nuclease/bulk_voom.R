# limma-voom for one arrayed knockout RNA-seq series (notes/nuclease.md 2.1). Model ~ donor + target, AAVS1 = reference.
# usage: Rscript bulk_voom.R counts.tsv sample_sheet.tsv outdir      (counts: gene column then one column per sample)
.libPaths(c("/content/work/Rlib", .libPaths()))
suppressMessages({library(limma); library(edgeR)})
a <- commandArgs(trailingOnly = TRUE)
x <- read.delim(a[1], check.names = FALSE); genes <- x[[1]]; m <- as.matrix(x[, -1]); rownames(m) <- genes
sm <- read.delim(a[2], stringsAsFactors = FALSE)
stopifnot(all(sm$sample %in% colnames(m)), !anyDuplicated(sm$sample), !anyDuplicated(genes), all(m == round(m)), all(m >= 0))
m <- m[, sm$sample]
keep <- rowSums(cpm(m) >= 1) >= 6
dge <- calcNormFactors(DGEList(m[keep, ]), method = "TMM")
sm$donor <- factor(sm$donor); sm$target <- relevel(factor(sm$target), ref = "AAVS1")
design <- model.matrix(~ donor + target, data = sm)
stopifnot(qr(design)$rank == ncol(design))
v <- voom(dge, design)
fit <- eBayes(lmFit(v, design))
co <- grep("^target", colnames(design)); tg <- sub("^target", "", colnames(design)[co])
tt <- fit$t[, co, drop = FALSE]; lf <- fit$coefficients[, co, drop = FALSE]; colnames(tt) <- colnames(lf) <- tg
w <- function(d, f) write.table(data.frame(gene = rownames(d), d, check.names = FALSE), file.path(a[3], f), sep = "\t", quote = FALSE, row.names = FALSE)
w(tt, "t.tsv"); w(lf, "logfc.tsv")
cp <- cpm(dge)[, sm$target == "AAVS1", drop = FALSE]
w(data.frame(mean_cpm_ctrl = rowMeans(cp), frac_ctrl_detected = rowMeans(cp > 0), libsize_median = median(colSums(m))), "genes_r.tsv")
cat("genes kept", sum(keep), "of", length(keep), "samples", nrow(sm), "targets", length(tg), "\n")
cat("versions limma", as.character(packageVersion("limma")), "edgeR", as.character(packageVersion("edgeR")), "R", as.character(getRversion()), "\n")
