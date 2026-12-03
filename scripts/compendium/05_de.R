# limma-voom for each contrast listed in the manifest (gse, file, n_ko, n_ctrl); counts file: a4_gene_index + knockout columns then control columns.
suppressPackageStartupMessages({library(limma); library(edgeR)})
args <- commandArgs(TRUE); man <- read.delim(args[1], stringsAsFactors = FALSE); out <- list()
for (i in seq_len(nrow(man))) {
  m <- man[i, ]; d <- read.delim(m$file, check.names = FALSE); g <- d$a4_gene_index; y <- as.matrix(d[, -1])
  grp <- factor(c(rep("ko", m$n_ko), rep("ctrl", m$n_ctrl)), levels = c("ctrl", "ko"))
  dge <- DGEList(y); keep <- rowSums(cpm(dge) >= 1) >= min(m$n_ko, m$n_ctrl)
  if (sum(keep) < 500 || any(colSums(y) < 1e5)) next
  dge <- calcNormFactors(dge[keep, , keep.lib.sizes = FALSE]); des <- model.matrix(~grp)
  # adaptive.span explicit: limma >= 3.66 defaults to TRUE, earlier versions to FALSE (different precision weights)
  fit <- eBayes(lmFit(voom(dge, des, adaptive.span = TRUE), des)); tt <- topTable(fit, coef = 2, number = Inf, sort.by = "none")
  out[[length(out) + 1]] <- data.frame(gse = m$gse, a4_gene_index = g[keep], logfc = tt$logFC, ave_expr = tt$AveExpr, t = tt$t, p = tt$P.Value, fdr = tt$adj.P.Val)
}
write.table(do.call(rbind, out), args[2], sep = "\t", quote = FALSE, row.names = FALSE)
