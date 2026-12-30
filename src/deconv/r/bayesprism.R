# BayesPrism (Chu et al. 2022, Nat Cancer) llamado desde deconv.metodos.BayesPrism.
# Uso: Rscript bayesprism.R <dir> <rlib> <n_cores>
# <dir> tiene sc.mtx (células × genes), genes.csv, tipos.csv y bulk.csv (muestras × genes); escribe theta.csv.
# Sin estados celulares (estado = tipo), sin tipo "maligno"; se sacan genes de mitocondria y cloroplasto (ATMG/ATCG)
# y genes sin conteos en la referencia. theta final por tipo = fracción de lecturas (ARN) de cada tipo.
args <- commandArgs(trailingOnly = TRUE)
d <- args[1]
if (length(args) >= 2 && nzchar(args[2])) .libPaths(c(args[2], .libPaths()))
n_cores <- if (length(args) >= 3) as.integer(args[3]) else 8L
suppressMessages({library(Matrix); library(BayesPrism)})

x <- as(readMM(file.path(d, "sc.mtx")), "CsparseMatrix")
colnames(x) <- read.csv(file.path(d, "genes.csv"))$gen
rownames(x) <- paste0("c", seq_len(nrow(x)))
tipos <- read.csv(file.path(d, "tipos.csv"))$tipo
bk <- as.matrix(read.csv(file.path(d, "bulk.csv"), row.names = 1, check.names = FALSE))

genes <- intersect(colnames(x), colnames(bk))
genes <- genes[!grepl("^AT[MC]G", genes)]
genes <- genes[Matrix::colSums(x[, genes]) > 0]
p <- new.prism(reference = as.matrix(x[, genes]), mixture = bk[, genes, drop = FALSE],
               input.type = "count.matrix", cell.type.labels = tipos, cell.state.labels = tipos,
               key = NULL, outlier.cut = 0.01, outlier.fraction = 0.1)
res <- run.prism(prism = p, n.cores = n_cores)
theta <- get.fraction(bp = res, which.theta = "final", state.or.type = "type")
write.csv(theta, file.path(d, "theta.csv"))
cat(nrow(theta), "muestras x", ncol(theta), "tipos,", length(genes), "genes\n")
