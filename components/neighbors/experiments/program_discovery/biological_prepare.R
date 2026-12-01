suppressPackageStartupMessages(library(Matrix))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1L || length(args) > 3L) {
  stop("Usage: biological_prepare.R OUTPUT.rds [EMBRYO_ROOT] [CELLS_PER_SPECIMEN]")
}
output <- args[[1]]
embryo_root <- if (length(args) >= 2L) args[[2]] else "/mnt/block/embryo"
per_specimen <- if (length(args) >= 3L) as.integer(args[[3]]) else 1500L
stopifnot(!is.na(per_specimen), per_specimen > 0L)
specimens <- c(44L, 45L, 46L, 47L)
seed <- 20261128L
set.seed(seed)

meta_path <- file.path(embryo_root, "embryo_metadata", "df_cell.csv")
pattern <- paste0(",embryo_(", paste(specimens, collapse = "|"),
                  "),[^,]+,[^,]+,Fibroblasts\r?$")
records <- system2("rg", c("-N", shQuote(pattern), shQuote(meta_path)), stdout = TRUE)
stopifnot(length(records) > 0L, is.null(attr(records, "status")))
metadata <- read.csv(text = c(readLines(meta_path, n = 1L), records),
                     check.names = FALSE, colClasses = "character")
stopifnot(all(metadata$celltype_update == "Fibroblasts"))
gene_path <- file.path(embryo_root, "embryo_metadata", "df_gene.csv")
genes <- read.csv(gene_path, colClasses = "character")

sample_sets <- lapply(specimens, function(number) {
  specimen <- paste0("embryo_", number)
  path <- file.path(embryo_root, "velocity", "embryo_exon_intron_rds",
                    paste0(specimen, "_exp_exon.rds"))
  exon <- readRDS(path)
  stopifnot(inherits(exon, "dgCMatrix"), length(exon@x) > 0L)
  specimen_rows <- metadata[metadata$embryo_id == specimen, , drop = FALSE]
  stopifnot(!anyDuplicated(specimen_rows$cell_id), !anyDuplicated(colnames(exon)))
  available <- which(colnames(exon) %in% specimen_rows$cell_id & diff(exon@p) > 0L)
  stopifnot(length(available) >= per_specimen)
  selected <- sort(sample(available, per_specimen))
  counts <- t(exon[, selected, drop = FALSE])
  rows <- specimen_rows[match(rownames(counts), specimen_rows$cell_id), ,
                        drop = FALSE]
  message(specimen, " ", paste(unique(rows$day), collapse = ","),
          " sampled ", length(selected), " of ", length(available), " cells")
  rm(exon)
  invisible(gc())
  list(counts = counts, rows = rows, path = path)
})
gene_id <- colnames(sample_sets[[1]]$counts)
stopifnot(all(vapply(sample_sets, function(sample_set)
  identical(colnames(sample_set$counts), gene_id), logical(1))))
X <- do.call(rbind, lapply(sample_sets, `[[`, "counts"))
rows <- do.call(rbind, lapply(sample_sets, `[[`, "rows"))
rownames(X) <- paste(rows$embryo_id, rows$cell_id, sep = ":")
stopifnot(!anyDuplicated(rownames(X)), all(X@x >= 0), all(X@x == floor(X@x)))

fixture <- list(X = X, donor = rows$embryo_id, day = rows$day,
                batch = rows$experimental_batch, cell_id = rownames(X),
                gene_id = gene_id, gene_name = genes$gene_short_name[match(gene_id, genes$gene_id)],
                source = c(meta_path, gene_path, vapply(sample_sets, `[[`, "", "path")),
                seed = seed)
stopifnot(inherits(X, "dgCMatrix"), all(is.finite(X@x)))
temporary <- tempfile(pattern = ".fibroblasts-", tmpdir = dirname(output))
saveRDS(fixture, temporary, compress = FALSE)
stopifnot(file.rename(temporary, output))
message("Saved ", nrow(X), " cells by ", ncol(X), " genes with ", length(X@x),
        " entries to ", output)
