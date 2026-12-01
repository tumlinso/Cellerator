# Evaluate the union of (cell, gene) coordinates from several frozen routes.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L) stop("Usage: evaluate_bank.R BANK_ROOT EVIDENCE_DIR")
output <- args[2L]
dir.create(output, recursive = TRUE, showWarnings = FALSE)
rows <- list()
for (seed in c(27749L, 46093L, 70709L)) for (pct in c(10L, 2L)) for (arm in c("matched", "sham")) {
  path <- file.path(args[1L], sprintf("s%d_p%02d", seed, pct))
  if (arm == "sham") path <- file.path(path, "sham")
  query <- readRDS(file.path(path, "test_x.rds"))
  targets <- colnames(readRDS(file.path(path, "test_y.rds"))$y)
  truth <- readRDS(file.path(path, "truth.rds"))
  bank <- readRDS(file.path(path, "fit", "bank.rds"))
  query_rows <- match(query$id, truth$cells$id)
  cell <- truth$cells[query_rows, , drop = FALSE]
  stopifnot(identical(truth$arm, arm), truth$seed == seed, truth$fraction == pct / 100,
            identical(cell$id, query$id), identical(cell$donor, query$donor), length(bank) <= 8L)
  n <- length(query$id)
  included <- matrix(FALSE, n, length(targets))
  calls <- integer(n)
  slots <- integer(n)
  nominated <- integer()
  bio <- match(truth$biology_genes, targets)
  bg <- match(truth$background_genes, targets)
  stopifnot(!anyNA(c(bio, bg)))
  for (k in seq_len(8L)) {
    if (k <= length(bank)) {
      p <- bank[[k]]
      stopifnot(identical(p$id, query$id), is.logical(p$open), length(p$open) == n,
                !anyNA(p$open), !anyDuplicated(p$selected), length(p$selected) <= 16L,
                all(p$selected %in% seq_along(targets)))
      included[p$open, p$selected] <- TRUE
      calls <- calls + p$open
      slots <- slots + p$open * length(p$selected)
      nominated <- union(nominated, p$selected)
    }
    if (!k %in% c(1L, 4L, 8L)) next
    for (specimen in unique(query$donor)) {
      r <- which(query$donor == specimen)
      active_bio <- cell$biology[r]
      active_bg <- cell$background[r]
      ib <- included[r, bio, drop = FALSE]
      it <- included[r, bg, drop = FALSE]
      spb <- truth$biology_spike[query_rows[r], , drop = FALSE]
      spt <- truth$background_spike[query_rows[r], , drop = FALSE]
      rows[[length(rows) + 1L]] <- data.frame(seed, percent = pct, arm, specimen, budget = k,
        accepted = min(k, length(bank)), cells = length(r), opens_any = sum(calls[r] > 0),
        tile_reads = sum(calls[r]), gene_slots = sum(slots[r]), distinct_entries = sum(included[r, ]),
        bio_genes = sum(bio %in% nominated), bg_genes = sum(bg %in% nominated),
        bio_cells = sum(active_bio), bg_cells = sum(active_bg),
        bio_cells_with_member = sum(active_bio & rowSums(ib) > 0),
        bio_cells_all_six = sum(active_bio & rowSums(ib) == length(bio)),
        off_state_cells_with_member = sum(!active_bio & rowSums(ib) > 0),
        bg_cells_with_member = sum(active_bg & rowSums(it) > 0),
        bio_pairs = sum(active_bio) * length(bio), bio_pairs_in = sum(ib[active_bio, , drop = FALSE]),
        bg_pairs = sum(active_bg) * length(bg), bg_pairs_in = sum(it[active_bg, , drop = FALSE]),
        bio_spikes = sum(spb > 0), bio_spikes_in = sum(spb[ib] > 0),
        bg_spikes = sum(spt > 0), bg_spikes_in = sum(spt[it] > 0),
        bio_mass = sum(spb), bio_mass_in = sum(spb[ib]),
        bg_mass = sum(spt), bg_mass_in = sum(spt[it]))
    }
  }
}
write.table(do.call(rbind, rows), file.path(output, "bank.tsv"), sep = "\t",
            quote = FALSE, row.names = FALSE)
