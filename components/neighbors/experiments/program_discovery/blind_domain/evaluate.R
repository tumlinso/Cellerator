# Offline scoring only. Run after the fits for every arm have been frozen.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L) stop("Usage: evaluate.R CASE_ROOT EVIDENCE_DIR")
root <- args[1L]
output <- args[2L]
dir.create(output, recursive = TRUE, showWarnings = FALSE)
seeds <- c(17317L, 39119L, 58403L)
percents <- c(10L, 2L)
models <- c(context_first = "predictions", module_first = "module",
            ridge_adjusted = "adjusted", ridge_unadjusted = "unadjusted")
cases <- expand.grid(seed = seeds, percent = percents, arm = c("matched", "sham"),
                     stringsAsFactors = FALSE)
case_path <- function(seed, percent, arm) {
  path <- file.path(root, sprintf("s%d_p%02d", seed, percent))
  if (arm == "sham") path <- file.path(path, "sham")
  path
}
fit_paths <- function(path) file.path(path, "fit", paste0(models, ".rds"))
for (i in seq_len(nrow(cases))) {
  path <- do.call(case_path, as.list(cases[i, ]))
  stopifnot(all(file.exists(fit_paths(path))))
}

# Sum precision * increments in recall, grouping tied scores before taking
# a step. A constant score gives exactly the label's prevalence.
average_precision <- function(score, label) {
  stopifnot(is.logical(label), any(label), length(label) == length(score))
  o <- order(score, decreasing = TRUE)
  ends <- cumsum(rle(score[o])$lengths)
  tp <- cumsum(label[o])[ends]
  sum(diff(c(0, tp)) * (tp / ends)) / sum(label)
}
mean_if_any <- function(x) if (length(x)) mean(x) else NA_real_
write_rows <- function(rows, name) {
  write.table(do.call(rbind, rows), file.path(output, paste0(name, ".tsv")),
              row.names = FALSE, quote = FALSE, sep = "\t", na = "NA")
}

# A separate test of the value of actually reading a tile. Use the same
# focal-only ridge for every method, with depth and every visible gene. Fit a
# residual predictor from the selected tile to each reporter on training cells.
# When a reporter belongs to the tile, exclude its own value from every read.
# Labels and query reporters enter only the final scoring; keep each model's
# proposed tile and opening decisions fixed.
prepare_readout <- function(train, query) {
  depth_basis <- splines::ns(log(train$exposure), df = 5)
  x <- cbind(train$x, depth_basis)
  xq <- cbind(query$x, predict(depth_basis, log(query$exposure)))
  mu <- colMeans(x)
  sigma <- pmax(apply(x, 2L, sd), .05)
  x <- scale(x, mu, sigma)
  xq <- scale(xq, mu, sigma)
  center <- colMeans(train$y)
  y <- sweep(train$y, 2L, center)
  gram <- crossprod(x)
  diag(gram) <- diag(gram) + nrow(x) * .05
  beta <- solve(gram, crossprod(x, y))
  list(train_residual = y - x %*% beta, query_base = sweep(xq %*% beta, 2L, center, "+"))
}
read_gain <- function(readout, y, selected, reporters) {
  base <- readout$query_base[, reporters, drop = FALSE]
  full <- base
  for (j in seq_along(reporters)) {
    g <- reporters[j]
    allowed <- setdiff(selected, g)
    if (!length(allowed)) next
    reads <- readout$train_residual[, allowed, drop = FALSE]
    gram <- crossprod(reads)
    # Ridge at five percent of each read's training residual sum of squares.
    diag(gram) <- diag(gram) + .05 * pmax(diag(gram), nrow(reads) * .05^2)
    beta <- solve(gram, crossprod(reads, readout$train_residual[, g]))
    query_reads <- y[, allowed, drop = FALSE] - readout$query_base[, allowed, drop = FALSE]
    full[, j] <- base[, j] + drop(query_reads %*% beta)
  }
  observed <- y[, reporters, drop = FALSE]
  (observed - pmax(base, 0))^2 - (observed - pmax(full, 0))^2
}

domains <- panels <- readouts <- fixtures <- list()
for (i in seq_len(nrow(cases))) {
  key <- cases[i, , drop = FALSE]
  path <- do.call(case_path, as.list(key))
  train <- readRDS(file.path(path, "train.rds"))
  query <- readRDS(file.path(path, "test_x.rds"))
  observed <- readRDS(file.path(path, "test_y.rds"))
  truth <- readRDS(file.path(path, "truth.rds"))
  y <- observed$y
  ids <- query$id
  truth_rows <- match(ids, truth$cells$id)
  cell <- truth$cells[truth_rows, , drop = FALSE]
  bio <- match(truth$biology_genes, colnames(y))
  bg <- match(truth$background_genes, colnames(y))
  bio_spike <- truth$biology_spike[truth_rows, , drop = FALSE]
  bg_spike <- truth$background_spike[truth_rows, , drop = FALSE]
  stopifnot(identical(ids, observed$id), identical(ids, cell$id),
            identical(query$donor, cell$donor), identical(colnames(train$y), colnames(y)),
            all(!is.na(c(bio, bg))), length(intersect(bio, bg)) == 0L,
            identical(key$arm, truth$arm), truth$seed == key$seed,
            truth$fraction == key$percent / 100, !anyDuplicated(ids))
  fixture_metrics <- truth$diagnostics
  fixtures[[length(fixtures) + 1L]] <- cbind(key[rep(1L, nrow(fixture_metrics)), ], fixture_metrics)
  readout <- prepare_readout(train, query)
  for (method in names(models)) {
    pred <- readRDS(file.path(path, "fit", paste0(models[[method]], ".rds")))
    s <- pred$selected
    opened <- pred$open
    stopifnot(identical(ids, pred$id), !anyDuplicated(s), !anyNA(s),
              all(s == as.integer(s)), all(s >= 1L & s <= ncol(y)), length(s) <= 16L,
              length(opened) == length(ids), is.logical(opened), !anyNA(opened),
              length(pred$score) == length(ids), !anyNA(pred$score),
              length(s) > 0L || !any(opened))
    for (field in c("base", "full", "routed")) {
      stopifnot(identical(dim(pred[[field]]), c(length(ids), length(s))),
                all(is.finite(pred[[field]])))
    }
    if (length(s)) {
      stopifnot(all(abs(pred$routed[opened, ] - pred$full[opened, ]) < 1e-8),
                all(abs(pred$routed[!opened, ] - pred$base[!opened, ]) < 1e-8))
      panels[[length(panels) + 1L]] <- data.frame(key[rep(1L, length(s)), ], method,
        slot = seq_along(s), target = colnames(y)[s],
        label = ifelse(s %in% bio, "state_plant", ifelse(s %in% bg, "depth_plant", "original")))
    }
    bs <- bio %in% s
    ts <- bg %in% s
    improvement <- (y[, s, drop = FALSE] - pred$base)^2 - (y[, s, drop = FALSE] - pred$full)^2
    # Restrict the audit to the twelve predeclared reporter genes. Each fit
    # uses distinct inputs and one training reporter, independently of its role.
    rg <- read_gain(readout, y, s, c(bio, bg))
    row_groups <- split(seq_along(ids), cell$donor)
    for (specimen in names(row_groups)) {
      r <- row_groups[[specimen]]
      is_bio <- cell$biology[r]
      is_bg <- cell$background[r]
      yes <- opened[r]
      yes_id <- r[yes]
      no_id <- r[!yes]
      rowkey <- data.frame(key, method, specimen)
      domains[[length(domains) + 1L]] <- data.frame(rowkey,
        cells = length(r), opens = sum(yes), panel = length(s),
        bio_genes = sum(bs), bg_genes = sum(ts), other_genes = sum(!s %in% c(bio, bg)),
        bio_cells = sum(is_bio), bg_cells = sum(is_bg), both_cells = sum(is_bio & is_bg),
        bio_open = sum(is_bio & yes), bg_open = sum(is_bg & yes),
        both_open = sum(is_bio & is_bg & yes), neither_open = sum(!is_bio & !is_bg & yes),
        bio_ap = average_precision(pred$score[r], is_bio),
        bg_ap = average_precision(pred$score[r], is_bg),
        exposure_bio_ap = average_precision(query$exposure[r], is_bio),
        exposure_bg_ap = average_precision(query$exposure[r], is_bg),
        bio_pairs = sum(is_bio) * length(bio), bio_pairs_in = sum(is_bio & yes) * sum(bs),
        bio_pairs_closed = sum(is_bio & !yes) * length(bio),
        bio_pairs_absent_from_open_panel = sum(is_bio & yes) * sum(!bs),
        bg_pairs = sum(is_bg) * length(bg), bg_pairs_in = sum(is_bg & yes) * sum(ts),
        bio_spikes = sum(bio_spike[r, ] > 0), bio_spikes_in = sum(bio_spike[yes_id, bs, drop = FALSE] > 0),
        bg_spikes = sum(bg_spike[r, ] > 0), bg_spikes_in = sum(bg_spike[yes_id, ts, drop = FALSE] > 0),
        bio_mass = sum(bio_spike[r, ]), bio_mass_in = sum(bio_spike[yes_id, bs, drop = FALSE]),
        bg_mass = sum(bg_spike[r, ]), bg_mass_in = sum(bg_spike[yes_id, ts, drop = FALSE]),
        panel_nonzero_in = sum(y[yes_id, s, drop = FALSE] > 0),
        panel_entries_in = length(yes_id) * length(s),
        selected_gain_open = mean_if_any(improvement[yes_id, , drop = FALSE]),
        selected_gain_closed = mean_if_any(improvement[no_id, , drop = FALSE]))
      for (reporter in c("state_plant", "depth_plant")) {
        cols <- if (reporter == "state_plant") seq_along(bio) else length(bio) + seq_along(bg)
        gain <- rowMeans(rg[r, cols, drop = FALSE])
        active <- if (reporter == "state_plant") cell$biology_inserted[r] else is_bg
        readouts[[length(readouts) + 1L]] <- data.frame(rowkey, reporter,
          gain_all_open = mean(gain), gain_routed = mean(gain * yes),
          gain_if_read_open_cells = mean_if_any(gain[yes]),
          gain_if_read_closed_cells = mean_if_any(gain[!yes]),
          gain_if_read_active_closed = mean_if_any(gain[active & !yes]),
          active_closed_cells = sum(active & !yes))
      }
    }
  }
}
write_rows(domains, "domain")
write_rows(readouts, "read_value")
write_rows(panels, "panels")
write_rows(fixtures, "matches")
