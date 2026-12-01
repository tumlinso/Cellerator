# The oracles use disclosed labels. They diagnose the information available
# for routing after the blinded prediction has been frozen.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2L) {
  stop("Usage: oracle.R OUTPUT.tsv MATCHED_CASE_DIR [MATCHED_CASE_DIR ...]")
}

rank_against <- function(values, reference) {
  sorted <- sort(reference)
  below <- findInterval(values, sorted, left.open = TRUE)
  at_or_below <- findInterval(values, sorted)
  (below + at_or_below) / (2 * length(sorted))
}

# End every sweep step at a tie boundary. All cells with one score receive
# the same routing decision, including tied zeros in the visible expression.
threshold_sweep <- function(score, active) {
  ordered <- order(score, decreasing = TRUE)
  distinct_ends <- cumsum(rle(score[ordered])$lengths)
  list(n = distinct_ends,
       positives = cumsum(active[ordered])[distinct_ends],
       threshold = score[ordered[distinct_ends]])
}

choose_threshold <- function(score, active) {
  ranks <- threshold_sweep(score, active)
  f1 <- 2 * ranks$positives / (ranks$n + sum(active))
  best <- which.max(f1)
  list(threshold = ranks$threshold[best], f1 = f1[best])
}

ranking_quality <- function(score, active) {
  positives <- sum(active)
  negatives <- length(active) - positives
  ranks <- threshold_sweep(score, active)
  auc <- if (positives && negatives) {
    (sum(rank(score)[active]) - positives * (positives + 1) / 2) / (positives * negatives)
  } else NA_real_
  average_precision <- if (positives) {
    sum(diff(c(0, ranks$positives)) * ranks$positives / ranks$n) / positives
  } else NA_real_
  c(auc = auc, average_precision = average_precision)
}

evaluate <- function(directory) {
  training <- readRDS(file.path(directory, "train.rds"))
  query <- readRDS(file.path(directory, "test_x.rds"))
  truth <- readRDS(file.path(directory, "truth.rds"))
  train_rows <- match(training$id, truth$cells$id)
  query_rows <- match(query$id, truth$cells$id)
  stopifnot(truth$arm == "matched", !anyNA(c(train_rows, query_rows)),
            identical(training$donor, truth$cells$donor[train_rows]),
            identical(query$donor, truth$cells$donor[query_rows]),
            !length(intersect(training$donor, query$donor)),
            identical(truth$cells$biology, truth$cells$biology_inserted))

  drivers <- truth$feature_map$column[truth$feature_map$role == "biology_driver"]
  stopifnot(length(drivers) == 2L, all(drivers %in% colnames(training$x)),
            identical(colnames(query$x), colnames(training$x)))
  true_driver_score <- function(x) {
    first <- rank_against(x[, drivers[1L]], training$x[, drivers[1L]])
    second <- rank_against(x[, drivers[2L]], training$x[, drivers[2L]])
    pmin(first, second)
  }
  routes <- list(
    known_biology_drivers = list(
      features = paste(drivers, collapse = "+"),
      train = true_driver_score(training$x), test = true_driver_score(query$x),
      active = truth$cells$biology, other = truth$cells$background,
      spike = truth$biology_spike),
    technical_exposure = list(
      features = "exposure", train = training$exposure, test = query$exposure,
      active = truth$cells$background, other = truth$cells$biology,
      spike = truth$background_spike)
  )

  results <- lapply(names(routes), function(name) {
    route <- routes[[name]]
    frozen <- choose_threshold(route$train, route$active[train_rows])
    open <- route$test >= frozen$threshold
    active <- route$active[query_rows]
    other <- route$other[query_rows]
    spike <- route$spike[query_rows, , drop = FALSE]
    stopifnot(identical(active, rowSums(spike) > 0))
    one_specimen <- function(donor) {
      rows <- if (donor == "pooled") rep(TRUE, nrow(query$x)) else query$donor == donor
      retained <- rows & open
      actual <- sum(rows & active)
      correct <- sum(retained & active)
      opened <- sum(retained)
      score <- ranking_quality(route$test[rows], active[rows])
      data.frame(seed = truth$seed, fraction = truth$fraction,
                 oracle = name, features = route$features, donor,
                 threshold = frozen$threshold, train_f1 = frozen$f1,
                 cells = sum(rows), actual, opened, correct,
                 other_only_open = sum(retained & !active & other),
                 precision = if (opened) correct / opened else NA_real_,
                 recall = if (actual) correct / actual else NA_real_,
                 auc = score[["auc"]], average_precision = score[["average_precision"]],
                 spike_entries = sum(spike[rows, , drop = FALSE] > 0),
                 spike_entries_in = sum(spike[retained, , drop = FALSE] > 0),
                 spike_mass = sum(spike[rows, , drop = FALSE]),
                 spike_mass_in = sum(spike[retained, , drop = FALSE]))
    }
    do.call(rbind, lapply(c("pooled", unique(query$donor)), one_specimen))
  })
  do.call(rbind, results)
}

results <- do.call(rbind, lapply(args[-1L], evaluate))
write.table(results, args[1L], sep = "\t", row.names = FALSE, quote = FALSE)
