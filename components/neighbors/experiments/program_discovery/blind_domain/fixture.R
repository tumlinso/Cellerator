suppressPackageStartupMessages(library(Matrix))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 4L) {
  stop("Usage: fixture.R ORIGINAL.rds OUTPUT_DIRECTORY SEED ACTIVE_FRACTION")
}
out <- args[[2L]]
seed <- as.integer(args[[3L]])
fraction <- as.numeric(args[[4L]])
stopifnot(is.finite(seed), is.finite(fraction), fraction > 0, fraction < .2)
set.seed(seed)

fixture <- readRDS(args[[1L]])
counts <- fixture$X
donor <- fixture$donor
training <- donor %in% c("embryo_44", "embryo_46")
stopifnot(inherits(counts, "dgCMatrix"),
          identical(rownames(counts), fixture$cell_id),
          identical(colnames(counts), fixture$gene_id),
          setequal(unique(donor[!training]), c("embryo_45", "embryo_47")))
specimens <- split(seq_along(donor), donor)
ordinal <- seq_len(ncol(counts))
exposure <- unname(Matrix::rowSums(counts[, ordinal %% 4L == 1L, drop = FALSE]))
stopifnot(all(is.finite(exposure) & exposure > 0))
detection <- Matrix::colSums(counts[training, , drop = FALSE] != 0) / sum(training)
normalized <- function(genes) {
  values <- as.matrix(counts[, genes, drop = FALSE])
  dimnames(values) <- NULL
  log1p(values * (2500 / exposure))
}

# Use disjoint feature pools for exposure, visible predictors, and hidden targets.
input_genes <- sample(which(ordinal %% 4L == 2L & detection >= .25 & detection <= .85), 64L)
target_pool <- which(ordinal %% 4L %in% c(0L, 3L) & detection >= .025)
target_genes <- sample(target_pool, 512L)
x <- normalized(input_genes)
original_y <- normalized(target_genes)
colnames(x) <- sprintf("x%04d", seq_len(ncol(x)))
colnames(original_y) <- sprintf("y%04d", seq_len(ncol(original_y)))
id <- sprintf("cell%05d", sample.int(length(donor)))

# Select two nonredundant input genes using only training covariates, shuffled
# before checking eligibility. Eligibility favors a separable synthetic contrast.
rank_fraction <- function(values) rank(values, ties.method = "average") / length(values)
input_rank <- x
exposure_rank <- numeric(length(donor))
for (rows in specimens) {
  input_rank[rows, ] <- apply(x[rows, , drop = FALSE], 2L, rank_fraction)
  exposure_rank[rows] <- rank_fraction(exposure[rows])
}
fit_rank <- input_rank[training, , drop = FALSE]
depth_correlation <- as.vector(cor(fit_rank, exposure_rank[training]))
eligible_input <- which(abs(depth_correlation) < .25)
pair_options <- combn(eligible_input, 2L)
pair_correlation <- cor(fit_rank)
joint_high <- apply(pair_options, 2L, function(pair)
  mean(pmin(fit_rank[, pair[1L]], fit_rank[, pair[2L]]) > .65))
eligible_pairs <- which(abs(pair_correlation[t(pair_options)]) < .35 & joint_high >= .13)
stopifnot(length(eligible_pairs) >= 1L)
drivers <- pair_options[, eligible_pairs[sample.int(length(eligible_pairs), 1L)]]
biology_score <- pmin(input_rank[, drivers[1L]], input_rank[, drivers[2L]]) +
  rnorm(length(donor), sd = .025)
background_score <- exposure_rank + rnorm(length(donor), sd = .025)

# Choose one empirical six-gene profile using only the training embryos.
# The two synthetic panels copy the same profile/perturbation pairs to different
# rows within each donor and therefore have identical empirical distributions.
eligible_target <- which(detection[target_genes] >= .12 & detection[target_genes] <= .65)
anchor <- eligible_target[sample.int(length(eligible_target), 1L)]
other_targets <- setdiff(eligible_target, anchor)
anchor_correlation <- as.vector(cor(original_y[training, anchor],
                                    original_y[training, other_targets, drop = FALSE]))
biology_columns <- c(anchor, head(other_targets[order(anchor_correlation, decreasing = TRUE)], 5L))
background_columns <- sample(setdiff(eligible_target, biology_columns), 6L)
stopifnot(length(biology_columns) == 6L, length(background_columns) == 6L)
biology_genes <- colnames(original_y)[biology_columns]
background_genes <- colnames(original_y)[background_columns]
profiles <- unname(original_y[, biology_columns, drop = FALSE])
feature_map <- data.frame(
  column = c(colnames(x), colnames(original_y)),
  gene_id = fixture$gene_id[c(input_genes, target_genes)],
  gene_name = fixture$gene_name[c(input_genes, target_genes)],
  role = c(rep("visible", ncol(x)), rep("target", ncol(original_y))),
  copied_profile_from = NA_character_
)
feature_map$role[match(colnames(x)[drivers], feature_map$column)] <- "biology_driver"
feature_map$role[match(biology_genes, feature_map$column)] <- "biology_target"
background_map <- match(background_genes, feature_map$column)
feature_map$role[background_map] <- "background_target"
feature_map$copied_profile_from[background_map] <- biology_genes
unedited_columns <- setdiff(seq_len(ncol(original_y)), c(biology_columns, background_columns))

random_order <- function(rows) rows[sample.int(length(rows))]
records <- lapply(specimens, function(rows) {
  active <- max(1L, round(length(rows) * fraction))
  biology_rows <- rows[head(order(biology_score[rows], decreasing = TRUE), active)]
  background_rows <- rows[head(order(background_score[rows], decreasing = TRUE), active)]
  biology_assignment <- c(random_order(biology_rows), random_order(setdiff(rows, biology_rows)))
  background_assignment <- c(random_order(background_rows),
                             random_order(setdiff(rows, background_rows)))
  strength <- rowMeans(profiles[rows, , drop = FALSE])
  strong <- rows[head(order(strength, runif(length(rows)), decreasing = TRUE),
                      ceiling(.2 * length(rows)))]
  stopifnot(all(rowSums(profiles[strong, , drop = FALSE]) > 0))
  base <- profiles[random_order(rows), , drop = FALSE]
  spike <- matrix(0, length(rows), ncol(base))
  spike[seq_len(active), ] <- expm1(profiles[random_order(strong)[seq_len(active)], , drop = FALSE])
  edited <- log1p(expm1(base) + spike)
  list(rows = rows, active = active, base = base, spike = spike, edited = edited,
       biology_assignment = biology_assignment, background_assignment = background_assignment)
})

write_fixture <- function(y, cells, biology_base, background_base, biology_spike, background_spike,
                          diagnostics, arm, path) {
  training_rows <- which(training)
  query_rows <- which(!training)
  dir.create(path, recursive = TRUE, showWarnings = FALSE)
  saveRDS(list(x = x[training_rows, , drop = FALSE], y = y[training_rows, , drop = FALSE],
               donor = donor[training_rows], id = id[training_rows], exposure = exposure[training_rows]),
          file.path(path, "train.rds"))
  saveRDS(list(x = x[query_rows, , drop = FALSE], donor = donor[query_rows], id = id[query_rows],
               exposure = exposure[query_rows]), file.path(path, "test_x.rds"))
  saveRDS(list(y = y[query_rows, , drop = FALSE], id = id[query_rows]),
          file.path(path, "test_y.rds"))
  saveRDS(list(arm = arm, seed = seed, fraction = fraction, cells = cells, feature_map = feature_map,
               biology_genes = biology_genes, background_genes = background_genes,
               biology_base = biology_base, background_base = background_base,
               biology_spike = biology_spike, background_spike = background_spike,
               diagnostics = diagnostics),
          file.path(path, "truth.rds"))
}

compare_profiles <- function(biology, background, specimen, group) {
  stopifnot(identical(biology, background))
  sorted_delta <- apply(biology, 2L, sort) - apply(background, 2L, sort)
  zero_delta <- colSums(biology == 0) - colSums(background == 0)
  data.frame(donor = specimen, group = group, cells = nrow(biology),
             zeros_per_signal = sum(biology == 0), zeros_max_delta = max(abs(zero_delta)),
             values_max_sorted_delta = max(abs(sorted_delta)),
             mean_log_expression = mean(biology))
}

for (arm in c("matched", "sham")) {
  y <- original_y
  cells <- data.frame(id = id, donor = donor, original_id = fixture$cell_id,
                      biology = FALSE, biology_inserted = FALSE, background = FALSE,
                      stringsAsFactors = FALSE)
  biology_base <- background_base <- biology_spike <- background_spike <-
    matrix(0, nrow(y), length(biology_columns))
  diagnostic_rows <- list()
  for (specimen in names(records)) {
    record <- records[[specimen]]
    rows <- record$rows
    active <- seq_len(record$active)
    # The sham shuffles the biological block in each donor and carries the
    # original technical block through unchanged. Retain the matched biology
    # labels for the evaluator's chance overlap check.
    first <- if (arm == "matched") record$biology_assignment else random_order(rows)
    second <- record$background_assignment
    cells$biology[record$biology_assignment[active]] <- TRUE
    cells$biology_inserted[first[active]] <- TRUE
    cells$background[second[active]] <- TRUE
    y[first, biology_columns] <- record$edited
    y[second, background_columns] <- record$edited
    biology_base[first, ] <- record$base
    background_base[second, ] <- record$base
    biology_spike[first, ] <- record$spike
    background_spike[second, ] <- record$spike

    # Reordering either assignment recovers the same multigene measurements,
    # paired baselines, and spikes. Only the assignment to focal cells differs.
    stopifnot(length(unique(first)) == length(rows), length(unique(second)) == length(rows),
              sum(cells$biology_inserted[rows]) == sum(cells$background[rows]),
              identical(cells$biology_inserted[rows], rowSums(biology_spike[rows, , drop = FALSE]) > 0),
              identical(cells$background[rows], rowSums(background_spike[rows, , drop = FALSE]) > 0))
    biology_ordered <- unname(y[first, biology_columns])
    background_ordered <- unname(y[second, background_columns])
    diagnostic_rows[[specimen]] <- rbind(
      compare_profiles(biology_ordered, background_ordered, specimen, "all"),
      compare_profiles(biology_ordered[active, , drop = FALSE],
                       background_ordered[active, , drop = FALSE], specimen, "active"),
      compare_profiles(biology_ordered[-active, , drop = FALSE],
                       background_ordered[-active, , drop = FALSE], specimen, "inactive"))
  }
  stopifnot(!anyDuplicated(id),
            identical(y[, unedited_columns], original_y[, unedited_columns]),
            max(abs(unname(y[, biology_columns]) -
                      log1p(expm1(biology_base) + biology_spike))) < 1e-12,
            max(abs(unname(y[, background_columns]) -
                      log1p(expm1(background_base) + background_spike))) < 1e-12)
  path <- if (arm == "matched") out else file.path(out, "sham")
  diagnostics <- do.call(rbind, diagnostic_rows)
  write_fixture(y, cells, biology_base, background_base, biology_spike, background_spike,
                diagnostics, arm, path)
  message(arm, " seed ", seed, " fraction ", fraction, " in ", path, " (",
          sum(cells$biology), " active cells per signal)")
}
