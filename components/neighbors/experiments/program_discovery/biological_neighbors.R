suppressPackageStartupMessages(library(Matrix))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L) {
  stop("Usage: biological_neighbors.R FIXTURE.rds OUTPUT_DIR")
}
fixture <- readRDS(args[[1]])
out_dir <- args[[2]]
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
stopifnot(identical(rownames(fixture$X), fixture$cell_id),
          identical(colnames(fixture$X), fixture$gene_id))

# Fixed ECM/fibroblast inputs and a separate contractile/matrix output panel.
inputs <- c("Col1a1", "Col1a2", "Col3a1", "Dcn", "Lum", "Pdgfra", "Fn1", "Col5a1",
            "Col5a2", "Fbn1", "Sparc", "P4ha1", "Pcolce", "Lox", "Prrx1", "Dpt")
targets <- c("Acta2", "Tagln", "Myl9", "Cnn1", "Ctgf", "Postn", "Tnc", "Col6a1",
             "Col6a2", "Col6a3", "Itga11", "Thbs1", "Tgfb1i1", "Mmp2", "Fap", "Col12a1")
input_ids <- match(inputs, fixture$gene_name)
target_ids <- match(targets, fixture$gene_name)
stopifnot(!anyNA(c(input_ids, target_ids)), !anyDuplicated(c(input_ids, target_ids)))

normalize_panels <- function(counts) {
  exposure_ids <- setdiff(seq.int(1L, ncol(counts), by = 4L), c(input_ids, target_ids))
  exposure <- rowSums(counts[, exposure_ids, drop = FALSE])
  stopifnot(all(exposure > 0))
  # The same disjoint exposure panel scales visible features and hidden labels.
  scale <- 2500 / exposure
  list(visible = log1p(as.matrix(counts[, input_ids, drop = FALSE]) * scale),
       hidden = log1p(as.matrix(counts[, target_ids, drop = FALSE]) * scale),
       exposure = exposure)
}

panels <- normalize_panels(fixture$X)
perturbed <- fixture$X
heldout_rows <- fixture$donor %in% c("embryo_45", "embryo_47")
perturbed[heldout_rows, target_ids[[1]]] <- perturbed[heldout_rows, target_ids[[1]]] + 1
mask_check <- normalize_panels(perturbed)
stopifnot(identical(panels$visible, mask_check$visible),
          identical(panels$exposure, mask_check$exposure),
          all(mask_check$hidden[heldout_rows, 1L] > panels$hidden[heldout_rows, 1L]))
rm(perturbed, mask_check)

standardize <- function(values, train) {
  center <- colMeans(values[train, , drop = FALSE])
  deviation <- apply(values[train, , drop = FALSE], 2L, sd)
  stopifnot(all(deviation > 0))
  sweep(sweep(values, 2L, center, "-"), 2L, deviation, "/")
}

strata <- function(activity, depth) {
  # Use four rank bins on each variable within the same source specimen.
  quartile <- function(x) cut(rank(x, ties.method = "average"), breaks = 4L)
  interaction(quartile(activity), quartile(depth), drop = TRUE)
}

exact_neighbors <- function(features, train, test, k) {
  source <- features[train, , drop = FALSE]
  query <- features[test, , drop = FALSE]
  distances <- outer(rowSums(query^2), rowSums(source^2), "+") - 2 * tcrossprod(query, source)
  nearest <- t(apply(distances, 1L, function(row) order(row, method = "radix")[seq_len(k)]))
  selected <- matrix(distances[cbind(rep(seq_along(test), k), as.vector(nearest))],
                     nrow = length(test), ncol = k)
  nearest_distance <- selected[, 1L]
  bandwidth <- pmax(selected[, k] - nearest_distance, 1e-8)
  weights <- exp(-(selected - nearest_distance) / bandwidth)
  weights <- weights / rowSums(weights)
  stopifnot(max(abs(rowSums(weights) - 1)) < 1e-12)
  list(ids = matrix(train[nearest], nrow = length(test)), weights = weights)
}

pool_vectors <- function(ids, weights, values) {
  relation <- sparseMatrix(i = rep(seq_len(nrow(ids)), times = ncol(ids)),
                           j = as.vector(ids), x = as.vector(weights),
                           dims = c(nrow(ids), nrow(values)))
  as.matrix(relation %*% values)
}

count_packed_reads <- function(ids, order) {
  groups <- split(order, ceiling(seq_along(order) / 16L))
  sum(vapply(groups, function(group)
    length(unique(as.vector(ids[group, , drop = FALSE]))), integer(1)))
}

loss_rows <- function(predictions, truth, donor, scope, activity) {
  scopes <- list(all = rep(TRUE, length(activity)), active = activity >= scope)
  do.call(rbind, lapply(names(scopes), function(name) {
    rows <- scopes[[name]]
    losses <- lapply(predictions, function(prediction) {
      # Expression is nonnegative, including the measured zero entries.
      colMeans((pmax(prediction[rows, , drop = FALSE], 0) - truth[rows, , drop = FALSE])^2)
    })
    data.frame(specimen = donor, scope = name, cells = sum(rows), gene = targets,
               as.data.frame(losses), row.names = NULL, check.names = FALSE)
  }))
}

run_fold <- function(reference, testing, fold) {
  gene_features <- standardize(panels$visible, reference)
  activity <- rowMeans(gene_features)
  depth <- standardize(matrix(log1p(panels$exposure), ncol = 1L), reference)[, 1L]
  scope <- as.numeric(quantile(activity[reference], 0.75))
  set.seed(1807L + fold)
  result <- lapply(split(testing, fixture$donor[testing]), function(query) {
    start <- proc.time()[["elapsed"]]
    day <- unique(fixture$day[query])
    stopifnot(length(day) == 1L)
    train <- reference[fixture$day[reference] == day]
    stopifnot(length(unique(fixture$donor[train])) == 1L)
    activity_train <- activity[train]
    depth_train <- depth[train]
    activity_basis <- splines::ns(activity_train, df = 3L)
    depth_basis <- splines::ns(depth_train, df = 3L)
    reference_design <- cbind(1, activity_basis, depth_basis, activity_train * depth_train)
    query_design <- cbind(1, predict(activity_basis, activity[query]),
                          predict(depth_basis, depth[query]), activity[query] * depth[query])
    reference_truth <- panels$hidden[train, , drop = FALSE]
    coarse_fit <- qr.coef(qr(reference_design), reference_truth)
    reference_errors <- matrix(0, nrow(panels$hidden), ncol(panels$hidden))
    reference_errors[train, ] <- reference_truth - reference_design %*% coarse_fit
    program <- query_design %*% coarse_fit
    prevalence <- matrix(rep(colMeans(reference_truth), each = length(query)), nrow = length(query))

    # Strong focal-only comparison using every visible gene and the same baseline.
    expanded_reference <- cbind(reference_design, gene_features[train, , drop = FALSE])
    expanded_query <- cbind(query_design, gene_features[query, , drop = FALSE])
    penalty <- diag(c(rep(0, ncol(reference_design)), rep(1, length(inputs))))
    direct_fit <- solve(crossprod(expanded_reference) + penalty,
                        crossprod(expanded_reference, reference_truth))
    direct <- expanded_query %*% direct_fit

    search_start <- proc.time()[["elapsed"]]
    neighbors <- exact_neighbors(gene_features, train, query, 32L)
    search_seconds <- proc.time()[["elapsed"]] - search_start
    pool_start <- proc.time()[["elapsed"]]
    pooled <- pool_vectors(neighbors$ids, neighbors$weights, reference_errors)
    pool_seconds <- proc.time()[["elapsed"]] - pool_start
    scalar <- as.vector(crossprod(neighbors$weights[1L, ],
                                 reference_errors[neighbors$ids[1L, ], , drop = FALSE]))
    stopifnot(max(abs(pooled[1L, ] - scalar)) < 1e-12)
    placed <- program + 0.5 * pooled

    # Permute source residual vectors within the same activity/depth stratum.
    # The query edges, source counts and weights are identical in every draw.
    matched_strata <- split(train, strata(activity[train], depth[train]))
    target_truth <- panels$hidden[query, , drop = FALSE]
    controls <- lapply(seq_len(8L), function(draw) {
      permuted_ids <- seq_len(nrow(panels$hidden))
      for (group in matched_strata) {
        permuted_ids[group] <- group[sample.int(length(group))]
      }
      control_ids <- matrix(permuted_ids[neighbors$ids], nrow = nrow(neighbors$ids))
      program + 0.5 * pool_vectors(control_ids, neighbors$weights, reference_errors)
    })
    predictions <- c(list(stage_mean = prevalence, program = program, focal_ridge = direct,
                          placed = placed), setNames(controls, paste0("shuffled_", seq_along(controls))))
    donor <- fixture$donor[query[[1]]]
    losses <- loss_rows(predictions, target_truth, donor, scope, activity[query])
    ordered <- order(neighbors$ids[, 1L], activity[query], method = "radix")
    tiles <- data.frame(specimen = donor, focal_rows = length(query),
                        edges = length(neighbors$ids),
                        rows_loaded_file_order = count_packed_reads(neighbors$ids, seq_along(query)),
                        rows_loaded_anchor_order = count_packed_reads(neighbors$ids, ordered),
                        search_seconds = search_seconds, apply_seconds = pool_seconds,
                        total_seconds = proc.time()[["elapsed"]] - start)
    list(losses = losses, tiles = tiles)
  })
  unname(result)
}

one <- which(fixture$donor %in% c("embryo_44", "embryo_46"))
two <- which(fixture$donor %in% c("embryo_45", "embryo_47"))
stopifnot(length(intersect(one, two)) == 0L, length(c(one, two)) == nrow(fixture$X))
results <- c(run_fold(one, two, 1L), run_fold(two, one, 2L))
losses <- do.call(rbind, lapply(results, `[[`, "losses"))
tiles <- do.call(rbind, lapply(results, `[[`, "tiles"))
shuffled <- paste0("shuffled_", seq_len(8L))
losses$matched_shuffle <- rowMeans(losses[, shuffled])
write.table(losses, file.path(out_dir, "biological_loss.tsv"),
            sep = "\t", row.names = FALSE, quote = FALSE)
write.table(tiles, file.path(out_dir, "biological_tiles.tsv"),
            sep = "\t", row.names = FALSE, quote = FALSE)
print(aggregate(cbind(stage_mean, program, focal_ridge, placed, matched_shuffle) ~ specimen + scope,
                data = losses, FUN = mean))
print(tiles)
