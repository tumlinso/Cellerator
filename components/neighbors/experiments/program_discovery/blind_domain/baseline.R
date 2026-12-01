# Ridge comparator for a masked tile. Run with one BLAS thread.
# For n cells, p inputs and g outputs, a fit costs O(n p^2 + n p g + p^3 + p^2 g).
# The final per-cell score evaluates the p-by-panel-width predictor, so this
# comparator uses its full prediction before deciding whether to open the tile.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3L) {
  stop("Usage: baseline.R TRAIN.rds TEST_X.rds OUTPUT_DIR")
}
training <- readRDS(args[1L])
query <- readRDS(args[2L])
output_dir <- args[3L]
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

check_input <- function(data) {
  stopifnot(is.matrix(data$x), all(is.finite(data$x)),
            nrow(data$x) == length(data$id), !anyDuplicated(data$id),
            nrow(data$x) == length(data$donor), !anyNA(data$donor),
            nrow(data$x) == length(data$exposure),
            all(is.finite(data$exposure)), all(data$exposure > 0))
}
check_input(training)
check_input(query)
stopifnot(is.null(query$y), ncol(query$x) == ncol(training$x),
          identical(colnames(query$x), colnames(training$x)), is.matrix(training$y),
          nrow(training$y) == nrow(training$x), ncol(training$y) > 0L,
          all(is.finite(training$y)), all(training$y >= 0),
          length(intersect(training$donor, query$donor)) == 0L)
training$depth <- log(training$exposure)
query$depth <- log(query$exposure)

# The direct fit can use depth as an input. The adjusted fit measures the gain
# from visible expression after accounting for a smooth depth response in both
# visible and hidden expression. Standardize predictors and score each target
# in units of its training residual RMS, using a 0.15 floor for both scales.
variance_floor <- 0.15
ridge_penalty <- 0.10
read_penalty <- 0.01
width <- 16L
minimum_rows <- 12L
threshold_quantiles <- c(0, 0.25, 0.50, 0.75, 0.90, 0.95, 0.98, 0.99)

residual_scale <- function(values) pmax(sqrt(colMeans(values^2)), variance_floor)

fit_rule <- function(rows, selected, adjusted) {
  depth <- training$depth[rows]
  x <- training$x[rows, , drop = FALSE]
  y <- training$y[rows, selected, drop = FALSE]
  distinct <- length(unique(depth))
  basis <- NULL
  if (adjusted && distinct > 1L) {
    basis <- splines::ns(depth, df = min(4L, distinct - 1L))
  }
  nuisance <- cbind(1, basis)
  if (is.null(basis)) nuisance <- matrix(1, nrow = length(rows), ncol = 1L)
  if (!adjusted) x <- cbind(x, depth = depth)
  factor <- qr(nuisance)
  coef_x <- qr.coef(factor, x)
  coef_y <- qr.coef(factor, y)
  coef_x[is.na(coef_x)] <- 0
  coef_y[is.na(coef_y)] <- 0
  residual_x <- x - nuisance %*% coef_x
  residual_y <- y - nuisance %*% coef_y
  scale_x <- residual_scale(residual_x)
  residual_x <- sweep(residual_x, 2L, scale_x, "/")
  normal <- crossprod(residual_x)
  diag(normal) <- diag(normal) + length(rows) * ridge_penalty
  upper <- chol(normal)
  rhs <- crossprod(residual_x, residual_y)
  coefficients <- backsolve(upper, forwardsolve(t(upper), rhs))
  list(adjusted = adjusted, basis = basis, coef_x = coef_x, coef_y = coef_y,
       scale_x = scale_x, scale_y = residual_scale(residual_y),
       coefficients = coefficients)
}

predict_rule <- function(rule, x, depth) {
  nuisance <- matrix(1, nrow = nrow(x), ncol = 1L)
  if (!is.null(rule$basis)) nuisance <- cbind(nuisance, predict(rule$basis, depth))
  if (!rule$adjusted) x <- cbind(x, depth = depth)
  shifted <- sweep(x - nuisance %*% rule$coef_x, 2L, rule$scale_x, "/")
  base <- nuisance %*% rule$coef_y
  full <- pmax(base + shifted %*% rule$coefficients, 0)
  list(base = pmax(base, 0), full = full)
}

donor_rows <- unname(split(seq_len(nrow(training$x)), training$donor))
stopifnot(length(donor_rows) >= 2L, all(lengths(donor_rows) >= minimum_rows))
all_rows <- seq_len(nrow(training$x))
all_targets <- seq_len(ncol(training$y))

fit_comparator <- function(adjusted) {
  # Only training donors enter both the selection and gate calibration.
  # Accumulate gene loss in each held-out donor, then reuse the same
  # out-of-fold predictions for the cell gate. Give each donor equal weight.
  observations <- lapply(donor_rows, function(held_out) {
    fit <- fit_rule(setdiff(all_rows, held_out), all_targets, adjusted)
    predicted <- predict_rule(fit, training$x[held_out, , drop = FALSE],
                              training$depth[held_out])
    target <- training$y[held_out, , drop = FALSE]
    loss_improvement <- (target - predicted$base)^2 - (target - predicted$full)^2
    predicted_rise <- pmax(predicted$full - predicted$base, 0)
    list(gain = sweep(loss_improvement, 2L, fit$scale_y^2, "/"),
         rise = sweep(predicted_rise, 2L, fit$scale_y, "/"))
  })
  donor_gain <- do.call(cbind, lapply(observations, function(o) colMeans(o$gain)))
  transferable <- which(rowSums(donor_gain > 0) == length(donor_rows))
  gene_score <- rowMeans(donor_gain)
  selected <- head(transferable[order(-gene_score[transferable])], width)
  empty <- matrix(numeric(), nrow = nrow(query$x), ncol = 0L)
  closed <- list(id = query$id, selected = integer(), score = rep(0, nrow(query$x)),
                 open = rep(FALSE, nrow(query$x)), base = empty, full = empty,
                 routed = empty, threshold = Inf, rule = NULL)
  if (!length(selected)) return(closed)
  gate_scores <- lapply(observations, function(o) {
    sqrt(rowMeans(o$rise[, selected, drop = FALSE]^2))
  })
  cell_gains <- lapply(observations, function(o) rowMeans(o$gain[, selected, drop = FALSE]))
  thresholds <- unique(c(0, as.numeric(
    quantile(unlist(gate_scores, use.names = FALSE), threshold_quantiles))))
  utility <- vapply(thresholds, function(threshold) {
    donor_utility <- vapply(seq_along(donor_rows), function(i) {
      active <- gate_scores[[i]] > threshold
      if (sum(active) < minimum_rows) return(-Inf)
      mean(active * (cell_gains[[i]] - read_penalty))
    }, numeric(1L))
    if (any(donor_utility <= 0)) return(-Inf)
    mean(donor_utility)
  }, numeric(1L))
  if (!any(is.finite(utility))) return(closed)

  threshold <- thresholds[which.max(utility)]
  rule <- fit_rule(all_rows, selected, adjusted)
  predicted <- predict_rule(rule, query$x, query$depth)
  rise <- sweep(pmax(predicted$full - predicted$base, 0), 2L, rule$scale_y, "/")
  score <- sqrt(rowMeans(rise^2))
  open <- score > threshold
  routed <- predicted$base
  routed[open, ] <- predicted$full[open, , drop = FALSE]
  list(id = query$id, selected = selected, score = score, open = open,
       base = predicted$base, full = predicted$full, routed = routed,
       threshold = threshold, rule = rule, cross_fitted_net_gain = max(utility))
}

for (method in c("unadjusted", "adjusted")) {
  result <- fit_comparator(method == "adjusted")
  saveRDS(result, file.path(output_dir, paste0(method, ".rds")))
  message(method, " selected ", length(result$selected), " genes and opened ",
          sum(result$open), "/", length(result$open), " query cells")
}
