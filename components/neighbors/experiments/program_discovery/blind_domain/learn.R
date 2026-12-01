# The learner opens one optional tile. The only query input is visible expression.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3L) {
  stop("Usage: learn.R TRAIN.rds TEST_X.rds OUTPUT_DIRECTORY")
}
started <- proc.time()[["elapsed"]]
train <- readRDS(args[1])
stopifnot(is.matrix(train$x), is.matrix(train$y),
          nrow(train$x) == nrow(train$y), nrow(train$x) == length(train$id),
          nrow(train$x) == length(train$donor), nrow(train$x) == length(train$exposure),
          all(is.finite(train$x)), all(is.finite(train$y)),
          all(is.finite(train$exposure)), all(train$exposure > 0),
          !anyDuplicated(train$id), length(unique(train$donor)) == 2L,
          ncol(train$x) >= 2L, ncol(train$y) >= 3L)

# Only the proposal rows define transforms, gene panels, and candidate rules.
# Confirm this one frozen proposal in disjoint rows from both training specimens.
set.seed(11931L)
specimen_rows <- split(seq_len(nrow(train$x)), train$donor)
proposal_rows <- lapply(specimen_rows, function(rows) {
  sort(sample(rows, floor(2 * length(rows) / 3)))
})
confirm_rows <- Map(setdiff, specimen_rows, proposal_rows)
proposal <- unlist(proposal_rows, use.names = FALSE)

make_depth <- function(exposure) {
  log_depth <- log(exposure)
  bounds <- range(log_depth)
  fractions <- c(.01, .025, .05, .1, .2, .4, .6, .8, .9, .95, .975, .99)
  knots <- unique(as.numeric(quantile(log_depth, fractions)))
  list(bounds = bounds, knots = knots[knots > bounds[1] & knots < bounds[2]])
}
depth_basis <- function(exposure, depth) {
  if (depth$bounds[1] == depth$bounds[2]) return(matrix(1, length(exposure), 1L))
  log_depth <- pmax(depth$bounds[1], pmin(depth$bounds[2], log(exposure)))
  cbind(1, splines::ns(log_depth, knots = depth$knots, Boundary.knots = depth$bounds))
}
rank_features <- function(x, reference) {
  ranks <- vapply(seq_len(ncol(x)), function(j) {
    # Midranks leave ties, including dropout zeros, together.
    left <- findInterval(x[, j], reference[[j]], left.open = TRUE)
    right <- findInterval(x[, j], reference[[j]])
    (left + right) / (2 * length(reference[[j]]))
  }, numeric(nrow(x)))
  matrix(ranks, nrow = nrow(x), ncol = ncol(x))
}
rule_value <- function(ranks, form, first, second, first_side, second_side) {
  a <- if (first_side == 1) ranks[, first] else 1 - ranks[, first]
  if (form == "single") return(a)
  b <- if (second_side == 1) ranks[, second] else 1 - ranks[, second]
  if (form == "min") return(pmin(a, b))
  (a + b) / 2
}
rule_open <- function(ranks, rule) {
  with(rule, rule_value(ranks, form, first, second, first_side, second_side) > threshold)
}

depth <- make_depth(train$exposure[proposal])
B <- depth_basis(train$exposure, depth)
reference <- lapply(seq_len(ncol(train$x)), function(j) sort(train$x[proposal, j]))
ranks <- rank_features(train$x[proposal, , drop = FALSE], reference)
position <- lapply(proposal_rows, function(rows) match(rows, proposal))

# For each specimen factor the nuisance basis once. The gate-by-target product
# can use depth-adjusted targets directly. Only the small projection of the
# binary gates onto Q is needed to recover their adjusted squared norms.
prepare_specimen <- function(rows) {
  qr_basis <- qr(B[rows, , drop = FALSE])
  Q <- qr.Q(qr_basis)[, seq_len(qr_basis$rank), drop = FALSE]
  residual <- qr.resid(qr_basis, train$y[rows, , drop = FALSE])
  scale <- sqrt(pmax(colMeans(residual^2), .15^2))
  list(Q = Q, standardized = sweep(residual, 2L, scale, "/"))
}
statistics <- lapply(proposal_rows, prepare_specimen)
first_rows <- position[[1L]]
second_rows <- position[[2L]]
gate_stats <- function(gates, nuisance) {
  size <- colSums(gates)
  energy <- size - colSums(crossprod(nuisance$Q, gates)^2)
  total <- size * (1 - size / nrow(gates))
  # A gate must have within-depth variation and support in both specimens.
  valid <- size >= 8L & total > 0 & energy > .35 * total
  list(energy = energy, valid = valid)
}

# Predeclared rule family and threshold grid. The support levels generate
# proposals and do not constrain the number of cells routed in evaluation.
single <- expand.grid(first = seq_len(ncol(train$x)), first_side = c(1L, -1L))
single$second <- 0L
single$second_side <- 0L
single$form <- "single"
pairs <- combn(ncol(train$x), 2L)
pair_index <- expand.grid(pair = seq_len(ncol(pairs)),
                          first_side = c(1L, -1L), second_side = c(1L, -1L),
                          form = c("min", "mean"), stringsAsFactors = FALSE)
pair_index$first <- pairs[1L, pair_index$pair]
pair_index$second <- pairs[2L, pair_index$pair]
columns <- c("form", "first", "second", "first_side", "second_side")
families <- rbind(single[, columns], pair_index[, columns])
proposal_fractions <- c(.015, .03, .06, .12, .24)
width <- min(16L, ncol(train$y))

# Each donor nominates up to 16 output genes and proposes nonnegative effects.
# Evaluate those effects on the other donor's standardized residuals, in
# both directions. Refit a panel from gains stable across both directions.
best <- NULL
rules_examined <- 0L
rules_valid <- 0L
for (start in seq(1L, nrow(families), by = 128L)) {
  batch <- families[start:min(start + 127L, nrow(families)), , drop = FALSE]
  values <- vapply(seq_len(nrow(batch)), function(i) {
    with(batch[i, ], rule_value(ranks, form, first, second, first_side, second_side))
  }, numeric(nrow(ranks)))
  thresholds <- lapply(seq_len(ncol(values)), function(i) {
    unique(as.numeric(quantile(values[, i], 1 - proposal_fractions, type = 1)))
  })
  rules <- batch[rep(seq_len(nrow(batch)), lengths(thresholds)), , drop = FALSE]
  rules$threshold <- unlist(thresholds, use.names = FALSE)
  gates <- values[, rep(seq_len(ncol(values)), lengths(thresholds)), drop = FALSE]
  gates <- sweep(gates, 2L, rules$threshold, ">") * 1.0
  gate_a <- gates[first_rows, , drop = FALSE]
  gate_b <- gates[second_rows, , drop = FALSE]
  info_a <- gate_stats(gate_a, statistics[[1L]])
  info_b <- gate_stats(gate_b, statistics[[2L]])
  valid <- which(info_a$valid & info_b$valid)
  rules_examined <- rules_examined + nrow(rules)
  rules_valid <- rules_valid + length(valid)
  if (!length(valid)) next
  norm_a <- sqrt(info_a$energy[valid])
  norm_b <- sqrt(info_b$energy[valid])
  stat_a <- sweep(crossprod(gate_a[, valid, drop = FALSE], statistics[[1L]]$standardized),
                  1L, norm_a, "/")
  stat_b <- sweep(crossprod(gate_b[, valid, drop = FALSE], statistics[[2L]]$standardized),
                  1L, norm_b, "/")
  for (i in seq_along(valid)) {
    a <- stat_a[i, ]
    b <- stat_b[i, ]
    # Shrink training effects by 1.5 residual standard errors before transfer.
    effect_a <- pmax(0, a - 1.5) * (norm_b[i] / norm_a[i])
    effect_b <- pmax(0, b - 1.5) * (norm_a[i] / norm_b[i])
    gain_a_to_b <- 2 * effect_a * b - effect_a^2
    gain_b_to_a <- 2 * effect_b * a - effect_b^2
    eligible <- which(gain_a_to_b > 0 & gain_b_to_a > 0)
    if (length(eligible) < 3L) next
    nominated_a <- head(order(a, decreasing = TRUE), width)
    nominated_b <- head(order(b, decreasing = TRUE), width)
    transfer_a <- sum(gain_a_to_b[nominated_a])
    transfer_b <- sum(gain_b_to_a[nominated_b])
    score <- min(transfer_a, transfer_b)
    if (score <= 0 || (!is.null(best) && score <= best$score)) next
    replicated <- pmin(gain_a_to_b[eligible], gain_b_to_a[eligible])
    selected <- eligible[head(order(replicated, decreasing = TRUE), width)]
    best <- list(rule = rules[valid[i], , drop = FALSE], selected = selected,
                 score = score, transfer = c(transfer_a, transfer_b))
  }
}

# The base is a depth-only fit. Reveal one tile by adding the learned
# enrichment above expected gate activity at that depth.
fit_expert <- function(rows, gate, selected) {
  qr_basis <- qr(B[rows, , drop = FALSE])
  target <- train$y[rows, selected, drop = FALSE]
  target_base <- qr.coef(qr_basis, target)
  gate_base <- qr.coef(qr_basis, gate)
  target_base[is.na(target_base)] <- 0
  gate_base[is.na(gate_base)] <- 0
  adjusted <- qr.resid(qr_basis, gate)
  effect <- drop(crossprod(adjusted, qr.resid(qr_basis, target))) / sum(adjusted^2)
  list(base = target_base, propensity = gate_base, effect = pmax(0, effect))
}
expert_predictions <- function(basis, expert) {
  base <- pmax(basis %*% expert$base, 0)
  propensity <- pmax(0, pmin(1, drop(basis %*% expert$propensity)))
  full <- base + tcrossprod(1 - propensity, expert$effect)
  list(base = base, full = full)
}
accept <- FALSE
confirmation <- NULL
expert <- NULL
if (!is.null(best)) {
  gate <- as.numeric(rule_open(ranks, best$rule))
  experts <- Map(function(rows, indices) fit_expert(rows, gate[indices], best$selected),
                 proposal_rows, position)
  gains <- Map(function(rows, fitted) {
    visible <- rank_features(train$x[rows, , drop = FALSE], reference)
    opened <- rule_open(visible, best$rule)
    expert_values <- expert_predictions(B[rows, , drop = FALSE], fitted)
    y <- train$y[rows, best$selected, drop = FALSE]
    gain <- rowMeans((y - expert_values$base)^2 - (y - expert_values$full)^2)
    gain[opened]
  }, confirm_rows, experts)
  opened <- lengths(gains)
  average <- vapply(gains, mean, numeric(1L))
  centered <- Map(function(x, m) x - m, gains, as.list(average))
  uncertainty <- sqrt(sum(unlist(centered)^2))
  total_gain <- sum(unlist(gains))
  accept <- all(opened >= 4L) && all(average > 0) && total_gain > 1.645 * uncertainty
  confirmation <- data.frame(donor = names(confirm_rows), available = lengths(confirm_rows),
                             opened = opened, mean_gain = average)
  if (accept) {
    # Transfer the unweighted mean of the two proposal-specimen experts.
    expert <- lapply(names(experts[[1L]]), function(name) {
      (experts[[1L]][[name]] + experts[[2L]][[name]]) / 2
    })
    names(expert) <- names(experts[[1L]])
  }
}
model <- list(accepted = accept, proposal = best, expert = expert,
              confirmation = confirmation, rank_reference = reference, depth = depth,
              feature_ids = colnames(train$x), target_ids = colnames(train$y),
              rule_families = nrow(families), gates_examined = rules_examined,
              gates_valid = rules_valid, seconds_fit = proc.time()[["elapsed"]] - started)
dir.create(args[3], recursive = TRUE, showWarnings = FALSE)
saveRDS(model, file.path(args[3], "model.rds"))

# The frozen model is saved before the learner opens the query features.
query <- readRDS(args[2])
stopifnot(setequal(names(query), c("x", "donor", "id", "exposure")),
          is.matrix(query$x), ncol(query$x) == ncol(train$x),
          identical(colnames(query$x), model$feature_ids),
          nrow(query$x) == length(query$id), nrow(query$x) == length(query$donor),
          nrow(query$x) == length(query$exposure), !anyDuplicated(query$id),
          !any(query$id %in% train$id), !any(query$donor %in% train$donor),
          all(is.finite(query$x)), all(is.finite(query$exposure)), all(query$exposure > 0))
n <- nrow(query$x)
selected <- integer()
score <- numeric(n)
open <- rep(FALSE, n)
base <- full <- routed <- matrix(numeric(), n, 0L)
query_started <- proc.time()[["elapsed"]]
if (model$accepted) {
  selected <- model$proposal$selected
  rule <- model$proposal$rule
  # Only the one or two visible genes named by the fitted rule are ranked.
  columns <- unique(c(rule$first, rule$second[rule$second != 0L]))
  rule$first <- match(rule$first, columns)
  if (rule$second != 0L) rule$second <- match(rule$second, columns)
  query_ranks <- rank_features(query$x[, columns, drop = FALSE], reference[columns])
  score <- with(rule, rule_value(query_ranks, form, first, second, first_side, second_side) -
                        threshold)
  open <- score > 0
  values <- expert_predictions(depth_basis(query$exposure, model$depth), model$expert)
  base <- values$base
  full <- values$full
  routed <- base
  routed[open, ] <- full[open, , drop = FALSE]
}
predictions <- list(id = query$id, selected = as.integer(selected), score = score, open = open,
                    base = base, full = full, routed = routed,
                    seconds_query = proc.time()[["elapsed"]] - query_started)
saveRDS(predictions, file.path(args[3], "predictions.rds"))
message(nrow(families), " rule families, ", rules_examined, " gates (", rules_valid,
        " supported), ", length(selected), " genes, ", sum(open), "/", n, " opened")
