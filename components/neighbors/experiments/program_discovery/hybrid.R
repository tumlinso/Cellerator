# CPU discovery probe. Run after biological_prepare.R. All edits are in memory.
suppressPackageStartupMessages(library(Matrix))
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L) stop("usage: hybrid.R fixture.rds evidence-directory")
out <- args[2]
dir.create(out, recursive = TRUE, showWarnings = FALSE)
started <- proc.time()[["elapsed"]]
f <- readRDS(args[1])
X <- f$X
train <- f$donor %in% c("embryo_44", "embryo_46")
stopifnot(identical(rownames(X), f$cell_id), identical(colnames(X), f$gene_id),
          sum(train) == 3000L, sum(!train) == 3000L)
save_table <- function(x, name) {
  write.table(x, file.path(out, paste0(name, ".tsv")), sep = "\t",
              row.names = FALSE, quote = FALSE)
}
elapsed <- function() unname(proc.time()[["elapsed"]])

# Normalize once upstream. Inputs, target genes and exposure genes have disjoint IDs.
ordinal <- seq_len(ncol(X))
exposure <- Matrix::rowSums(X[, ordinal %% 4L == 1L, drop = FALSE])
stopifnot(all(exposure > 0))
Z <- Diagonal(x = 2500 / exposure) %*% X
Z@x <- log1p(Z@x)
det <- Matrix::colSums(X[train, ] != 0) / sum(train)
set.seed(27401)
inputs <- sample(which(ordinal %% 4L == 2L & det >= .15 & det <= .65), 16)
gate_genes <- sample(setdiff(which(ordinal %% 4L == 2L & det >= .30 &
                                     det <= .85), inputs), 4)
pool <- which(ordinal %% 4L %in% c(0L, 3L) & det >= 5 / sum(train))
targets <- sort(sample(pool, min(8192L, length(pool))))
visible <- as.matrix(Z[, inputs])
visible <- scale(visible, colMeans(visible[train, ]), apply(visible[train, ], 2, sd))
design <- cbind(1, visible)
pair_ids <- combn(seq_along(inputs), 2L)
products <- visible[, pair_ids[1L, ]] * visible[, pair_ids[2L, ]]
true_pair <- 1L     # first two sampled inputs; independent of target selection
gate_values <- as.matrix(Z[, gate_genes])
gate_value <- rowMeans(scale(gate_values, colMeans(gate_values[train, ]),
                             apply(gate_values[train, ], 2, sd)))
# A supplied visible context, with a fixed random tie-break within each specimen.
gate_rank <- ave(-gate_value, f$donor, FUN = function(x) rank(x, ties.method = "random"))
specimen_size <- ave(gate_rank, f$donor, FUN = length)

target_data <- Z[, targets]
train_targets <- target_data[train, ]
mu <- Matrix::colMeans(train_targets)
squares <- train_targets
squares@x <- squares@x^2
target_scale <- sqrt(pmax(Matrix::colMeans(squares) - mu^2, .15^2))
target_data <- target_data %*% Diagonal(x = 1 / target_scale)
# Pick one moderately detected gene and five positively co-varying partners,
# using discovery embryos only. This gives the block a reproducible joint order.
eligible <- which(det[targets] >= .12 & det[targets] <= .65)
anchor <- sample(eligible, 1)
anchor_value <- as.numeric(target_data[train, anchor])
cov_anchor <- as.numeric(crossprod(target_data[train, ], anchor_value - mean(anchor_value)))
partners <- setdiff(eligible[order(cov_anchor[eligible], decreasing = TRUE)], anchor)
block <- c(anchor, head(partners, 5L))
stopifnot(length(block) == 6L)
original <- as.matrix(target_data[, block])
feature_row <- function(role, ids) data.frame(role = role, id = f$gene_id[ids],
                                             symbol = f$gene_name[ids])
save_table(rbind(feature_row("pair", inputs[pair_ids[, true_pair]]),
                 feature_row("visible", inputs), feature_row("context", gate_genes),
                 feature_row("edited_target", targets[block])), "hybrid_features")

# Orthogonalize every product against the same additive model. Fitted center,
# scale and regression coefficients are transferred unchanged to held-out embryos.
pair_basis <- function(fit, test) {
  reg <- qr(design[fit, , drop = FALSE])
  coef <- qr.coef(reg, products[fit, , drop = FALSE])
  coef[is.na(coef)] <- 0
  Q <- products[fit, , drop = FALSE] - design[fit, , drop = FALSE] %*% coef
  scale_q <- sqrt(colMeans(Q^2))
  keep <- scale_q > 1e-8
  scale_q[!keep] <- 1
  Q <- sweep(Q, 2, scale_q, "/")
  Q[, !keep] <- 0
  qtest <- (products[test, true_pair] - design[test, , drop = FALSE] %*%
            coef[, true_pair]) / scale_q[true_pair]
  stopifnot(keep[true_pair], max(abs(crossprod(design[fit, ], Q))) / sum(fit) < 1e-8)
  list(Q = Q, qtest = drop(qtest), reg = reg, coef = coef, scale_q = scale_q)
}
global <- pair_basis(train, !train)
plant_value <- numeric(nrow(X))
plant_value[train] <- global$Q[, true_pair]
plant_value[!train] <- global$qtest
prep_seconds <- elapsed() - started

edit_block <- function(active, condition, seed) {
  y <- original
  if (condition == "untouched") return(y)
  set.seed(seed)
  for (specimen in unique(f$donor)) {
    rows <- which(active & f$donor == specimen)
    if (condition == "planted") {
      dest <- rows[order(plant_value[rows], runif(length(rows)))]
      src <- rows[order(rowMeans(original[rows, , drop = FALSE]), runif(length(rows)))]
    } else {
      dest <- rows
      src <- rows[sample.int(length(rows))]
    }
    y[dest, ] <- original[src, , drop = FALSE]
    stopifnot(identical(sort(dest), sort(src)))
  }
  y
}

make_maps <- function(ngenes, width, seed, ntables = 5L) {
  set.seed(seed)
  lapply(seq_len(ntables), function(i) {
    bucket <- sample.int(width, ngenes, replace = TRUE)
    sign <- sample(c(-1, 1), ngenes, replace = TRUE)
    list(bucket = bucket, sign = sign,
         S = sparseMatrix(i = seq_len(ngenes), j = bucket, x = sign,
                          dims = c(ngenes, width)))
  })
}
# Decode only the independently declared planted pair for target-recovery metrics.
# Squared row energy ranks *all* 120 pairs, without the planted pair ID.
read_sketch <- function(tables, maps) {
  energy <- Reduce("+", lapply(tables, function(k) rowSums(k^2))) / length(tables)
  ballots <- vapply(seq_along(tables), function(i) {
    tables[[i]][true_pair, maps[[i]]$bucket] * maps[[i]]$sign
  }, numeric(length(targets)))
  # Sort the five point estimates independently for each named gene.
  for (j in 2:5) {
    for (k in j:2) {
      a <- ballots[, k - 1L]; b <- ballots[, k]
      ballots[, k - 1L] <- pmin(a, b)
      ballots[, k] <- pmax(a, b)
    }
  }
  list(energy = energy, decoded = ballots[, 3L])
}
pair_rank <- function(energy) rank(-energy, ties.method = "min")[true_pair]
first16 <- function(s) head(order(-abs(s), seq_along(s)), 16L)
hits <- function(s) sum(block %in% first16(s))
widths <- c(32L, 128L, 512L)
seeds <- c(813L, 3271L, 5749L, 9829L, 14107L)
maps <- lapply(widths, function(w) lapply(seeds, function(s) make_maps(length(targets), w, s)))
names(maps) <- widths
script_path <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1])
source(file.path(dirname(script_path), "cross_specimen.R"))
scores <- list(); sketches <- list(); timings <- list(); blind_tiles <- list()
for (prevalence in c(1, .1, .02)) {
  active <- gate_rank <= pmax(1, floor(prevalence * specimen_size))
  edits <- lapply(c("untouched", "sham", "planted"), function(condition) {
    edit_block(active, condition, 781L + as.integer(100 * prevalence))
  })
  names(edits) <- c("untouched", "sham", "planted")
  for (scope in if (prevalence == 1) "global" else c("global", "context")) {
    rows <- if (scope == "global") rep(TRUE, nrow(X)) else active
    fit <- train & rows; test <- !train & rows
    basis <- if (scope == "global") global else pair_basis(fit, test)
    Q <- basis$Q
    T0 <- target_data[fit, ]
    reference <- t(as.matrix(crossprod(T0, Q))) / sum(fit)
    donors <- lapply(unique(f$donor[fit]), function(id) {
      donor_fit <- fit & f$donor == id
      donor_basis <- pair_basis(donor_fit, test)
      donor_stats(target_data[donor_fit, ], donor_basis, donor_fit)
    })
    for (condition in names(edits)) {
      y <- edits[[condition]]
      exact <- reference
      exact[, block] <- crossprod(Q, y[fit, , drop = FALSE]) / sum(fit)
      energy <- rowSums(exact^2)
      coeffs <- qr.coef(basis$reg, y[fit, , drop = FALSE]); coeffs[is.na(coeffs)] <- 0
      residual <- y[test, , drop = FALSE] - design[test, , drop = FALSE] %*% coeffs
      improved <- residual^2 - (residual - tcrossprod(basis$qtest, exact[true_pair, block]))^2
      key <- data.frame(prevalence, scope, condition, fit_cells = sum(fit), test_cells = sum(test))
      blind_tiles[[length(blind_tiles) + 1L]] <-
        compare_tiles(donors, y, exact, basis, fit, test, key)
      scores[[length(scores) + 1L]] <- cbind(key, pair_rank = pair_rank(energy),
        hits_at_16 = hits(exact[true_pair, ]), gain_45 = mean(improved[f$donor[test] == "embryo_45", ]),
        gain_47 = mean(improved[f$donor[test] == "embryo_47", ]),
        mean_gain = mean(improved), exact_energy = energy[true_pair])
      true_scores <- exact[true_pair, ]
      cutoff <- sort(abs(true_scores), decreasing = TRUE)[16L]
      weakest_margin <- min(abs(true_scores[block])) - cutoff
      for (w in widths) for (i in seq_along(seeds)) {
        mapping <- maps[[as.character(w)]][[i]]
        # Associativity makes this inexpensive for a width/seed sweep. The
        # separate physical execution below validates and times the other order.
        compressed <- lapply(mapping, function(m) as.matrix(exact %*% m$S))
        sk <- read_sketch(compressed, mapping)
        measured_mse <- mean(vapply(seq_along(mapping), function(tab) {
          m <- mapping[[tab]]
          point <- m$sign * compressed[[tab]][true_pair, m$bucket]
          mean((point - true_scores)^2)
        }, numeric(1)))
        theoretical_rms <- sqrt(energy[true_pair] * (1 - 1 / length(targets)) / w)
        shortlist <- head(order(abs(sk$decoded), decreasing = TRUE), min(64L, length(targets)))
        replay <- shortlist[head(order(abs(exact[true_pair, shortlist]), decreasing = TRUE), 16L)]
        sketches[[length(sketches) + 1L]] <- cbind(key, width = w, tables = 5L, seed = seeds[i],
          pair_rank = pair_rank(sk$energy), hits_at_16 = hits(sk$decoded),
          hits_after_replay = sum(block %in% replay),
          energy_ratio = sk$energy[true_pair] / energy[true_pair],
          table_rms = sqrt(measured_mse), table_rms_theory = theoretical_rms,
          decoder_rms = sqrt(mean((sk$decoded - true_scores)^2)),
          exact_cutoff = cutoff, weakest_plant_margin = weakest_margin)
      }
      # Compare real orders of contraction, with the edited observations present.
      if (condition == "planted" && (prevalence == 1 || (prevalence == .02 && scope == "context"))) {
        Tedit <- T0
        Tedit[, block] <- y[fit, , drop = FALSE]
        for (w in widths) for (repeat_id in seq_len(3)) {
          start <- elapsed()
          whole <- t(as.matrix(crossprod(Tedit, Q))) / sum(fit)
          exact_energy <- rowSums(whole^2)
          exact_hits <- hits(whole[true_pair, ])
          exact_time <- elapsed() - start
          start <- elapsed()
          mapping <- make_maps(length(targets), w, seeds[1])
          projected <- lapply(mapping, function(m) as.matrix(Tedit %*% m$S))
          prep_time <- elapsed() - start
          start <- elapsed()
          actual <- lapply(projected, function(z) crossprod(Q, z) / sum(fit))
          sk <- read_sketch(actual, mapping)
          shortlist <- head(order(abs(sk$decoded), decreasing = TRUE), 64L)
          named <- as.numeric(crossprod(Tedit[, shortlist], Q[, true_pair])) / sum(fit)
          replay <- shortlist[head(order(abs(named), decreasing = TRUE), 16L)]
          apply_time <- elapsed() - start
          expected <- lapply(mapping, function(m) as.matrix(exact %*% m$S))
          err <- max(vapply(seq_along(actual), function(j) max(abs(actual[[j]] - expected[[j]])), 0.0))
          stopifnot(max(abs(whole - exact)) < 1e-9, err < 1e-9,
                    max(abs(named - exact[true_pair, shortlist])) < 1e-9)
          timings[[length(timings) + 1L]] <- cbind(key, width = w, tables = 5L, repeat_id,
            exact_s = exact_time, sketch_prep_s = prep_time, sketch_apply_replay_s = apply_time,
            max_abs_error = err, pairs = ncol(Q), targets = ncol(Tedit),
            source_stored_values = length(Tedit@x), projected_bytes = sum(fit) * w * 5 * 8)
        }
      }
    }
  }
}
save_table(do.call(rbind, scores), "hybrid_exact")
save_table(do.call(rbind, sketches), "hybrid_sketch")
save_table(do.call(rbind, timings), "hybrid_execution")
save_table(do.call(rbind, blind_tiles), "hybrid_tiles")
save_table(data.frame(cells = nrow(X), genes = ncol(X), exposure_genes = sum(ordinal %% 4 == 1),
                      targets = length(targets), input_genes = length(inputs), pairs = ncol(products),
                      fixture_and_common_prep_s = prep_seconds, total_s = elapsed() - started,
                      blas = unname(extSoftVersion()["BLAS"]),
                      openblas_threads = Sys.getenv("OPENBLAS_NUM_THREADS"),
                      omp_threads = Sys.getenv("OMP_NUM_THREADS"), R = R.version.string),
           "hybrid_run")
