#!/usr/bin/env Rscript

Sys.setenv(OPENBLAS_NUM_THREADS = "1", OMP_NUM_THREADS = "1",
           MKL_NUM_THREADS = "1", BLIS_NUM_THREADS = "1")

# Discover modules using only target-side evidence. Reserve separate rows in
# both training specimens for testing whether visible features predict them.
training_splits <- function(donor) {
    set.seed(24883)
    specimens <- split(seq_along(donor), as.character(donor))
    lapply(specimens, function(rows) {
        discovery <- sort(sample(rows, floor(0.60 * length(rows))))
        list(all = rows, discovery = discovery, validation = setdiff(rows, discovery))
    })
}

exposure_spec <- function(exposure, donor = NULL) {
    log_depth <- log(exposure)
    spec <- list(center = mean(log_depth), spread = max(sd(log_depth), 1e-8),
                 limits = range(log_depth),
                 knots = unique(as.numeric(quantile(log_depth, c(.25, .50, .75)))))
    if (!is.null(donor)) {
        spec$first_donor <- donor[1L]
        spec$donor_weight <- mean(donor == spec$first_donor)
    }
    spec
}

exposure_basis <- function(exposure, spec, donor = NULL) {
    log_depth <- pmax(spec$limits[1], pmin(spec$limits[2], log(exposure)))
    columns <- cbind(1, (log_depth - spec$center) / spec$spread,
                     pmax(outer(log_depth, spec$knots, "-"), 0) / spec$spread)
    if (!is.null(spec$first_donor)) {
        # Pooling should learn within-specimen associations. An unseen
        # specimen receives the mean training intercept.
        contrast <- if (is.null(donor)) numeric(length(exposure)) else {
            (donor == spec$first_donor) - spec$donor_weight
        }
        columns <- cbind(columns, contrast)
    }
    columns
}

depth_coefficients <- function(basis, values) {
    coefficient <- qr.coef(qr(basis), values)
    coefficient[is.na(coefficient)] <- 0
    coefficient
}

column_rms <- function(values) sqrt(colMeans(values^2))

positive_medians <- function(values) {
    scales <- apply(values, 2L, function(column) {
        positive <- column[column > 0]
        if (length(positive)) median(positive) else 1
    })
    pmax(scales, .Machine$double.xmin)
}

log_amplitudes <- function(values, scales) {
    log1p(sweep(values, 2L, scales, "/"))
}

target_edges <- function(target, exposure) {
    basis <- exposure_basis(exposure, exposure_spec(exposure))
    amplitude <- log_amplitudes(target, positive_medians(target))
    residual <- amplitude - basis %*% depth_coefficients(basis, amplitude)
    standard <- sweep(residual, 2L, pmax(column_rms(residual), 1e-8), "/")
    standard <- pmin(pmax(standard, -6), 6)
    standard <- sweep(standard, 2L, colMeans(standard), "-")
    standard <- sweep(standard, 2L, pmax(column_rms(standard), 1e-8), "/")
    correlation <- crossprod(standard) / nrow(target)
    joint_detection <- crossprod(1.0 * (target > 0))
    correlation[joint_detection < 4] <- 0
    diag(correlation) <- 0
    # A small sample-size-dependent screen controls candidate construction.
    # It is a heuristic margin and is independent of the routing objective.
    pmax(correlation - 1.5 / sqrt(max(nrow(target) - 3L, 1L)), 0)
}

nominate_panels <- function(target, exposure, splits) {
    edges <- lapply(splits, function(part) {
        target_edges(target[part$discovery, , drop = FALSE], exposure[part$discovery])
    })
    recurring <- pmin(edges[[1]], edges[[2]])
    seeds <- which(upper.tri(recurring) & recurring > 0, arr.ind = TRUE)
    seed_strength <- recurring[seeds]
    panels <- list()
    broad_panels <- list()
    for (index in order(seed_strength, decreasing = TRUE)) {
        panel <- seeds[index, ]
        if (any(vapply(broad_panels, function(other) all(panel %in% other), logical(1)))) {
            next
        }
        strength <- seed_strength[index]
        additions <- numeric()
        while (length(panel) < min(16L, ncol(target))) {
            free <- setdiff(seq_len(ncol(target)), panel)
            links <- recurring[free, panel, drop = FALSE]
            support <- rowMeans(links >= 0.35 * strength)
            average <- rowMeans(links)
            average[support < 0.5] <- -Inf
            best <- which.max(average)
            if (average[best] < 0.45 * strength) break
            panel <- c(panel, free[best])
            additions <- c(additions, average[best])
        }
        duplicate <- vapply(broad_panels, function(other) {
            length(intersect(panel, other)) >= 0.75 * min(length(panel), length(other))
        }, logical(1))
        if (any(duplicate)) next
        broad_panels[[length(broad_panels) + 1L]] <- panel
        panels[[length(panels) + 1L]] <- sort(as.integer(panel))
        # A compact candidate can preserve the strongly linked core when the
        # greedy expansion reached more weakly supported members.
        first_weak <- match(TRUE, additions < 0.75 * strength, nomatch = 0L)
        if (first_weak > 0L) {
            core_width <- first_weak + 1L
            panels[[length(panels) + 1L]] <- sort(as.integer(head(panel, core_width)))
        }
        if (length(broad_panels) == 20L) break
    }
    panels
}

visible_features <- function(x, basis, state) {
    transformed <- cbind(log_amplitudes(x, state$amplitude_scale), 1.0 * (x > 0))
    residual <- transformed - basis %*% state$depth
    bounded <- pmin(pmax(sweep(residual, 2L, state$spread, "/"), -6), 6)
    sweep(bounded, 2L, state$center, "-")
}

source_design <- function(x, exposure, donor = NULL) {
    spec <- exposure_spec(exposure, donor)
    basis <- exposure_basis(exposure, spec, donor)
    amp_scale <- positive_medians(x)
    transformed <- cbind(log_amplitudes(x, amp_scale), 1.0 * (x > 0))
    depth <- depth_coefficients(basis, transformed)
    residual <- transformed - basis %*% depth
    spread <- pmax(column_rms(residual), 1e-8)
    bounded <- pmin(pmax(sweep(residual, 2L, spread, "/"), -6), 6)
    center <- colMeans(bounded)
    z <- sweep(bounded, 2L, center, "-")
    covariance <- crossprod(z)
    pair_spread <- sqrt(pmax(crossprod(z^2) - covariance^2 / nrow(z), 0))
    genes <- rep(seq_len(ncol(x)), 2L)
    pairs <- which(upper.tri(pair_spread) &
                   outer(genes, genes, "!=") & pair_spread > 1e-8, arr.ind = TRUE)
    pair_gene <- cbind(genes[pairs[, 1L]], genes[pairs[, 2L]])
    pair_key <- pmin(pair_gene[, 1L], pair_gene[, 2L]) +
        ncol(x) * pmax(pair_gene[, 1L], pair_gene[, 2L])
    list(spec = spec, basis = basis, z = z, covariance = covariance,
         pair_spread = pair_spread, pairs = pairs, pair_key = pair_key,
         state = list(amplitude_scale = amp_scale, depth = depth,
                      spread = spread, center = center))
}

design_columns <- function(z, main, pairs) {
    cbind(z[, main, drop = FALSE],
          z[, pairs[, 1L], drop = FALSE] * z[, pairs[, 2L], drop = FALSE])
}

ridge_readout <- function(source, activity, main, pairs) {
    columns <- design_columns(source$z, main, pairs)
    depth <- depth_coefficients(source$basis, columns)
    centered <- columns - source$basis %*% depth
    scale <- pmax(column_rms(centered), 1e-8)
    design <- sweep(centered, 2L, scale, "/")
    penalty <- c(rep(0.15, length(main)), rep(0.35, nrow(pairs))) * nrow(design)
    covariance <- crossprod(design)
    diag(covariance) <- diag(covariance) + penalty
    coefficient <- if (ncol(design)) {
        as.numeric(solve(covariance, crossprod(design, activity)))
    } else numeric()
    list(main = main, pairs = pairs, depth = depth, scale = scale,
         coefficient = coefficient)
}

predict_activity <- function(z, basis, model) {
    columns <- design_columns(z, model$main, model$pairs)
    columns <- columns - basis %*% model$depth
    as.numeric(sweep(columns, 2L, model$scale, "/") %*% model$coefficient)
}

target_readout <- function(target, basis, depth) {
    residual <- target - pmax(basis %*% depth, 0)
    scale <- pmax(column_rms(residual), 1e-8)
    standardized <- sweep(residual, 2L, scale, "/")
    activity <- rowMeans(pmin(pmax(standardized, -6), 6))
    activity <- activity - mean(activity)
    activity <- activity / max(sqrt(mean(activity^2)), 1e-8)
    loading <- pmax(as.numeric(crossprod(activity, residual)) /
                    max(sum(activity^2), 1e-8), 0)
    list(depth = depth, scale = scale, activity = activity, loading = loading)
}

fit_activity_models <- function(source, activity, modes = c("additive", "pairs")) {
    strength <- as.numeric(abs(crossprod(source$z, activity))) /
        pmax(sqrt(diag(source$covariance)), 1e-8)
    main <- head(order(strength, decreasing = TRUE), 24L)
    empty_pairs <- matrix(integer(), ncol = 2L, nrow = 0L)
    additive <- ridge_readout(source, activity, main, empty_pairs)
    models <- list(additive = additive)
    if ("pairs" %in% modes) {
        error <- activity - predict_activity(source$z, source$basis, additive)
        error <- qr.resid(qr(source$basis), error)
        pair_dot <- crossprod(source$z, source$z * error)
        pairs <- source$pairs
        pair_strength <- abs(pair_dot[pairs]) / source$pair_spread[pairs]
        ranked <- order(pair_strength, decreasing = TRUE)
        unique_pairs <- ranked[!duplicated(source$pair_key[ranked])]
        pair_ids <- head(unique_pairs, 16L)
        models$pairs <- ridge_readout(source, activity, main,
                                     pairs[pair_ids, , drop = FALSE])
    }
    models
}

model_expression <- function(base, activity, loading) {
    pmax(base + tcrossprod(activity, loading), 0)
}

prepare_fold <- function(x, y, exposure, source, validation) {
    source_design_fit <- source_design(x[source, , drop = FALSE], exposure[source])
    depth <- depth_coefficients(source_design_fit$basis, y[source, , drop = FALSE])
    destination_basis <- exposure_basis(exposure[validation], source_design_fit$spec)
    destination_z <- visible_features(x[validation, , drop = FALSE], destination_basis,
                                      source_design_fit$state)
    list(source = source_design_fit, y_fit = y[source, , drop = FALSE], depth = depth,
         destination_z = destination_z, y_validation = y[validation, , drop = FALSE],
         destination_basis = destination_basis)
}

validate_panel <- function(panel, fold) {
    readout <- target_readout(fold$y_fit[, panel, drop = FALSE], fold$source$basis,
                             fold$depth[, panel, drop = FALSE])
    models <- fit_activity_models(fold$source, readout$activity)
    base <- pmax(fold$destination_basis %*% readout$depth, 0)
    error <- sweep(fold$y_validation[, panel, drop = FALSE] - base, 2L,
                   readout$scale, "/")
    lapply(models, function(model) {
        score <- predict_activity(fold$destination_z, fold$destination_basis, model)
        full <- model_expression(base, score, readout$loading)
        shift <- sweep(full - base, 2L, readout$scale, "/")
        gain <- rowSums(shift * (2 * error - shift)) / sqrt(length(panel))
        list(score = score, gain = gain)
    })
}

choose_gate <- function(validation) {
    scores <- unlist(lapply(validation, function(fold) fold$score), use.names = FALSE)
    positive <- scores[scores > 0]
    thresholds <- if (length(positive)) {
        unique(c(0, as.numeric(quantile(positive, seq(0.025, 0.975, length.out = 39L)))))
    } else 0
    # Score the routed change in squared error over all validation cells.
    # Demand a positive margin in each specimen with a minimum open support.
    margin <- vapply(thresholds, function(threshold) {
        min(vapply(validation, function(fold) {
            open <- fold$score > threshold
            if (sum(open) < max(6L, ceiling(log2(length(open))))) return(-Inf)
            gain <- ifelse(open, fold$gain, 0)
            mean(gain) - 1.5 * sd(gain) / sqrt(length(gain))
        }, numeric(1)))
    }, numeric(1))
    best <- which.max(margin)
    list(threshold = thresholds[best], margin = margin[best])
}

distinct_bank <- function(candidates) {
    margins <- vapply(candidates, `[[`, numeric(1), "margin")
    ranked <- order(margins, decreasing = TRUE, method = "radix")
    accepted <- list()
    for (index in ranked) {
        candidate <- candidates[[index]]
        overlaps <- vapply(accepted, function(other) {
            2L * length(intersect(candidate$panel, other$panel)) >
                min(length(candidate$panel), length(other$panel))
        }, logical(1))
        if (any(overlaps)) next
        accepted[[length(accepted) + 1L]] <- candidate
        if (length(accepted) == 8L) break
    }
    accepted
}

fit_panel <- function(candidate, y, source) {
    target <- y[, candidate$panel, drop = FALSE]
    depth <- depth_coefficients(source$basis, target)
    readout <- target_readout(target, source$basis, depth)
    candidate$activity <- fit_activity_models(source, readout$activity,
                                              candidate$mode)[[candidate$mode]]
    candidate$state <- source$state
    candidate$spec <- source$spec
    candidate$depth <- readout$depth
    candidate$loading <- readout$loading
    candidate
}

learn <- function(train, bank = FALSE) {
    x <- as.matrix(train$x)
    y <- as.matrix(train$y)
    exposure <- train$exposure
    stopifnot(nrow(x) == nrow(y), nrow(x) == length(exposure),
              nrow(x) == length(train$donor), ncol(x) > 0L,
              all(is.finite(exposure) & exposure > 0))
    splits <- training_splits(train$donor)
    stopifnot(length(splits) == 2L, all(lengths(lapply(splits, `[[`, "all")) >= 8L))
    empty <- list(primary = list(panel = integer(), threshold = Inf), bank = list())
    if (ncol(y) < 2L) return(empty)
    panels <- nominate_panels(y, exposure, splits)
    if (!length(panels)) return(empty)

    folds <- list(prepare_fold(x, y, exposure, splits[[2]]$all, splits[[1]]$validation),
                  prepare_fold(x, y, exposure, splits[[1]]$all, splits[[2]]$validation))
    best <- list(panel = panels[[1]], mode = "additive", threshold = Inf, margin = 0)
    qualified <- list()
    for (panel in panels) {
        validation <- lapply(folds, function(fold) validate_panel(panel, fold))
        panel_best <- list(panel = panel, mode = "additive", threshold = Inf, margin = 0)
        for (mode in names(validation[[1]])) {
            gate <- choose_gate(lapply(validation, `[[`, mode))
            if (gate$margin > panel_best$margin) {
                panel_best <- list(panel = panel, mode = mode, threshold = gate$threshold,
                                   margin = gate$margin)
            }
        }
        if (panel_best$margin > best$margin) best <- panel_best
        if (bank && panel_best$margin > 0) qualified[[length(qualified) + 1L]] <- panel_best
    }
    source <- source_design(x, exposure, as.character(train$donor))
    primary <- fit_panel(best, y, source)
    accepted <- distinct_bank(qualified)
    bank_fits <- if (length(accepted)) {
        c(list(primary), lapply(accepted[-1L], fit_panel, y = y, source = source))
    } else list()
    list(primary = primary, bank = bank_fits)
}

predict_tile <- function(fit, query) {
    n <- length(query$id)
    if (length(fit$panel) && n > 0L) {
        stopifnot(n == nrow(query$x), n == length(query$exposure),
                  all(is.finite(query$exposure) & query$exposure > 0))
        basis <- exposure_basis(query$exposure, fit$spec)
        z <- visible_features(as.matrix(query$x), basis, fit$state)
        score <- predict_activity(z, basis, fit$activity)
        base <- pmax(basis %*% fit$depth, 0)
        full <- model_expression(base, score, fit$loading)
    } else {
        score <- numeric(n)
        base <- full <- matrix(numeric(), nrow = n, ncol = length(fit$panel))
    }
    open <- score > fit$threshold
    routed <- base
    routed[open, ] <- full[open, , drop = FALSE]
    list(id = query$id, selected = fit$panel, open = open, score = score,
         base = base, full = full, routed = routed)
}

args <- commandArgs(trailingOnly = TRUE)
bank <- length(args) == 4L && args[4L] == "bank"
if (length(args) != 3L && !bank) {
    stop("Usage: Rscript module_first.R TRAIN.rds TEST_X.rds OUTPUT_DIR [bank]")
}
if (!requireNamespace("Matrix", quietly = TRUE)) {
    warning("Matrix is unavailable. Input matrices must be ordinary dense matrices.")
}
fit <- learn(readRDS(args[1]), bank = bank)
query <- readRDS(args[2])
result <- predict_tile(fit$primary, query)
dir.create(args[3], recursive = TRUE, showWarnings = FALSE)
saveRDS(result, file.path(args[3], "module.rds"))
if (bank) {
    fields <- c("id", "selected", "score", "open")
    predictions <- if (length(fit$bank)) {
        other <- lapply(fit$bank[-1L], function(panel) predict_tile(panel, query)[fields])
        c(list(result[fields]), other)
    } else list()
    saveRDS(predictions, file.path(args[3], "bank.rds"))
}
