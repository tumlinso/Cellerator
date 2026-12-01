# Follow-up ranking rules fit only on the two discovery embryos. Variables
# describing the common fixture and the planted edits are owned by hybrid.R.
target_moments <- function(y, Q, main_space) {
  n <- nrow(y)
  explained <- rowSums(as.matrix(crossprod(y, main_space))^2)
  resid_var <- pmax(0, (colSums(y^2) - explained) / n)
  covariance <- t(as.matrix(crossprod(y, Q))) / n
  usable <- resid_var > 1e-12
  correlation <- covariance
  correlation[, !usable] <- 0
  correlation[, usable] <- sweep(covariance[, usable, drop = FALSE], 2,
                                  sqrt(resid_var[usable]), "/")
  list(covariance = covariance, correlation = correlation)
}

donor_stats <- function(y, basis, rows) {
  main_space <- qr.Q(basis$reg)[, seq_len(basis$reg$rank), drop = FALSE]
  list(original = target_moments(y, basis$Q, main_space),
       Q = basis$Q, main_space = main_space, rows = rows)
}

top16_agreement <- function(correlation, agreement) {
  # Sparse genes supported by the same cells can be mathematically tied.
  # Share the last slots among ties when scoring a candidate pair.
  priority <- round(abs(correlation), 12L)
  at <- length(priority) - 15L
  cutoff <- sort(priority, partial = at)[at]
  above <- priority > cutoff
  tied <- priority == cutoff
  (sum(agreement[above]) + (16L - sum(above)) * mean(agreement[tied])) / 16
}

compare_tiles <- function(donors, edited, exact, basis, fit, test, key) {
  moments <- lapply(donors, function(donor) {
    result <- donor$original
    block_stats <- target_moments(edited[donor$rows, , drop = FALSE], donor$Q, donor$main_space)
    for (name in names(result)) result[[name]][, block] <- block_stats[[name]]
    result
  })
  cov_product <- moments[[1]]$covariance * moments[[2]]$covariance
  cor_first <- moments[[1]]$correlation
  cor_second <- moments[[2]]$correlation
  cor_product <- cor_first * cor_second
  # Choose the strongest 16 in one discovery specimen and score agreement
  # on those genes in the other; average both choices.
  panel_agreement <- vapply(seq_len(nrow(exact)), function(j) {
    (top16_agreement(cor_first[j, ], cor_product[j, ]) +
       top16_agreement(cor_second[j, ], cor_product[j, ])) / 2
  }, numeric(1))
  methods <- list(pooled_energy = list(score = rowSums(exact^2), targets = abs(exact)),
                  specimen_covariance = list(score = rowSums(cov_product), targets = cov_product),
                  specimen_correlation = list(score = rowSums(cor_product), targets = cor_product),
                  top16_transfer = list(score = panel_agreement, targets = cor_product))
  do.call(rbind, lapply(names(methods), function(method) {
    rule <- methods[[method]]
    j <- which.max(rule$score)
    panel <- head(order(rule$targets[j, ], decreasing = TRUE), 16L)
    at_true <- head(order(rule$targets[true_pair, ], decreasing = TRUE), 16L)
    values <- as.matrix(target_data[, panel])
    changed <- which(panel %in% block)
    if (length(changed)) values[, changed] <- edited[, match(panel[changed], block), drop = FALSE]
    beta <- qr.coef(basis$reg, values[fit, , drop = FALSE])
    beta[is.na(beta)] <- 0
    residual <- values[test, , drop = FALSE] - design[test, , drop = FALSE] %*% beta
    q <- (products[test, j] - design[test, , drop = FALSE] %*% basis$coef[, j]) / basis$scale_q[j]
    gain <- residual^2 - (residual - tcrossprod(drop(q), exact[j, panel]))^2
    cbind(key, method, true_pair_rank = pair_rank(rule$score), known_pair_hits = sum(block %in% at_true),
          selected_pair = j, selected_A_id = f$gene_id[inputs[pair_ids[1, j]]],
          selected_C_id = f$gene_id[inputs[pair_ids[2, j]]],
          selected_A = f$gene_name[inputs[pair_ids[1, j]]],
          selected_C = f$gene_name[inputs[pair_ids[2, j]]], blind_panel_hits = sum(panel %in% block),
          baseline_mse = mean(residual^2), blind_gain_45 = mean(gain[f$donor[test] == "embryo_45", ]),
          blind_gain_47 = mean(gain[f$donor[test] == "embryo_47", ]),
          selected_targets = paste(f$gene_id[targets[panel]], collapse = "|"))
  }))
}
