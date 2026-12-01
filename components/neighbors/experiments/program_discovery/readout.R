args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("usage: readout.R evidence-directory")
evidence <- args[[1L]]
exact <- subset(read.delim(file.path(evidence, "hybrid_exact.tsv")), condition == "planted")
sketch <- subset(read.delim(file.path(evidence, "hybrid_sketch.tsv")), condition == "planted")

groups <- data.frame(prevalence = c(1, .1, .1, .02, .02),
                     scope = c("global", "global", "context", "global", "context"))
labels <- c("All cells\nGlobal", "10% plant\nGlobal", "10% plant\nContext",
            "2% plant\nGlobal", "2% plant\nContext")
widths <- c(32L, 128L, 512L)
ink <- "#172533"
colors <- c(ink, "#B85632", "#24779D", "#25815D")
symbols <- c(18L, 16L, 17L, 15L)
offsets <- c(-.25, -.083, .083, .25)

draw_metric <- function(exact_field, sketch_field, y_limits, ticks, title, ylabel) {
  plot(NA, xlim = c(.54, 5.46), ylim = y_limits, xlab = "", ylab = "", axes = FALSE,
       xaxs = "i", yaxs = "i")
  rect(1.5, min(y_limits), 3.5, max(y_limits), col = "#F2F6F7", border = NA)
  abline(h = ticks, col = "#DBE4E9")
  axis(2, at = ticks, las = 1, col = NA, col.ticks = NA, col.axis = ink)
  axis(1, at = seq_len(nrow(groups)), labels = labels, tick = FALSE, col.axis = ink,
       line = .2, cex.axis = .86)
  mtext(ylabel, side = 2, line = 2.9, cex = .83, col = ink)
  title(main = title, adj = 0, cex.main = 1.03, col.main = ink)
  for (i in seq_len(nrow(groups))) {
    g <- groups[i, ]
    direct <- exact[exact$prevalence == g$prevalence & exact$scope == g$scope, exact_field]
    stopifnot(length(direct) == 1L)
    points(i + offsets[1L], direct, col = colors[1L], pch = symbols[1L], cex = 1.3)
    for (j in seq_along(widths)) {
      samples <- sketch[sketch$prevalence == g$prevalence & sketch$scope == g$scope &
                        sketch$width == widths[j], sketch_field]
      stopifnot(length(samples) == 5L)
      x <- i + offsets[j + 1L]
      segments(x, min(samples), x, max(samples), col = colors[j + 1L], lwd = 1.5)
      points(x, median(samples), col = colors[j + 1L], pch = symbols[j + 1L], cex = .94)
    }
  }
}

png(file.path(evidence, "readout.png"), width = 1780, height = 960,
    res = 180, type = "cairo", bg = "white")
par(mfrow = c(2, 1), mar = c(3.2, 4.85, 2.1, 1.1), oma = c(2, 0, 4.1, 0),
    family = "sans", mgp = c(2.7, .64, 0))
draw_metric("pair_rank", "pair_rank", c(123, -4), c(1, 30, 60, 90, 120),
            "A   Rank the planted pair among 120 candidates", "Pair rank")
draw_metric("hits_at_16", "hits_after_replay", c(-.24, 6.35), 0:6,
            "B   Recover the six planted targets in the top 16", "Planted targets recovered")
mtext("Planted programs on embryonic fibroblast expression", side = 3, outer = TRUE,
      line = 2.65, adj = .08, cex = 1.62, col = ink, font = 2)
mtext("Global scans use every discovery cell. Context scans use the supplied active subset.",
      side = 3, outer = TRUE, line = 1.53, adj = .08, cex = .82, col = ink)
mtext("Five sketch tables per run. Dots show medians and lines span five seeds. Panel B fixes the planted pair ID and exactly rescores 64 sketched targets.",
      side = 1, outer = TRUE, line = .65, adj = .055, cex = .70, col = ink)
par(oma = rep(0, 4), fig = c(.031, .98, .851, .893), new = TRUE, mar = rep(0, 4))
plot.new()
legend("left", legend = c("Exact", "32 buckets", "128 buckets", "512 buckets"),
       pch = symbols, col = colors, horiz = TRUE, bty = "n", pt.cex = 1.2, cex = .86)
invisible(dev.off())
