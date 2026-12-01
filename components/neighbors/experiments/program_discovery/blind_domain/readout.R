# Static summary from the scored evidence; each row is one matched plant.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("Usage: readout.R EVIDENCE_DIRECTORY")
out <- args[1L]
single <- subset(read.delim(file.path(out, "domain.tsv")), arm == "matched")
bank <- subset(read.delim(file.path(out, "bank.tsv")), arm == "matched")
totals <- cbind(bio_spikes_in, bio_spikes, bg_spikes_in, bg_spikes) ~ seed + percent + method
single <- aggregate(totals, single, sum)
bank$method <- paste0("top", bank$budget)
bank <- aggregate(totals, bank, sum)

panel <- function(d, methods, labels, title) {
  seeds <- sort(unique(d$seed))
  designs <- expand.grid(seed = seeds, percent = c(10L, 2L))
  plot.new()
  plot.window(xlim = c(-1.85, 2 * length(methods)), ylim = c(0, 7.65), xaxs = "i", yaxs = "i")
  title(main = title, adj = 0, cex.main = 1.13, col.main = "#172D3B")
  for (j in seq_along(methods)) {
    x <- (j - 1L) * 2
    text(x + 1, 7.3, labels[j], font = 2L, cex = .95)
    text(x + .52, 6.78, "State", col = "#09685E", cex = .78)
    text(x + 1.48, 6.78, "Depth", col = "#9A4919", cex = .78)
    for (i in seq_len(nrow(designs))) {
      rec <- d[d$method == methods[j] & d$seed == designs$seed[i] &
                 d$percent == designs$percent[i], ]
      stopifnot(nrow(rec) == 1L)
      fractions <- c(rec$bio_spikes_in / rec$bio_spikes, rec$bg_spikes_in / rec$bg_spikes)
      ypos <- 6.25 - (i - 1L) - ifelse(i > length(seeds), .23, 0)
      for (k in seq_along(fractions)) {
        left <- x + k - 1L
        color <- if (k == 1L) "#087C70" else "#B14F17"
        fill <- grDevices::colorRampPalette(c("#F1F4F4", color))(101L)[1L + round(100 * fractions[k])]
        rect(left + .06, ypos - .41, left + .94, ypos + .41, col = fill, border = NA)
        text(left + .5, ypos, sprintf("%.0f%%", 100 * fractions[k]), cex = .96,
             col = if (fractions[k] > .58) "white" else "#20343F")
      }
      if (j == 1L) text(-.05, ypos, paste0(designs$percent[i], "%  /  ", seeds[(i - 1L) %% length(seeds) + 1L]),
                        adj = 1, cex = .82)
    }
  }
}
png(file.path(out, "retention.png"), width = 1680, height = 750, res = 132)
par(mfrow = c(1L, 2L), mar = c(.6, 1, 2.8, .8), oma = c(2.4, .3, 3.2, .3),
    family = "sans", bg = "white")
panel(single, c("context_first", "module_first", "ridge_adjusted", "ridge_unadjusted"),
      c("Cues first", "Genes first", "Adj. ridge¹", "Ridge¹"),
      "One learned tile")
panel(bank, c("top1", "top4", "top8"), c("1 tile", "Up to 4", "Up to 8"),
      "Several tiles allowed · fresh plants")
mtext("Which planted measurements landed inside the tiles?", side = 3, outer = TRUE,
      line = 1.4, font = 2L, cex = 1.4, col = "#172D3B")
mtext("Cells and genes must both be selected. Percentages count positive planted increments across two held-out embryos.",
      side = 3, outer = TRUE, line = .05, cex = .92)
mtext("Rows give the fraction of cells carrying each signal and the plant seed.  ¹The adjusted ridge removes depth effects. The other ridge can use depth to predict the targets.",
      side = 1, outer = TRUE, line = 1, cex = .84)
invisible(dev.off())
