# Fourfold training-size comparison with one fixed plant and query per seed and arm.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2L || length(args) > 3L) {
  stop("Usage: scale.R SCRATCH_DIR EVIDENCE.tsv [EMBRYO_ROOT]")
}
script_arg <- grep("^--file=", commandArgs(), value = TRUE)
here <- dirname(normalizePath(sub("^--file=", "", script_arg)))
scratch <- args[[1L]]
output <- args[[2L]]
embryo_root <- if (length(args) == 3L) args[[3L]] else "/mnt/block/embryo"
dir.create(scratch, recursive = TRUE, showWarnings = FALSE)
Sys.setenv(OPENBLAS_NUM_THREADS = "1", OMP_NUM_THREADS = "1",
           MKL_NUM_THREADS = "1", BLIS_NUM_THREADS = "1")
suppressPackageStartupMessages(library(Matrix))

run_r <- function(script, arguments, log) {
  message("Running ", basename(script), "; log: ", log)
  status <- system2(file.path(R.home("bin"), "Rscript"),
                    c("--vanilla", shQuote(c(script, arguments))), stdout = log, stderr = log)
  if (status != 0L) stop("See ", log)
  TRUE
}

sample_per_donor <- function(donor, specimens, count, seed) {
  set.seed(seed)
  sort(unlist(lapply(specimens, function(specimen) {
    rows <- which(donor == specimen)
    stopifnot(length(rows) >= count)
    rows[sample.int(length(rows), count)]
  }), use.names = FALSE))
}

train_donors <- c("embryo_44", "embryo_46")
test_donors <- c("embryo_45", "embryo_47")
large_path <- file.path(scratch, "large.rds")
if (!file.exists(large_path)) {
  run_r(file.path(here, "..", "biological_prepare.R"), c(large_path, embryo_root, 6000L),
        file.path(scratch, "large.log"))
}
original <- readRDS(large_path)
stopifnot(identical(rownames(original$X), original$cell_id),
          all(table(original$donor) == 6000L),
          setequal(original$donor, c(train_donors, test_donors)))
test_rows <- sample_per_donor(original$donor, test_donors, 1500L, 70103L)
rows <- sort(c(which(original$donor %in% train_donors), test_rows))
original$X <- original$X[rows, , drop = FALSE]
for (field in c("donor", "day", "batch", "cell_id")) original[[field]] <- original[[field]][rows]
stopifnot(identical(rownames(original$X), original$cell_id),
          all(table(original$donor[original$donor %in% train_donors]) == 6000L),
          all(table(original$donor[original$donor %in% test_donors]) == 1500L))
query_original_ids <- original$cell_id[original$donor %in% test_donors]
training_donor <- original$donor[original$donor %in% train_donors]
training_rows <- sample_per_donor(training_donor, train_donors, 1500L, 13513L)
fixture_input <- file.path(scratch, "four_specimens.rds")
saveRDS(original, fixture_input, compress = FALSE)
rm(original)
invisible(gc())

seeds <- c(81421L, 92647L, 105229L)
cases <- expand.grid(arm = c("matched", "sham"), seed = seeds, stringsAsFactors = FALSE)
case_path <- function(seed, arm) {
  path <- file.path(scratch, paste0("seed_", seed))
  if (arm == "sham") path <- file.path(path, "sham")
  path
}
query_path <- function(path) file.path(path, "test_x.rds")
query_files <- function(path) c(query_path(path), file.path(path, c("test_y.rds", "truth.rds")))
fit_path <- function(path, size) file.path(path, paste0("fit_", size))
subset_train <- function(train, rows) {
  list(x = train$x[rows, , drop = FALSE], y = train$y[rows, , drop = FALSE],
       donor = train$donor[rows], id = train$id[rows], exposure = train$exposure[rows])
}

# Fixture eligibility and the feature panel use the larger training cohort.
# Create each plant once so adding training cells cannot change the comparison's
# target panel, query rows, normalized measurements, spike arrays or assignments.
for (seed in seeds) {
  run_r(file.path(here, "fixture.R"), c(fixture_input, case_path(seed, "matched"), seed, ".02"),
        file.path(scratch, paste0("fixture_", seed, ".log")))
}
jobs <- list()
protected_files <- character()
for (case in seq_len(nrow(cases))) {
  path <- case_path(cases$seed[case], cases$arm[case])
  full_path <- file.path(path, "train.rds")
  full <- readRDS(full_path)
  small <- subset_train(full, training_rows)
  stopifnot(identical(full$donor, training_donor), !anyDuplicated(full$id),
            length(small$id) == 3000L, all(table(small$donor) == 1500L))
  small_path <- file.path(path, "train_1500.rds")
  saveRDS(small, small_path, compress = FALSE)
  stopifnot(identical(small, readRDS(small_path)),
            identical(small, subset_train(full, match(small$id, full$id))))
  protected_files <- c(protected_files, full_path, small_path, query_files(path))
  for (size in c(1500L, 6000L)) {
    fit <- fit_path(path, size)
    dir.create(fit, showWarnings = FALSE)
    train <- if (size == 1500L) small_path else full_path
    jobs[[length(jobs) + 1L]] <- list(script = file.path(here, "module_first.R"),
      arguments = c(train, query_path(path), fit), log = file.path(fit, "fit.log"))
  }
}
rm(full, small)
before <- tools::md5sum(protected_files)
stopifnot(!anyNA(before))
success <- parallel::mclapply(jobs, function(job) do.call(run_r, job),
                              mc.cores = 2L, mc.allow.recursive = FALSE)
stopifnot(all(vapply(success, isTRUE, logical(1))),
          identical(before, tools::md5sum(protected_files)))

# Only now read targets and truth. The sham permuted the state panel within
# donors. Score its actual inserted spikes and its matched labels separately.
score_case <- function(seed, arm) {
  path <- case_path(seed, arm)
  query <- readRDS(query_path(path))
  observed <- readRDS(file.path(path, "test_y.rds"))
  truth <- readRDS(file.path(path, "truth.rds"))
  query_rows <- match(query$id, truth$cells$id)
  cells <- truth$cells[query_rows, , drop = FALSE]
  targets <- colnames(observed$y)
  state <- match(truth$biology_genes, targets)
  technical <- match(truth$background_genes, targets)
  stopifnot(identical(query$id, observed$id), identical(query$id, cells$id),
            identical(query$donor, cells$donor), identical(cells$original_id, query_original_ids),
            identical(truth$arm, arm), seed == truth$seed, truth$fraction == .02,
            identical(query, readRDS(query_path(case_path(seed, "matched")))),
            !anyNA(c(state, technical)), !anyDuplicated(c(state, technical)))
  result <- list()
  for (size in c(1500L, 6000L)) {
    fit <- readRDS(file.path(fit_path(path, size), "module.rds"))
    selected <- fit$selected
    stopifnot(identical(fit$id, query$id), is.logical(fit$open),
              length(fit$open) == length(query$id), !anyNA(fit$open),
              length(selected) <= 16L, !anyDuplicated(selected), all(selected %in% seq_along(targets)))
    selected_state <- state %in% selected
    selected_technical <- technical %in% selected
    for (specimen in test_donors) {
      r <- which(query$donor == specimen)
      opened <- fit$open[r]
      state_label <- cells$biology[r]
      state_inserted <- cells$biology_inserted[r]
      technical_inserted <- cells$background[r]
      state_spikes <- truth$biology_spike[query_rows[r], , drop = FALSE] > 0
      technical_spikes <- truth$background_spike[query_rows[r], , drop = FALSE] > 0
      stopifnot(length(r) == 1500L, sum(state_label) == 30L,
                sum(state_inserted) == 30L, sum(technical_inserted) == 30L,
                identical(rowSums(state_spikes) > 0, state_inserted),
                identical(rowSums(technical_spikes) > 0, technical_inserted))
      result[[length(result) + 1L]] <- data.frame(seed, arm, specimen, train_per_donor = size,
        test_cells = length(r), opens = sum(opened), panel_genes = length(selected),
        selected_targets = paste(targets[selected], collapse = ","),
        state_genes = sum(selected_state), technical_genes = sum(selected_technical),
        state_label_cells = sum(state_label), state_label_open = sum(opened & state_label),
        state_inserted_cells = sum(state_inserted), state_inserted_open = sum(opened & state_inserted),
        technical_inserted_cells = sum(technical_inserted),
        technical_inserted_open = sum(opened & technical_inserted),
        both_inserted_cells = sum(state_inserted & technical_inserted),
        both_inserted_open = sum(opened & state_inserted & technical_inserted),
        neither_inserted_open = sum(opened & !state_inserted & !technical_inserted),
        opened_entries = sum(opened) * length(selected),
        opened_nonzero_entries = sum(observed$y[r[opened], selected, drop = FALSE] > 0),
        state_support = sum(state_inserted) * length(state),
        state_support_retained = sum(opened & state_inserted) * sum(selected_state),
        technical_support = sum(technical_inserted) * length(technical),
        technical_support_retained = sum(opened & technical_inserted) * sum(selected_technical),
        state_spikes = sum(state_spikes),
        state_spikes_retained = sum(state_spikes[opened, selected_state, drop = FALSE]),
        technical_spikes = sum(technical_spikes),
        technical_spikes_retained = sum(technical_spikes[opened, selected_technical, drop = FALSE]))
    }
  }
  do.call(rbind, result)
}
results <- lapply(seq_len(nrow(cases)), function(case) score_case(cases$seed[case], cases$arm[case]))
dir.create(dirname(output), recursive = TRUE, showWarnings = FALSE)
write.table(do.call(rbind, results), output, sep = "\t", quote = FALSE, row.names = FALSE)
