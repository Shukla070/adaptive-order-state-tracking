# Prepare MIMIC-IV v2.2 for YAIB-cohorts on a machine with little disk space and memory.
#
# Run inside the YAIB-cohorts container, from its R folder (see run_cohorts.sh).
# It uses ricu's own import code, with two differences:
#   1. chartevents and labevents are read in pieces from the compressed file, because ricu's importer
#      first unpacks the whole file to disk. The pieces go through ricu's own split and merge functions.
#   2. ricu only accepts a data source when all 31 tables exist. Tables that no concept in the YAIB
#      dictionary reads are written as empty tables, so they need not be downloaded.
# Prints table names, row counts and pass/fail only. ricu's parsing warnings quote cell values, so
# warnings and errors are never printed: they are written to import_details.log in the data folder.
#
# Usage: Rscript import_miiv.R [--chunk 5000000] [--no-count-check]

args  <- commandArgs(trailingOnly = TRUE)
chunk <- if ("--chunk" %in% args) as.integer(args[which(args == "--chunk") + 1L]) else 5000000L
check_counts <- !("--no-count-check" %in% args)

if (!nzchar(Sys.getenv("RICU_DATA_PATH"))) {
  Sys.setenv(RICU_DATA_PATH = yaml::yaml.load_file("../config.yaml")$ricu_data_path)
}
suppressWarnings(suppressPackageStartupMessages(library(ricu)))

dir <- file.path(Sys.getenv("RICU_DATA_PATH"), "miiv")
log <- file.path(dir, "import_details.log")
if (!dir.exists(dir)) { cat("FAILED: no folder", dir, "\n"); quit(status = 1L) }

quietly <- function(expr, what) {
  note <- function(kind, c) cat(format(Sys.time()), what, kind, conditionMessage(c), "\n", file = log, append = TRUE)
  n_warn <- 0L
  ok <- tryCatch({
    withCallingHandlers(expr,
      warning = function(w) { note("warning:", w); n_warn <<- n_warn + 1L; invokeRestart("muffleWarning") },
      message = function(m) { note("message:", m); invokeRestart("muffleMessage") })
    TRUE
  }, error = function(e) { note("ERROR:", e); FALSE })
  list(ok = ok, warnings = n_warn)
}

# Tables read by at least one concept, from the same dictionary YAIB-cohorts loads.
concept_path <- file.path("..", "ricu-extensions", "configs", c("chemistry", "circulatory", "demographics",
  "hematology", "medications", "misc", "outcomes", "output", "vitals"))
tables_in <- function(x) {
  if (!is.list(x)) return(NULL)
  c(if (!is.null(names(x))) x[["table"]], unlist(lapply(unname(x), tables_in)))
}
dict <- ricu:::read_dictionary("concept-dict", concept_path)
used <- unique(unlist(lapply(dict, function(cn) tables_in(cn$sources$miiv))))
used <- union(used, c("patients", "admissions", "icustays"))
# Some concept functions read a table directly, which the dictionary does not show: the ICU mortality
# label reads transfers. Find those in the callback code, so that none of them is left empty.
code <- unlist(lapply(list.files("../ricu-extensions/callbacks", full.names = TRUE), readLines, warn = FALSE))
hits <- unlist(regmatches(code, gregexpr('env\\[\\["[a-z_]+"\\]\\]', code)))
direct <- unique(gsub('env\\[\\["|"\\]\\]', "", hits))

tbls <- as_tbl_cfg(ricu:::load_src_cfg("miiv")[[1L]])
tbls <- vctrs::vec_chop(tbls)
names(tbls) <- vapply(tbls, ricu:::tbl_name, character(1L))
used <- union(used, intersect(direct, names(tbls)))   # other databases' tables drop out here
if (length(used) < 5L || length(setdiff(used, names(tbls)))) { cat("FAILED: could not work out the tables\n"); quit(status = 1L) }

raw_file <- function(x) file.path(dir, ricu:::raw_file_name(x))
fst_file <- function(x) file.path(dir, unlist(ricu:::fst_file_name(x)))
rows     <- function(x) sum(vapply(fst_file(x), function(f) nrow(fst::fst(f)), numeric(1L)))

import_in_pieces <- function(x) {
  name <- ricu:::tbl_name(x)
  tmp  <- tempfile(); dir.create(tmp); on.exit(unlink(tmp, recursive = TRUE))
  spec <- ricu:::col_spec(x)
  pfun <- ricu:::partition_fun(x, orig_names = TRUE)
  con  <- gzfile(raw_file(x), open = "rt", encoding = "UTF-8")
  on.exit(close(con), add = TRUE)
  head <- readLines(con, n = 1L)
  piece <- file.path(tmp, "piece.csv"); i <- 0L
  repeat {
    lines <- readLines(con, n = chunk)
    if (!length(lines)) break
    i <- i + 1L
    writeLines(c(head, lines), piece, useBytes = TRUE)
    rm(lines); gc()
    dat <- readr::read_csv(piece, col_types = spec, progress = FALSE, lazy = FALSE)
    ricu:::report_problems(dat, basename(raw_file(x)))
    ricu:::split_write(dat, pfun, tmp, i, NULL, name, NULL)
    rm(dat); gc()
    unlink(piece)
    cat("   ", name, format(i * chunk, big.mark = ",", scientific = FALSE), "rows read\n")
  }
  for (p in seq_len(ricu:::n_part(x))) {
    part <- file.path(tmp, paste0("part_", p))
    ricu:::merge_fst_chunks(part, file.path(dir, name), ricu:::ricu_cols(x), ricu:::orig_cols(x),
                            ricu:::partition_col(x, orig_names = TRUE), NULL, name, NULL)
    unlink(part, recursive = TRUE); gc()
  }
}

write_empty <- function(x) {
  cols <- ricu:::ricu_cols(x)
  dat  <- readr::read_csv(I(paste0(paste(ricu:::orig_cols(x), collapse = ","), "\n")),
                          col_types = ricu:::col_spec(x), progress = FALSE)
  dat  <- ricu:::rename_cols(data.table::setDT(dat), cols, ricu:::orig_cols(x))
  for (f in fst_file(x)) { dir.create(dirname(f), showWarnings = FALSE, recursive = TRUE); fst::write_fst(dat, f) }
}

missing <- used[!file.exists(vapply(tbls[used], raw_file, character(1L)))]
if (length(missing)) { cat("FAILED: files not found for:", paste(missing, collapse = ", "), "\n"); quit(status = 1L) }

failed <- character()
for (n in names(tbls)) {
  x <- tbls[[n]]
  done <- file.path(dir, paste0(".done_", n))
  if (file.exists(done)) { cat(sprintf("%-20s already imported\n", n)); next }
  unlink(fst_file(x))
  if (!(n %in% used)) {
    r <- quietly(write_empty(x), n)
    cat(sprintf("%-20s not used, empty table %s\n", n, if (r$ok) "written" else "FAILED"))
  } else {
    start <- Sys.time()
    r <- quietly(if (ricu:::n_part(x) > 1L) import_in_pieces(x) else ricu:::import_tbl(x, dir), n)
    got <- if (r$ok) rows(x) else NA; want <- ricu:::n_row(x)
    if (r$ok && check_counts && !isTRUE(got == want)) r$ok <- FALSE
    cat(sprintf("%-20s %s  rows %s, expected %s, warnings %d, %.1f min\n", n, if (r$ok) "OK    " else "FAILED",
                format(got, big.mark = ","), format(want, big.mark = ","), r$warnings,
                as.numeric(difftime(Sys.time(), start, units = "mins"))))
  }
  if (r$ok) file.create(done) else failed <- c(failed, n)
}
if (length(failed)) { cat("\nIMPORT FAILED for:", paste(failed, collapse = ", "), "\n"); quit(status = 1L) }
cat("\nIMPORT OK\n")
