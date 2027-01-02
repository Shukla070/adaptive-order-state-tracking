# Prints cohort sizes only: number of stays, positives and hourly rows. No patient rows.
args <- commandArgs(trailingOnly = TRUE)
src <- if (length(args)) args[1L] else "miiv"
published <- c(mortality24 = 52045, aki = 66032)   # YAIB paper, MIMIC-IV
for (task in c("mortality24", "aki")) {
  d <- file.path("../data", task, src)
  if (!file.exists(file.path(d, "outc.parquet"))) { cat(task, ": no cohort\n"); next }
  o <- as.data.frame(arrow::read_parquet(file.path(d, "outc.parquet")))
  stays <- length(unique(o$stay_id)); pos <- length(unique(o$stay_id[o$label %in% 1]))
  cat(sprintf("%-12s stays %s (published for MIMIC-IV: %s), stays with the event %s (%.1f%%), label rows %s\n",
              task, format(stays, big.mark = ","), format(published[[task]], big.mark = ","),
              format(pos, big.mark = ","), 100 * pos / stays, format(nrow(o), big.mark = ",")))
}
