# Runs leakr on one comparison case. Called by leakr_.py with:  Rscript leakr_audit.R <case folder>
# Reads data.csv (with its __split__ column) and meta.json; writes leakr.json.
#
# leakr 0.1.0 as published: leakr_audit() runs no detector, because the registry finds none (its target-leakage
# and duplication detectors are in R/detectors/, a sub-folder that R does not build into a package). So this
# script records what leakr_audit() returns with its defaults, then runs the two detectors that the package
# contains and its README shows with run_detector(): the train/test detector (new_train_test_detector(), default
# threshold) on every case, and the temporal detector (new_temporal_detector(), default lookahead window) when the
# case's user knows the time column. No id column is passed: the cases have none.
suppressPackageStartupMessages({
  library(leakr)
  library(jsonlite)
})

case <- commandArgs(TRUE)[1]
meta <- fromJSON(file.path(case, "meta.json"))
df <- read.csv(file.path(case, "data.csv"), stringsAsFactors = FALSE, check.names = FALSE)
split <- df[["__split__"]]
df[["__split__"]] <- NULL
out <- list(version = as.character(packageVersion("leakr")), n_test = sum(split == "test"))
start <- Sys.time()

audit <- tryCatch(leakr_audit(df, target = meta$label, split = split), error = function(e) e)
out$audit_detectors_run <- if (inherits(audit, "error")) NULL else as.list(audit$meta$detectors_run)
out$audit_issues <- if (inherits(audit, "error")) NA else nrow(audit$summary)
out$audit_error <- if (inherits(audit, "error")) conditionMessage(audit) else NULL

tt <- run_detector(new_train_test_detector(), data = df, split = split)
out$train_test_overlaps <- tt$issues$count
out$train_test_severity <- tt$issues$severity

if (!is.null(meta$time_col) && meta$time_col %in% names(df)) {
  df[[meta$time_col]] <- as.POSIXct(df[[meta$time_col]], tz = "UTC")
  tm <- run_detector(new_temporal_detector(time_col = meta$time_col), data = df, split = split)
  out$temporal_leaks <- tm$evidence$n_leak
  out$temporal_severity <- tm$issues$severity
}
out$seconds <- as.numeric(Sys.time() - start, units = "secs")
write(toJSON(out, auto_unbox = TRUE, null = "null", na = "null", digits = 8), file.path(case, "leakr.json"))
