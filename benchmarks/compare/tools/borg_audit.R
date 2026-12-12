# Runs BORG on one comparison case. Called by borg_.py with:  Rscript borg_audit.R <case folder>
# Reads data.csv (with its __split__ column) and meta.json; writes borg.json.
#
# BORG 0.3.1 in validation mode, as its guide shows for checking a split that already exists:
#   borg(data, train_idx = ..., test_idx = ..., target = ..., groups = ..., time = ...)
# with the group and time columns only when the case's user knows them (a hidden group has no column). Defaults
# everywhere else. BORG stops with an error ("BORG HARD VIOLATION: ...") when the indices overlap, when a group is
# on both sides or when test rows predate training rows; that message is its finding and is recorded as such.
# Otherwise it returns a BorgRisk object, whose risks (type, severity, description) are recorded.
suppressPackageStartupMessages({
  library(BORG)
  library(jsonlite)
})

case <- commandArgs(TRUE)[1]
meta <- fromJSON(file.path(case, "meta.json"))
df <- read.csv(file.path(case, "data.csv"), stringsAsFactors = FALSE, check.names = FALSE)
split <- df[["__split__"]]
df[["__split__"]] <- NULL
args <- list(train_idx = which(split == "train"), test_idx = which(split == "test"), target = meta$label)
if (!is.null(meta$group_col) && meta$group_col %in% names(df)) args$groups <- meta$group_col
if (!is.null(meta$time_col) && meta$time_col %in% names(df)) {
  df[[meta$time_col]] <- as.POSIXct(df[[meta$time_col]], tz = "UTC")
  args$time <- meta$time_col
}
out <- list(version = as.character(packageVersion("BORG")), given = names(args)[names(args) %in% c("groups", "time")])
start <- Sys.time()
result <- tryCatch(do.call(borg, c(list(df), args)), error = function(e) e)
if (inherits(result, "error")) {
  message <- conditionMessage(result)
  out$hard_violation <- if (grepl("BORG HARD VIOLATION", message, fixed = TRUE)) message else NULL
  out$error <- if (is.null(out$hard_violation)) message else NULL
  out$risks <- list()
} else {
  out$risks <- lapply(result@risks, function(r) list(type = r$type, severity = r$severity,
                                                     description = r$description,
                                                     source_object = r$source_object))
  out$is_valid <- result@is_valid
}
out$seconds <- as.numeric(Sys.time() - start, units = "secs")
write(toJSON(out, auto_unbox = TRUE, null = "null", na = "null", digits = 8), file.path(case, "borg.json"))
