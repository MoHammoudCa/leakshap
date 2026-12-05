# Runs bioLeak on one LeakBench case. Called by bioleak.py with:
#   Rscript bioleak_audit.R <case folder> <audit|delta> <fixed|refit>
# Reads data.csv (its __split__ column is not used: bioLeak audits with its own cross-validation) and meta.json;
# writes bioleak_<mode>.json.
#
# audit: the use bioLeak's guide shows for a dataset whose split may leak (vignette "bioLeak-intro",
#   sections on make_split_plan, fit_resample and audit_leakage): 5-fold row-wise cross-validation
#   (group = "row_id"), learner glmnet, then audit_leakage() with the features as X_ref. Defaults everywhere,
#   except the permutation test: "fixed" shuffles labels without refitting (perm_refit = FALSE, a documented
#   option), "refit" uses bioLeak's default (refits up to 200 times).
# delta: delta_lsi() between the naive pipeline (row-wise CV) and the guarded one that bioLeak's guide builds
#   from a known group column (subject_grouped) or time column (time_series), on the same rows.
suppressPackageStartupMessages({
  library(bioLeak)
  library(jsonlite)
})
options(bioLeak.progress = FALSE)

args <- commandArgs(TRUE)
case <- args[1]; mode <- args[2]; perm <- if (length(args) > 2) args[3] else "fixed"
meta <- fromJSON(file.path(case, "meta.json"))
df <- read.csv(file.path(case, "data.csv"), stringsAsFactors = FALSE, check.names = FALSE)
df[["__split__"]] <- NULL
label <- meta$label
regression <- identical(meta$task, "regression")
if (!regression) df[[label]] <- factor(ifelse(df[[label]] == 1, "case", "control"), levels = c("control", "case"))
df$row_id <- seq_len(nrow(df))
special <- c(label, "row_id", meta$group_col, meta$time_col)
features <- setdiff(names(df), special)
for (col in features) if (!is.numeric(df[[col]])) df[[col]] <- as.numeric(as.factor(df[[col]]))
metric <- if (regression) "rmse" else "auc"
out <- list(version = as.character(packageVersion("bioLeak")), mode = mode, metric = metric)
start <- Sys.time()

naive <- make_split_plan(df, outcome = label, mode = "subject_grouped", group = "row_id", v = 5, seed = 1,
                         progress = FALSE)
fit_naive <- fit_resample(df[, c(features, label, "row_id")], outcome = label, splits = naive,
                          learner = "glmnet", metrics = metric, seed = 1, refit = TRUE)

if (mode == "audit") {
  X_ref <- df[, features, drop = FALSE]
  rownames(X_ref) <- df$row_id
  audit <- audit_leakage(fit_naive, metric = metric, X_ref = X_ref, seed = 1,
                         perm_refit = if (perm == "fixed") FALSE else "auto")
  dup <- audit@duplicates
  cross <- if (is.null(dup) || !nrow(dup)) 0L else sum(dup$cross_fold, na.rm = TRUE)
  target <- audit_target_assoc(audit)
  flagged <- if (is.null(target) || !nrow(target)) character(0) else target$feature[which(target$flag)]
  gap <- audit_perm_gap(audit)
  out$duplicate_pairs <- cross
  out$proxy_features <- flagged
  out$permutation_p <- if (is.null(gap) || !nrow(gap)) NA else gap$p_value[1]
  out$cv_score <- mean(fit_naive@metrics[[metric]], na.rm = TRUE)
} else {
  if (!is.null(meta$group_col) && meta$group_col %in% names(df)) {
    guarded <- make_split_plan(df, outcome = label, mode = "subject_grouped", group = meta$group_col, v = 5,
                               seed = 1, progress = FALSE)
    out$guarded_by <- "group"
  } else if (!is.null(meta$time_col) && meta$time_col %in% names(df)) {
    df[[meta$time_col]] <- as.numeric(as.POSIXct(df[[meta$time_col]], tz = "UTC"))
    guarded <- make_split_plan(df, outcome = label, mode = "time_series", time = meta$time_col, v = 5,
                               seed = 1, progress = FALSE)
    out$guarded_by <- "time"
  } else {
    out$error <- "no group or time column: bioLeak cannot build a guarded pipeline"
    write(toJSON(out, auto_unbox = TRUE, null = "null", na = "null", digits = 8), file.path(case, "bioleak_delta.json"))
    quit(status = 0)
  }
  fit_guarded <- fit_resample(df[, c(features, label, "row_id", setdiff(c(meta$group_col, meta$time_col), NULL))],
                              outcome = label, splits = guarded, learner = "glmnet", metrics = metric, seed = 1)
  result <- delta_lsi(fit_naive, fit_guarded, metric = metric)
  out$naive_score <- mean(fit_naive@metrics[[metric]], na.rm = TRUE)
  out$guarded_score <- mean(fit_guarded@metrics[[metric]], na.rm = TRUE)
  out$delta_metric <- result@delta_metric
  out$delta_lsi <- result@delta_lsi
  out$tier <- result@tier
  out$inference_valid <- isTRUE(result@inference_ok)
  out$ci <- if (length(result@delta_lsi_ci) == 2 && all(is.finite(result@delta_lsi_ci))) result@delta_lsi_ci else NULL
}
out$seconds <- as.numeric(Sys.time() - start, units = "secs")
write(toJSON(out, auto_unbox = TRUE, null = "null", na = "null", digits = 8),
      file.path(case, sprintf("bioleak_%s.json", mode)))
