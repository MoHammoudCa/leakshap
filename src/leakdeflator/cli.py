from __future__ import annotations

import argparse
import sys

from leakdeflator.core.audit import Audit
from leakdeflator.core.errors import LeakDeflatorError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="leakdeflator",
        description="Measure how much data leakage inflates a score and which leak caused it.",
    )
    parser.add_argument("data", help="data file (CSV, TSV, Excel or Parquet)")
    parser.add_argument("--split", required=True,
                        help="split file with row_id and split columns, or the name of a split column in the data")
    parser.add_argument("--target", required=True, help="name of the target column")
    parser.add_argument("--predictions", help="predictions file (row_id, prediction, optional score): the "
                                               "authors' predictions are scored, no model is retrained")
    parser.add_argument("--script", help="the .py file or notebook that produced the result: it is read (never run) "
                                         "for leaks that only the code shows")
    parser.add_argument("--reported", help="review someone else's result: the score as written in the paper "
                                           "(0.97, 97%%); needs --reported-metric")
    parser.add_argument("--reported-metric", help="the metric of --reported: auc, accuracy, f1, balanced_accuracy, "
                                                  "r2, mae or rmse; needs --reported")
    parser.add_argument("--group", help="column that identifies entities (patient, customer, ...)")
    parser.add_argument("--time", help="column with timestamps")
    parser.add_argument("--id", help="row identifier column that row_id refers to")
    parser.add_argument("--batch", help="site, plate or study column to check for confounding")
    parser.add_argument("--date-format",
                        help="how the time column's dates are written, such as %%d/%%m/%%Y (default: ISO first, "
                             "then day/month or month/day decided from the data)")
    parser.add_argument("--metric", default="auto", help="auto, roc_auc, accuracy, f1, balanced_accuracy, r2, mae or rmse")
    parser.add_argument("--drop-proxies", default="none",
                        help="flagged features to drop (target proxies, ID columns, columns whose empty cells "
                             "tell the target): none, all, or a comma-separated list of columns; in a review with "
                             "--predictions they get a separate stand-in model check")
    parser.add_argument("--n-boot", type=int, default=2000, help="bootstrap resamples (default 2000)")
    parser.add_argument("--repeats", type=int, default=5, help="seed repeats in retrain mode (default 5)")
    parser.add_argument("--ci-unit", choices=["auto", "rows", "groups"], default="auto",
                        help="what the bootstrap resamples: groups when there are any (auto), rows, or groups")
    parser.add_argument("--ci-method", choices=["bca", "percentile"], default="bca",
                        help="single-split interval: bias-corrected and accelerated (bca, default) or percentile; "
                             "the interval pooled over seed repeats is always percentile")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", help="folder for report.html and the other exports, or a path ending in .zip "
                        "to get everything as one zip file")
    parser.add_argument("--copy-inputs", action=argparse.BooleanOptionalAction, default=None,
                        help="copy the input files into the --out folder so it reproduces on its own "
                             "(default: yes for a review, no for your own work)")
    parser.add_argument("--fail-above", type=float,
                        help="exit with code 1 when the inflation is above this value (for CI pipelines)")
    return parser


def run(args: argparse.Namespace) -> int:
    common = dict(split=args.split, target=args.target, predictions=args.predictions, group_col=args.group,
                  time_col=args.time, id_col=args.id, seed=args.seed, script=args.script)
    if args.reported is not None:
        audit = Audit.review(args.data, reported=args.reported, reported_metric=args.reported_metric, **common)
    else:
        audit = Audit.from_files(args.data, **common)
    print(f"Mode: {audit.mode} | task: {audit.task} | "
          f"{len(audit.state.train_idx)} train rows, {len(audit.state.test_idx)} test rows\n")

    for finding in audit.detect(batch_col=args.batch, date_format=args.date_format):
        mark = "!" if finding.detected else "-"
        print(f" {mark} {finding.message}")

    side_check = audit.estimand == "reviewer_filter"
    reasons = {"target_proxy": "target proxy", "id_leakage": "ID column", "missingness_proxy": "empty cells"}
    flagged = audit.flagged_columns()
    if args.drop_proxies == "all":
        to_drop = list(flagged)
    elif args.drop_proxies == "none":
        to_drop = []
        if flagged:
            action = "check them with a stand-in model" if side_check else "drop them"
            listed = ", ".join(f"{column} ({reasons[leak]})" for column, leak in flagged.items())
            print(f"\n Flagged features were kept: {listed}. Use --drop-proxies all or "
                  f"--drop-proxies {','.join(flagged)} to {action}.")
    else:
        to_drop = [c.strip() for c in args.drop_proxies.split(",") if c.strip()]
    audit.confirm_proxies(to_drop)

    result = audit.quantify(metric=args.metric, n_boot=args.n_boot, n_repeats=args.repeats, ci_unit=args.ci_unit,
                            ci_method=args.ci_method)
    print("\n" + result.summary())
    if side_check and to_drop:
        check = audit.proxy_side_check(n_boot=args.n_boot)
        low, high = check.delta_ci
        print(f"\n{check.what} ({', '.join(check.columns)}), {check.label}: {check.metric} "
              f"{check.with_proxies:.3f} with them, {check.without_proxies:.3f} without; "
              f"difference {check.delta:+.3f} (95% interval {low:+.3f} to {high:+.3f}).")

    if args.out:
        paths = audit.export(args.out, copy_inputs=args.copy_inputs)
        print(f"\nSaved {len(paths)} files to {args.out}")

    if args.fail_above is not None and result.inflation > args.fail_above:
        print(f"\nInflation {result.inflation:+.3f} is above the limit {args.fail_above}.")
        return 1
    return 0


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if (args.reported is None) != (args.reported_metric is None):
        parser.error("--reported and --reported-metric go together: give both to review a reported score")
    try:
        return run(args)
    except LeakDeflatorError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
