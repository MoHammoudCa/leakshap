"""Robustness of the oversampling (SMOTE before the split) detector.

Plants synthetic rows with imbalanced-learn's oversamplers, applied before the split,
and measures how many LeakDeflator finds (recall), how many of its flags are right
(precision), and whether clean datasets stay clean. Also checks the fix against an
oracle that removes the true synthetic rows, and scores the plan's acceptance targets
(WP1, step 1.10).

    python benchmarks/oversampling_robustness.py            # full run
    python benchmarks/oversampling_robustness.py --quick    # one seed, fewer cases

Needs imbalanced-learn (benchmark only; LeakDeflator itself does not depend on it).
Writes results/paper/oversampling_robustness.csv, .md and oversampling_recall_curve.png (with --quick:
results/quick/, which is not committed).
"""
from __future__ import annotations

import argparse
import platform
import time
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from leakdeflator import OversamplingDetector
from leakdeflator.core.evaluate import fit_predict, get_metric
from leakdeflator.core.state import AuditState

warnings.filterwarnings("ignore")
RESULTS = Path(__file__).parent / "results"
TARGET_VARIANTS = ["SMOTE", "Borderline-SMOTE", "ADASYN", "SMOTE-NC", "SMOTE-ENN", "SMOTE-Tomek"]
WIDE_SEARCH = {"n_candidates": 40, "n_partners": 80}


def samplers():
    from imblearn.combine import SMOTEENN, SMOTETomek
    from imblearn.over_sampling import ADASYN, SMOTE, SMOTENC, SVMSMOTE, BorderlineSMOTE

    return {"SMOTE": SMOTE, "Borderline-SMOTE": BorderlineSMOTE, "ADASYN": ADASYN, "SMOTE-NC": SMOTENC,
            "SVM-SMOTE": SVMSMOTE, "SMOTE-ENN": SMOTEENN, "SMOTE-Tomek": SMOTETomek}


def leaky_case(seed, sampler="SMOTE", d=8, n=600, weights=(0.85, 0.15), decimals=None, transform=None,
               strategy="auto"):
    """Data oversampled before a random 75/25 split. Returns the state and the true synthetic mask."""
    from sklearn.datasets import make_classification

    X, y = make_classification(n_samples=n, n_features=d, n_informative=min(d, 5), n_redundant=0,
                               weights=list(weights), flip_y=0.01, random_state=seed)
    kwargs = {"random_state": seed}
    if strategy != "auto":
        kwargs["sampling_strategy"] = strategy
    n_cat = 0
    if sampler == "SMOTE-NC":                 # two categorical columns, stored as integer codes
        n_cat = 2
        X = np.column_stack([X, np.random.default_rng(seed).integers(0, 4, size=(n, n_cat))])
        kwargs["categorical_features"] = list(range(d, d + n_cat))
    Xr, yr = samplers()[sampler](**kwargs).fit_resample(X, y)
    real = {tuple(np.round(row, 12)) for row in X[:, :d]}
    synthetic = np.array([tuple(np.round(row, 12)) not in real for row in Xr[:, :d]])
    num = Xr[:, :d]
    if transform == "standard":
        num = (num - num.mean(0)) / num.std(0)
    elif transform == "min-max":
        num = (num - num.min(0)) / (num.max(0) - num.min(0))
    elif transform == "log":
        num = np.log1p(num - num.min(0) + 1)
    if decimals is not None:
        num = np.round(num, decimals)
    Xr = np.column_stack([num, Xr[:, d:]])
    columns = [f"f{i}" for i in range(d)] + [f"c{i}" for i in range(n_cat)]
    data = pd.DataFrame(Xr, columns=columns).assign(y=yr)
    order = np.random.default_rng(seed).permutation(len(data))
    cut = int(0.75 * len(data))
    return AuditState(data, "y", order[:cut], order[cut:], seed=seed), synthetic


def measure(group, case, state, synthetic, **options):
    t0 = time.perf_counter()
    finding = OversamplingDetector(**options).detect(state)
    seconds = time.perf_counter() - t0
    flagged = np.zeros(len(state.data), dtype=bool)
    flagged[np.asarray(finding.details.get("synthetic_rows", []), dtype=int)] = True
    true_pos = int((flagged & synthetic).sum())
    return {"group": group, "case": case, "rows": len(state.data), "synthetic": int(synthetic.sum()),
            "detected": bool(finding.detected), "status": finding.details.get("status"),
            "recall": true_pos / synthetic.sum() if synthetic.sum() else np.nan,
            "precision": true_pos / flagged.sum() if flagged.sum() else np.nan,
            "flagged": int(flagged.sum()), "seconds": seconds}


def split_state(X, y, seed):
    data = pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])]).assign(y=y)
    order = np.random.default_rng(seed).permutation(len(data))
    cut = int(0.75 * len(data))
    return AuditState(data, "y", order[:cut], order[cut:], seed=seed)


def clean_cases(seed):
    from sklearn import datasets
    from sklearn.datasets import make_classification

    rng = np.random.default_rng(seed)
    out = {}
    for name in ("iris", "wine", "breast_cancer", "digits"):
        bunch = getattr(datasets, f"load_{name}")()
        out[name] = (bunch.data, bunch.target)
    n = 3000
    age, hours, edu = rng.integers(18, 90, n), rng.integers(1, 99, n), rng.integers(1, 17, n)
    out["integer grid"] = (np.column_stack([age, hours, edu]),
                           (0.03 * age + 0.02 * hours + 0.2 * edu + rng.normal(0, 1, n) > 5.5).astype(int))
    t = np.arange(n)
    out["lag features"] = (np.column_stack([np.sin(t / 50) + t * 0.001, np.sin((t - 1) / 50) + (t - 1) * 0.001]),
                           (rng.uniform(size=n) < 0.2).astype(int))
    X, y = make_classification(n_samples=2000, n_features=6, weights=[0.9, 0.1], random_state=seed)
    out["imbalanced, no oversampling"] = (X, y)
    out["exact derived columns"] = (np.column_stack([X, X[:, 0] + X[:, 1], 2 * X[:, 2]]), y)
    return out


def leakbench_rows(seeds):
    """LeakBench's own scenarios: SMOTE planted or not, beside duplicates, groups and proxies."""
    import leakbench

    rows = []
    for dataset in ("breast_cancer", "digits", "synthetic"):
        for leaks in leakbench.scenarios("binary"):
            for seed in seeds:
                built = leakbench.build(dataset, leaks, seed)
                split = np.asarray(built.split)
                state = AuditState(built.data, "y", np.flatnonzero(split == "train"), np.flatnonzero(split == "test"),
                                   group_col=built.group_col, seed=seed)
                finding = OversamplingDetector().detect(state)
                # balancing an almost balanced sample (digits) can add few or no rows
                n_planted = leakbench_planted(dataset, leaks, seed) if "smote" in leaks else 0
                rows.append({"dataset": dataset, "leaks": "+".join(leaks) or "none", "seed": seed,
                             "planted": "smote" in leaks, "n_planted": n_planted,
                             "detected": bool(finding.detected)})
    return pd.DataFrame(rows)


def leakbench_planted(dataset, leaks, seed):
    """Number of SMOTE rows LeakBench adds: the same build without SMOTE, compared by size."""
    import leakbench

    without = {k: v for k, v in leaks.items() if k != "smote"}
    with_smote = leakbench.build(dataset, leaks, seed).data
    return len(with_smote) - len(leakbench.build(dataset, without, seed).data)


def oracle_check(seed):
    """Corrected score of the detector's fix vs. removing the true synthetic rows."""
    state, synthetic = leaky_case(seed)
    fixed = OversamplingDetector().fix(state)
    truth = np.flatnonzero(synthetic)
    oracle = replace(state.with_split(np.setdiff1d(state.train_idx, truth), np.setdiff1d(state.test_idx, truth)),
                     resample=fixed.resample)
    auc = get_metric("auto", "binary")
    return {"seed": seed, "leaky": auc(fit_predict(state, "binary")), "fixed": auc(fit_predict(fixed, "binary")),
            "oracle": auc(fit_predict(oracle, "binary"))}


def main(quick: bool = False) -> None:
    seeds = [0] if quick else [0, 1, 2]
    rows = []
    variants = ["SMOTE", "SMOTE-NC"] if quick else list(samplers())
    for seed in seeds:
        for name in variants:
            rows.append(measure("variant", name, *leaky_case(seed, name)))
        for dec in ([4, 2] if quick else [12, 10, 8, 6, 5, 4, 3, 2, 1]):
            rows.append(measure("rounding", f"{dec} decimals", *leaky_case(seed, decimals=dec)))
        for tr in ([] if quick else ["standard", "min-max", "log"]):
            rows.append(measure("transform after SMOTE", tr, *leaky_case(seed, transform=tr)))
        for d in ([3, 20] if quick else [2, 3, 5, 20, 50]):
            rows.append(measure("numeric columns", str(d), *leaky_case(seed, d=d)))
        if not quick:
            for w, lab in [((0.67, 0.33), "1:2"), ((0.85, 0.15), "1:6"), ((0.95, 0.05), "1:19"),
                           ((0.98, 0.02), "1:49")]:
                rows.append(measure("imbalance", lab, *leaky_case(seed, weights=w, n=1500)))
            for strat, lab in [(0.2, "15% -> 17%"), (0.3, "15% -> 23%"), (0.5, "15% -> 33%")]:
                rows.append(measure("partial fill", lab, *leaky_case(seed, strategy=strat)))
            svm = leaky_case(seed, "SVM-SMOTE")
            rows.append(measure("extrapolation option", "SVM-SMOTE, option on", *svm, allow_extrapolation=True))
            rows.append(measure("extrapolation option", "SVM-SMOTE, option on, wider search", *svm,
                                allow_extrapolation=True, **WIDE_SEARCH))
            rows.append(measure("extrapolation option", "SVM-SMOTE, option off, wider search", *svm,
                                **WIDE_SEARCH))
        for name, (X, y) in clean_cases(seed).items():
            state = split_state(X, y, seed)
            none = np.zeros(len(state.data), dtype=bool)
            rows.append(measure("clean data", name, state, none))
            if not quick:
                rows.append(measure("clean data, extrapolation on", name, state, none, allow_extrapolation=True))
    rows.append(measure("size", "20,000 rows", *leaky_case(0, n=20000)))

    runs = pd.DataFrame(rows)
    bench = leakbench_rows(seeds)
    oracle = pd.DataFrame([oracle_check(s) for s in (seeds if quick else range(5))])
    out = RESULTS / ("quick" if quick else "paper")
    out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out / "oversampling_robustness.csv", index=False)
    write_summary(runs, bench, oracle, out / "oversampling_robustness.md", seeds)
    if not quick:
        plot_curve(runs, out / "oversampling_recall_curve.png")
    print((out / "oversampling_robustness.md").read_text())


def acceptance(runs, bench, oracle):
    """The WP1 targets of the implementation plan (step 1.10), with pass or fail."""
    var = runs[(runs.group == "variant") & runs.case.isin(TARGET_VARIANTS)]
    worst = var.groupby("case").agg(recall=("recall", "min"), precision=("precision", "min"))
    rounding = runs[runs.group == "rounding"].copy()
    rounding["decimals"] = rounding.case.str.split().str[0].astype(int)
    rounded_ok = rounding[rounding.decimals >= 3].groupby("decimals").detected.mean()
    clean = runs[runs.group == "clean data"]
    clean_bench = bench[~bench.planted]
    size = runs[runs.group == "size"].seconds.max()
    gap = (oracle.fixed - oracle.oracle).abs().max()
    return [
        ("SMOTE, Borderline, ADASYN, SMOTE-NC, SMOTE-ENN, SMOTE-Tomek, full precision",
         "recall >= 0.95, precision >= 0.99 (worst run)",
         f"worst recall {worst.recall.min():.3f} ({worst.recall.idxmin()}), "
         f"worst precision {worst.precision.min():.3f}",
         worst.recall.min() >= 0.95 and worst.precision.min() >= 0.99),
        ("Rounded data", "detected down to at least 3 decimals",
         "detected in " + ", ".join(f"{d}: {v:.0%}" for d, v in rounded_ok.sort_index(ascending=False).items()),
         bool((rounded_ok == 1).all())),
        ("Clean datasets + LeakBench scenarios without SMOTE", "no class flagged",
         f"{int(clean.detected.sum())} of {len(clean)} clean runs and {int(clean_bench.detected.sum())} of "
         f"{len(clean_bench)} LeakBench runs flagged",
         clean.detected.sum() == 0 and clean_bench.detected.sum() == 0),
        ("20,000 rows (33,850 after SMOTE)", "under 10 s", f"{size:.1f} s", size < 10),
        ("Fix", "within 0.01 of the oracle (AUC)", f"largest gap {gap:.3f} over {len(oracle)} seeds", gap <= 0.01),
    ]


def write_summary(runs, bench, oracle, path, seeds):
    import imblearn
    import sklearn

    import leakdeflator

    lines = ["# Oversampling detector robustness", "",
             f"Seeds: {seeds}. LeakDeflator {leakdeflator.__version__}, scikit-learn {sklearn.__version__}, "
             f"imbalanced-learn {imblearn.__version__}, numpy {np.__version__}, pandas {pd.__version__}, "
             f"Python {platform.python_version()}, {platform.system()}.", "",
             "## Acceptance (implementation plan, WP1 step 1.10)", "",
             "| Check | Target | Result | Pass |", "| --- | --- | --- | --- |"]
    for check, target, result, ok in acceptance(runs, bench, oracle):
        lines.append(f"| {check} | {target} | {result} | {'yes' if ok else 'NO'} |")

    table = (runs.groupby(["group", "case"], sort=False)
             .agg(runs=("recall", "size"), detected=("detected", "mean"), recall=("recall", "mean"),
                  precision=("precision", "mean"), flagged=("flagged", "mean"), seconds=("seconds", "max"))
             .reset_index())
    lines += ["", "## All cases", "",
              "Recall: share of true synthetic rows found. Precision: share of flagged rows that are synthetic.",
              "Means over seeds. Clean data: recall is empty; 'detected' and 'flagged' must be 0.", "",
              "| Group | Case | Runs | Detected | Recall | Precision | Rows flagged | Max seconds |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in table.itertuples():
        rec = "" if np.isnan(r.recall) else f"{r.recall:.3f}"
        pre = "" if np.isnan(r.precision) else f"{r.precision:.3f}"
        lines.append(f"| {r.group} | {r.case} | {r.runs} | {r.detected:.0%} | {rec} | {pre} | "
                     f"{r.flagged:.0f} | {r.seconds:.1f} |")

    bench = bench.assign(planted_rows=np.where(~bench.planted, "none",
                                               np.where(bench.n_planted >= 10, "10 or more", "fewer than 10")))
    lb = bench.groupby(["dataset", "planted_rows"]).agg(runs=("detected", "size"), detected=("detected", "mean"),
                                                        rows=("n_planted", "mean"))
    lines += ["", "## LeakBench scenarios", "",
              "Each LeakBench scenario (duplicates, groups, proxies, SMOTE, combinations) on its datasets, with "
              "the group column declared as LeakBench's audits do. LeakBench balances the classes, so a sample "
              "that is almost balanced already (digits) gets few or no SMOTE rows.", "",
              "| Dataset | SMOTE rows planted | Runs | Mean rows planted | Detected |", "| --- | --- | --- | --- | --- |"]
    for (dataset, planted), r in lb.iterrows():
        lines.append(f"| {dataset} | {planted} | {int(r.runs)} | {r.rows:.0f} | {r.detected:.0%} |")

    lines += ["", "## Fix versus oracle (AUC)", "",
              "Oracle: the true synthetic rows removed, then the same re-oversampling of the training rows.", "",
              "| Seed | Leaky | Fixed | Oracle | Fixed - oracle |", "| --- | --- | --- | --- | --- |"]
    for r in oracle.itertuples():
        lines.append(f"| {r.seed} | {r.leaky:.3f} | {r.fixed:.3f} | {r.oracle:.3f} | {r.fixed - r.oracle:+.3f} |")
    lines += ["", "## Notes", "",
              "- Partial fills that add fewer than 10 synthetic rows are below the detector's floor "
              "(min_hits = 10) by design.",
              "- SVM-SMOTE also places rows beyond a real row. That real row then lies between its own "
              "synthetic row and its neighbour, so some real rows are flagged (lower precision). The "
              "extrapolation option with a wider search finds the extrapolated rows but flags more real "
              "parents, so it stays off by default.",
              "- A non-linear transform after SMOTE (log) bends the lines SMOTE draws, so the rows no longer "
              "lie on a segment; the detector reports no oversampling. Linear rescaling (standard, min-max) "
              "keeps lines straight and is detected.",
              "- A numeric column given new values after oversampling (such as a fresh ID for each new row) "
              "does not lie on the line, which hides the synthetic rows. Declare such columns as group or ID "
              "columns so they are not used as features (LeakBench's 'entity' column is declared this way)."]
    path.write_text("\n".join(lines) + "\n")


def plot_curve(runs, path):
    """Recall and precision against the number of decimals stored (SMOTE, means over seeds)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rounding = runs[runs.group == "rounding"].copy()
    rounding["decimals"] = rounding.case.str.split().str[0].astype(int)
    curve = rounding.groupby("decimals")[["recall", "precision"]].mean().fillna(0).sort_index()
    blue, orange, ink, muted = "#257de0", "#f47230", "#191919", "#666666"
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=150)
    for column, color, marker, dy in (("recall", blue, "o", -9), ("precision", orange, "s", 9)):
        ax.plot(curve.index, curve[column], color=color, linewidth=2, marker=marker, markersize=6,
                markeredgecolor="white", markeredgewidth=1.5, label=column.capitalize(), zorder=3)
        ax.annotate(column.capitalize(), (curve.index[-1], curve[column].iloc[-1]), xytext=(8, dy),
                    textcoords="offset points", va="center", color=ink, fontsize=9)
    ax.axhline(0.95, color=muted, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
    ax.annotate("recall target 0.95", (6, 0.95), xytext=(0, -11), textcoords="offset points",
                color=muted, fontsize=8)
    ax.set_xticks(curve.index)
    ax.set_xlabel("Decimals stored in the file", color=ink)
    ax.set_ylabel("Share of rows", color=ink)
    low = min(0.75, float(curve.min().min()) - 0.05)
    ax.set_ylim(low, 1.02)
    ax.set_xlim(curve.index.min() - 0.5, curve.index.max() + 1.8)
    ax.set_title("SMOTE before the split: synthetic rows found as the data gets coarser", loc="left",
                 color=ink, fontsize=11)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=muted, labelsize=9)
    ax.legend(frameon=False, loc="lower right", ncols=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="one seed, fewer cases")
    main(parser.parse_args().quick)
