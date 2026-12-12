"""Build every table and figure of the paper from the committed results.

    python benchmarks/paper_assets.py                 # reads results/paper/, writes results/paper/paper_assets/
    python benchmarks/paper_assets.py --results DIR --out DIR

Nothing here is edited by hand: when the final paper run replaces the results, this command rebuilds the tables
(Markdown for reading, LaTeX for the manuscript) and the figures (PDF for the manuscript, PNG for viewing).

| Asset | Content | Source |
| --- | --- | --- |
| F1 | architecture (from docs/images/architecture.svg) | drawn by hand |
| T1 | leakage taxonomy x tools | comparison/comparison_runs.csv + documented capabilities |
| T2 | detection by each tool on planted data and generated scripts | comparison/comparison_runs.csv |
| T3 | LeakBench detection and recovery of the true inflation | detection/leakbench_runs.csv (judged seeds) |
| T4 | the three newest checks on their judged seeds | new_leaks/leakbench_runs.csv |
| T5 | the script check next to the other script tools | script_checks/final_run/script_compare_summary.md |
| F3 | LeakBench detection rate per leak type | detection/leakbench_runs.csv |
| F4 | oversampling detection as the data gets coarser | oversampling_robustness.csv |
| F5 | estimated vs. true inflation, classification and regression panels | detection/leakbench_runs.csv |
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from compare import taxonomy  # noqa: E402
from compare.matrix import NAMES, TOOLS  # noqa: E402
from leakbench.report import CONTROLS, every_leak_found  # noqa: E402
from leakbench.run import LEAK_NAMES, NEW_LEAK_NAMES  # noqa: E402

# One style for every figure: the validated categorical pair (blue, orange), text inks and a recessive grid.
BLUE, ORANGE, INK, MUTED, GRID, AXIS = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6", "#bdbdbd"
DASH = "–"

LEAK_LABELS = {"dup": "Exact duplicates", "near": "Near duplicates", "group": "Group leakage",
               "hidden": "Hidden groups", "temporal": "Temporal leakage", "proxy": "Target proxy",
               "smote": "Oversampling before the split"}
COMPARISON_DATA_ROWS = [("dup", "Exact copies"), ("near", "Near copies"), ("group", "Group leakage (column known)"),
                        ("hidden", "Hidden groups (no column)"), ("temporal", "Temporal leakage"),
                        ("proxy", "Target proxy (lenient rule)"), ("proxy_strict", "Target proxy (strict rule)"),
                        ("smote", "SMOTE before the split")]
COMPARISON_CODE_ROWS = [(("preprocessing_code", "selection_code"), "Script: preprocessing or selection on all data"),
                        (("multi_test_code",), "Script: test set reused"),
                        (("oversampling_code",), "Script: oversampling before the split"),
                        (("split_groups_code", "split_time_code", "duplicates_code"),
                         "Script: split ignoring groups or time, copied rows")]


# --------------------------------------------------------------------------------------------- small helpers
def _rate(values: pd.Series, digits: int = 0) -> str:
    values = pd.Series(values).dropna()
    return f"{values.astype(float).mean():.{digits}%} ({len(values)})" if len(values) else DASH


def _markdown(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in rows]) + "\n"


def _tex(text: str) -> str:
    for char, escaped in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#")):
        text = text.replace(char, escaped)
    return text


def _latex(header: list[str], rows: list[list[str]], first: str = "p{4.2cm}", other: str = "l") -> str:
    lines = [rf"\begin{{tabular}}{{{first}{other * (len(header) - 1)}}}", r"\hline",
             " & ".join(_tex(h) for h in header) + r" \\", r"\hline"]
    lines += [" & ".join(_tex(c) for c in row) + r" \\" for row in rows]
    return "\n".join(lines + [r"\hline", r"\end{tabular}"]) + "\n"


def _leakbench(results: Path) -> pd.DataFrame:
    runs = pd.read_csv(results / "leakbench_runs.csv")
    for column in runs.columns:
        if column.startswith("planted_"):
            runs[column] = runs[column].fillna("")
    return runs[runs["variant"] == "clean"]           # the natural-leak experiment is reported separately


def _all_detected(runs: pd.DataFrame) -> pd.Series:
    return every_leak_found(runs)           # one definition, shared with leakbench_summary.md


# --------------------------------------------------------------------------------------------- tables
def table_taxonomy(results: Path) -> tuple[str, str]:
    rows = taxonomy.build(pd.read_csv(results / "comparison" / "comparison_runs.csv"))
    return taxonomy.to_markdown(rows), taxonomy.to_latex(rows) + "% " + taxonomy.notes() + "\n"


def table_comparison(results: Path) -> tuple[str, str]:
    table = pd.read_csv(results / "comparison" / "comparison_runs.csv")
    table = table[(table["status"] == "ok") & table["tool"].isin(TOOLS)]
    data, code = table[table["kind"] == "data"], table[table["kind"] == "code"]
    header = ["Planted leak"] + [NAMES[t] for t in TOOLS]
    rows = []
    for leak, label in COMPARISON_DATA_ROWS:
        column = f"found_{leak}"
        if column not in data.columns:            # the strict rule is recorded from the final run on
            continue
        rows.append([label] + [_rate(data.loc[data["tool"] == t, column]) for t in TOOLS])
    clean = data[data["scenario"] == "clean"]
    rows.append(["Nothing planted: false alarm"] + [_rate(clean.loc[clean["tool"] == t, "any_alarm"]) for t in TOOLS])
    leaky = code[code["variant"] == "leaky"]
    for scenarios, label in COMPARISON_CODE_ROWS:
        cells = []
        for tool in TOOLS:
            rows_of = leaky[(leaky["tool"] == tool) & leaky["scenario"].isin(scenarios)]
            values = pd.concat([rows_of.loc[rows_of["scenario"] == s, f"found_{s}"] for s in scenarios])
            cells.append(_rate(values))
        rows.append([label] + cells)
    twins = code[code["variant"] == "clean"]
    rows.append(["Script, clean twin: any alarm"] + [_rate(twins.loc[twins["tool"] == t, "any_alarm"]) for t in TOOLS])
    note = ("Share of cases where the tool reported the planted leak's kind (number of cases). A dash: the tool "
            "does not take that input. Target proxy, lenient rule: any flagged feature counts in a case with a "
            "planted proxy; strict rule: only the planted column itself counts (a dash where the tool's records do "
            "not name the flagged columns).")
    return _markdown(header, rows) + "\n" + note + "\n", _latex(header, rows) + "% " + note + "\n"


def table_leakbench(results: Path) -> tuple[str, str]:
    runs = _leakbench(results)
    detection = []
    for short in LEAK_NAMES:
        planted = runs[f"planted_{short}"] != ""
        if planted.any():
            detection.append([LEAK_LABELS.get(short, short),
                              _rate(runs.loc[planted, f"detected_{short}"]),
                              _rate(runs.loc[~planted, f"detected_{short}"])])
    leaky = runs[runs["scenario"] != "clean"]
    found = _all_detected(leaky)
    recovery = []
    for label, part in (("Every planted leak detected", leaky[found]), ("A planted leak missed", leaky[~found]),
                        ("All runs with a planted leak", leaky)):
        recovery.append([label, str(len(part)), f"{part['recovery_error'].abs().median():.3f}",
                         f"{part['covered'].mean():.1%}", f"{part['covered_single_split'].mean():.1%}"])
    header_d = ["Leak", "Detected when planted", "Flagged when not planted"]
    header_r = ["Runs", "Number", "Median absolute error", "Coverage (pooled interval)", "Coverage (one split)"]
    note = (f"{len(runs)} audits on {runs['dataset'].nunique()} datasets (the 60 audits of the natural-leak "
            "experiment are reported separately in leakbench_summary.md). True inflation = leaky score minus the "
            "clean twin's score. Coverage: share of runs whose 95% interval contains the true inflation. A missed "
            "leak cannot be measured, so the runs with a missed leak lower the overall coverage.")
    markdown = ("Detection\n\n" + _markdown(header_d, detection) + "\nRecovery of the true inflation\n\n"
                + _markdown(header_r, recovery) + "\n" + note + "\n")
    latex = (_latex(header_d, detection) + "\n" + _latex(header_r, recovery, first="p{4.2cm}", other="r")
             + "% " + note + "\n")
    return markdown, latex


# --------------------------------------------------------------------------------------------- figures
def _style(ax):
    ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=9)


def _save(fig, out: Path, stem: str) -> list[Path]:
    paths = [out / f"{stem}.pdf", out / f"{stem}.png"]
    fig.savefig(paths[0])
    fig.savefig(paths[1], dpi=200)
    return paths


def figure_detection(results: Path, out: Path) -> list[Path]:
    import matplotlib.pyplot as plt

    runs = _leakbench(results)
    bars = []
    for short in LEAK_NAMES:
        planted = runs[f"planted_{short}"] != ""
        if planted.any():
            bars.append((LEAK_LABELS.get(short, short), runs.loc[planted, f"detected_{short}"].mean(), planted.sum()))
    bars.sort(key=lambda b: b[1])
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    y = range(len(bars))
    ax.barh(list(y), [b[1] for b in bars], height=0.55, color=BLUE, zorder=3)
    for i, (label, rate, n) in enumerate(bars):
        ax.annotate(f"{rate:.0%}  (n = {n})", (rate, i), xytext=(5, 0), textcoords="offset points",
                    va="center", color=INK, fontsize=8.5)
    ax.set_yticks(list(y), [b[0] for b in bars], color=INK)
    ax.set_xlim(0, 1.22)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Runs where the planted leak was detected", color=INK, fontsize=9)
    _style(ax)
    fig.tight_layout()
    paths = _save(fig, out, "F3_detection")
    plt.close(fig)
    return paths


def figure_oversampling(results: Path, out: Path) -> list[Path]:
    import matplotlib.pyplot as plt

    import oversampling_robustness

    runs = pd.read_csv(results / "oversampling_robustness.csv")
    paths = []
    for path in (out / "F4_oversampling_robustness.pdf", out / "F4_oversampling_robustness.png"):
        oversampling_robustness.plot_curve(runs, path)      # the same drawing as the committed curve
        paths.append(path)
    plt.close("all")
    return paths


def figure_recovery(results: Path, out: Path) -> list[Path]:
    """Estimated against true inflation, one panel per kind of score: classification scores are bounded, while
    R² gaps can be large when a clean model is worse than predicting the mean, so one shared scale would hide
    the classification runs in a corner."""
    import matplotlib.pyplot as plt

    runs = _leakbench(results)
    leaky = runs[runs["scenario"] != "clean"].assign(found=lambda d: _all_detected(d))
    panels = [("Classification (AUC)", leaky[leaky["task"] != "regression"]),
              ("Regression (R²)", leaky[leaky["task"] == "regression"])]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.8))
    counts: dict[str, int] = {}
    for ax, (title, part) in zip(axes, panels):
        low = min(part["true_inflation"].min(), part["inflation"].min(), 0)
        high = max(part["true_inflation"].max(), part["inflation"].max())
        pad = 0.04 * (high - low)
        low, high = low - pad, high + pad
        ax.plot([low, high], [low, high], color=MUTED, linewidth=1, linestyle=(0, (4, 3)), zorder=1,
                label="estimate = truth")
        for found, color, marker, label in ((True, BLUE, "o", "every planted leak detected"),
                                            (False, ORANGE, "^", "a planted leak missed")):
            sub = part[part["found"] == found]
            ax.scatter(sub["true_inflation"], sub["inflation"], s=16, marker=marker, color=color,
                       edgecolor="white", linewidth=0.5, label=label, zorder=3)
            counts.setdefault(label, 0)
            counts[label] += len(sub)
        ax.set_xlim(low, high)
        ax.set_ylim(low, high)
        ax.set_aspect("equal")
        ax.set_title(title, loc="left", color=INK, fontsize=10)
        ax.set_xlabel("True inflation (leaky score minus clean twin)", color=INK, fontsize=9)
        ax.grid(color=GRID, linewidth=0.8, zorder=0)
        _style(ax)
    axes[0].set_ylabel("Inflation estimated by LeakDeflator", color=INK, fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    labels = [f"{label} ({counts[label]} runs)" if label in counts else label for label in labels]
    fig.legend(handles, labels, loc="lower center", ncols=3, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    paths = _save(fig, out, "F5_recovery")
    plt.close(fig)
    return paths


def figure_architecture(out: Path) -> list[Path]:
    """The architecture diagram is drawn by hand as SVG (docs/images/architecture.svg); here it is converted for
    the manuscript when rsvg-convert is installed."""
    svg = HERE.parent / "docs" / "images" / "architecture.svg"
    tool = shutil.which("rsvg-convert")
    if tool is None or not svg.exists():
        return []
    paths = [out / "F1_architecture.pdf", out / "F1_architecture.png"]
    subprocess.run([tool, "-f", "pdf", "-o", str(paths[0]), str(svg)], check=True)
    subprocess.run([tool, "-w", "2020", "-o", str(paths[1]), str(svg)], check=True)
    return paths


# --------------------------------------------------------------------------------------------- build
INDEX = """# Paper assets

Built by `python benchmarks/paper_assets.py` from `benchmarks/results/paper/`. Do not edit these files by hand:
rebuild them after a new paper run.

| File | Content | Source |
| --- | --- | --- |
| F1_architecture (.pdf, .png) | How LeakDeflator works, from inputs to the report (built only where rsvg-convert is installed) | docs/images/architecture.svg |
| F2 (in docs/images/) | Screenshots of the desktop window on the Parkinson's example | docs/make_screenshots.py |
| T1_taxonomy (.md, .tex) | Kapoor & Narayanan's leakage types, plus test-set reuse, against each tool | comparison/comparison_runs.csv and the tools' documentation |
| T2_comparison (.md, .tex) | Detection by each tool on planted data and generated scripts; false alarms | comparison/comparison_runs.csv |
| T3_leakbench (.md, .tex) | LeakBench detection, and recovery of the true inflation with interval coverage | detection/leakbench_runs.csv (the judged seeds 200 to 209) |
| T4_new_leaks (.md, .tex) | The three newest checks on their judged seeds, with their controls | new_leaks/leakbench_runs.csv |
| T5_script_checks (.md, .tex) | The script check, the other script tools and Yang et al.'s analysis on the notebooks Yang et al. labelled by hand | script_checks/final_run/script_compare_summary.md |
| F3_detection (.pdf, .png) | LeakBench detection rate per leak type | detection/leakbench_runs.csv |
| F4_oversampling_robustness (.pdf, .png) | Oversampling detection as the stored data gets coarser | oversampling_robustness.csv |
| F5_recovery (.pdf, .png) | Inflation estimated by LeakDeflator against the true inflation, one panel per kind of score | detection/leakbench_runs.csv |

PDF files are for the manuscript, PNG files for viewing. LaTeX tables carry their note as a comment.
"""


NEW_LEAK_LABELS = {"id": "ID leakage", "missing": "Missingness proxy", "tenc": "Target encoding"}


def table_new_leaks(results: Path) -> tuple[str, str]:
    """The three newest checks on their judged seeds (results/new_leaks): planted leaks found by their own check,
    by strength; caught by another check; and harmless look-alikes (controls) flagged."""
    runs = pd.read_csv(results / "leakbench_runs.csv")
    header = ["Leak", "Strong: found", "Weak: found", "Missed but caught by another check", "Control flagged",
              "Control (harmless look-alike)"]
    rows = []
    for short, label in NEW_LEAK_LABELS.items():
        if f"planted_{short}" not in runs.columns:
            continue
        level = runs[f"planted_{short}"].fillna("")
        found = runs[f"detected_{short}"].fillna(False).astype(bool)
        caught = runs[f"caught_by_{short}"].fillna("") != ""
        planted = level.isin(["low", "high"])

        def share(mask, values):
            return f"{values[mask].mean():.0%} ({int(mask.sum())})" if mask.any() else DASH
        rows.append([label, share(level == "high", found), share(level == "low", found),
                     share(planted & ~found, caught), share(level == "control", caught), CONTROLS[short]])
    note = ("Judged on seeds 100 to 109, which none of the three checks' rules were set on (number of runs in "
            "brackets). Found: the planted column is flagged by its own check; caught by another check: a missed "
            "column is still flagged by a different column check, so it can still be dropped.")
    return _markdown(header, rows) + "\n" + note + "\n", _latex(header, rows) + "% " + note + "\n"


SCRIPT_SECTION = "## The notebooks Yang et al. labelled by hand"


def table_script_checks(results: Path) -> tuple[str, str]:
    """The script check next to the other script tools and Yang et al.'s analysis on the notebooks Yang et al.
    labelled by hand: the tables of run_script_compare.py's summary (one per level, "Found level" and "Found or
    possible"), joined into one table with the level as its first column; the cells are unchanged."""
    text = (results / "script_compare_summary.md").read_text(encoding="utf-8")
    section = text[text.index(SCRIPT_SECTION) + len(SCRIPT_SECTION):]
    section = section.split("\n## ", 1)[0]
    header, rows, notes, level = None, [], [], ""
    for line in (line.strip() for line in section.splitlines()):
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if set("".join(cells)) <= set("-: "):
                continue                                   # the separator line
            if cells[0] == "Tool":
                header = ["Level"] + cells
            else:
                rows.append([level] + cells)
        elif line.endswith(":") and len(line) < 40:
            level = line.rstrip(":")                       # "Found level", "Found or possible"
        elif line:
            notes.append(line)
    note = " ".join(notes)
    return _markdown(header, rows) + "\n" + note + "\n", _latex(header, rows) + "% " + note + "\n"


def _sibling(results: Path, name: str) -> Path | None:
    path = results.parent / name
    return path if path.exists() else None


def build(results: Path, out: Path, judged: Path | None = None, new_leaks: Path | None = None,
          script_checks: Path | None = None) -> list[Path]:
    """`results` holds the comparison and the oversampling run (results/paper). LeakBench's table and figures come
    from the judged run (`judged`, default results/detection: the seeds no rule was set on), the new leaks' table
    from results/new_leaks and the script table from the final script comparison (results/script_checks/final_run,
    else results/script_checks), each when it exists."""
    import matplotlib

    matplotlib.use("Agg")
    results, out = Path(results), Path(out)
    judged = Path(judged) if judged else (_sibling(results, "detection") or results)
    new_leaks = Path(new_leaks) if new_leaks else _sibling(results, "new_leaks")
    script_checks = Path(script_checks) if script_checks else (_sibling(results, "script_checks/final_run")
                                                               or _sibling(results, "script_checks"))
    out.mkdir(parents=True, exist_ok=True)
    written = []
    makers = [("T1_taxonomy", table_taxonomy, results), ("T2_comparison", table_comparison, results),
              ("T3_leakbench", table_leakbench, judged)]
    if new_leaks is not None and (new_leaks / "leakbench_runs.csv").exists():
        makers.append(("T4_new_leaks", table_new_leaks, new_leaks))
    if script_checks is not None and (script_checks / "script_compare_summary.md").exists() and \
            SCRIPT_SECTION in (script_checks / "script_compare_summary.md").read_text(encoding="utf-8"):
        makers.append(("T5_script_checks", table_script_checks, script_checks))
    for stem, maker, source in makers:
        markdown, latex = maker(source)
        for suffix, text in ((".md", markdown), (".tex", latex)):
            path = out / f"{stem}{suffix}"
            path.write_text(text, encoding="utf-8")
            written.append(path)
    written += figure_architecture(out)
    written += figure_detection(judged, out)
    written += figure_oversampling(results, out)
    written += figure_recovery(judged, out)
    index = out / "README.md"
    index.write_text(INDEX, encoding="utf-8")
    return written + [index]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=HERE / "results" / "paper")
    parser.add_argument("--out", type=Path, default=None, help="default: <results>/paper_assets")
    args = parser.parse_args(argv)
    out = args.out or args.results / "paper_assets"
    for path in build(args.results, out):
        print(path)


if __name__ == "__main__":
    main()
