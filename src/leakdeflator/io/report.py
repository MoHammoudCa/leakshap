"""The one-page reviewer report (reviewer mode): Markdown and HTML from the same content."""
from __future__ import annotations

import html
import math
import re
from datetime import datetime, timezone
from pathlib import Path

from leakdeflator.core.sensitivity import effect_sentence

LEAKY = {
    "reviewer_filter": "before any fix: the authors' predictions on the original test rows",
    "reviewer_surrogate": "before any fix: a stand-in model trained on the authors' split (not the authors' model)",
    "own_work": "before any fix: the reference model on the original split",
}
CORRECTED = {
    "reviewer_filter": "after every fix: the authors' predictions on the test rows that survive the fixes",
    "reviewer_surrogate": "after every fix: the stand-in model retrained on the corrected split (not the authors' "
                          "model)",
    "own_work": "after every fix: the reference model retrained on the corrected split",
}
LIMITS = {
    "reviewer_filter": [
        "The corrected score is the authors' own predictions on a cleaned test set; no model was retrained.",
        "Fixes that need retraining (dropping or rebuilding a feature) cannot be applied to the authors' "
        "predictions; target proxies, ID columns and columns whose empty cells tell the target are shown only in a "
        "separate stand-in check, outside the Shapley shares.",
    ],
    "reviewer_surrogate": [
        "Without the authors' predictions, every leaky and corrected score describes a stand-in model trained on "
        "their split, not the authors' model; the stand-in may react to leakage differently.",
        "The reported score is shown for context only; it cannot be checked without the authors' predictions.",
    ],
}


def number(value, digits: int = 3, signed: bool = False) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "–"
    return f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"


def interval(ci, signed: bool = False, method: str | None = None) -> str:
    if ci is None or any(v is None or (isinstance(v, float) and math.isnan(v)) for v in ci):
        return "–"
    text = f"{number(ci[0], signed=signed)} to {number(ci[1], signed=signed)}"
    if method:
        text += " (BCa)" if method == "bca" else " (percentile)"
    return text


def method_of(boot, name: str):
    """The method of one interval of a bootstrap result (BCa or percentile)."""
    return boot.methods.get(name, boot.method) if boot is not None else None


def input_rows(audit) -> list[list[str]]:
    """File, role, rows and SHA-256 of each input."""
    sources, hashes, state = audit.sources, audit.sources.get("sha256", {}), audit.state
    rows = []
    data = sources.get("data")
    rows.append([Path(data).name if data else "(in memory)", "data", f"{len(state.data):,}",
                 hashes.get("data", "–")])
    split = sources.get("split")
    split_rows = f"{len(state.train_idx):,} train, {len(state.test_idx):,} test"
    if isinstance(split, str) and Path(split).suffix:
        rows.append([Path(split).name, "split", split_rows, hashes.get("split", "–")])
    else:
        rows.append([f"column '{split}' of the data" if split else "(in memory)", "split", split_rows, "–"])
    predictions = sources.get("predictions")
    if predictions:
        rows.append([Path(predictions).name, "predictions", f"{len(audit.predictions):,}",
                     hashes.get("predictions", "–")])
    if sources.get("script"):
        rows.append([Path(sources["script"]).name, "script", "–", hashes.get("script", "–")])
    return rows


def review_content(audit, copied: bool = False) -> dict:
    """Every section of the reviewer report, in order, as plain data."""
    from leakdeflator import __version__
    from leakdeflator.core.audit import ESTIMANDS

    result = audit.result
    review, check = result.review, result.consistency
    boot = result.interval
    estimand = result.estimand
    sections = []

    verdict = [check.message, f"Estimand: {ESTIMANDS[estimand]}."]
    sections.append({"title": "Reproduction check", "alert": check.status == "not_reproduced",
                     "paragraphs": verdict})

    sections.append({"title": "Inputs", "paragraphs": ["SHA-256 fingerprints identify the exact files analysed."],
                     "table": {"header": ["File", "Role", "Rows", "SHA-256"], "rows": input_rows(audit)}})

    low, high = review.reported_range
    leaky_ci = boot.leaky_ci if boot is not None else None
    from_game = check.interval is not None and leaky_ci is not None and tuple(check.interval) == tuple(leaky_ci)
    reproduced_method = method_of(boot, "leaky score") if from_game else "percentile"
    score_rows = [
        ["Reported (paper)", review.reported_text, "–", f"as written; rounding range {low:.5g} to {high:.5g}"],
        ["Reproduced", number(result.reproduced), interval(check.interval, method=reproduced_method),
         "the authors' predictions on the original test rows" if result.reproduced is not None
         else "not available without the authors' predictions"],
        ["Leaky", number(result.leaky), interval(leaky_ci, method=method_of(boot, "leaky score")), LEAKY[estimand]],
        ["Corrected", number(result.corrected),
         interval(boot.corrected_ci if boot else None, method=method_of(boot, "corrected score")),
         CORRECTED[estimand]],
        ["Inflation", number(result.inflation, signed=True),
         interval(result.inflation_ci, signed=True, method=method_of(boot, "inflation")),
         "leaky minus corrected (a gain in the metric's direction)"],
    ]
    emptied = [w for w in result.warnings if w.startswith("The fixes remove every test row")]
    what = "test rows"
    if boot is not None and boot.unit != "rows":
        what = f"groups of '{boot.unit}'"
    if boot is not None and boot.scope == "pooled" and result.repeats is not None:
        what += f", pooled over {len(result.repeats.seeds) + 1} splits"
    sections.append({"title": "Scores", "after": emptied, "paragraphs": [
        f"Metric: {result.metric}. Intervals: 95% bootstrap of {what}; each interval names its method (BCa, or "
        f"percentile for a number based on fewer than 10 units and for intervals pooled over splits)."],
                     "table": {"header": ["Score", "Value", "95% interval", "Meaning"], "rows": score_rows}})

    finding_rows = [[f.leak_type, "yes" if f.detected else "no", str(f.n_affected) if f.detected else "",
                     f.message] for f in result.findings.values()]
    sections.append({"title": "Findings", "table": {"header": ["Check", "Found", "Rows", "What was found"],
                                                    "rows": finding_rows}})

    if result.script is not None:
        script = result.script
        rows = [[script["where"].get(str(f["line"]), f"line {f['line']}"), f["title"],
                 "yes" if f["level"] == "found" else "possible", f["evidence"], f"{f['message']} {f['fix']}"]
                for f in script["findings"]]
        paragraphs = [f"{script['file']} was read for leaks that only the code shows. It was not run."]
        if script.get("skipped_cells"):
            from leakdeflator.core.audit import skipped_sentence

            paragraphs.append(skipped_sentence(script["skipped_cells"]))
        if not rows:
            paragraphs.append("No leak was found in the code.")
        if script["only_in_the_data"]:
            paragraphs.append("Found in the data, with no line of the script that explains it: "
                              + ", ".join(script["only_in_the_data"]) + ".")
        section = {"title": "Script", "paragraphs": paragraphs}
        header = ["Where", "Leak", "Found", "Evidence", "What the code does"]
        if any("effect" in f for f in script["findings"]):
            header.append("Effect on the score")
            for row, f in zip(rows, script["findings"]):
                row.append(effect_sentence(f["effect"]) if "effect" in f else "–")
            paragraphs.append("Where a step was fitted too early, the tool ran a step of the same kind both ways "
                              "with its own model on the corrected split. The script's own model may react "
                              "differently, so the number shows the size of the leak on this data, not the exact "
                              "error of the reported score.")
        if rows:
            section["table"] = {"header": header, "rows": rows}
        sections.append(section)

    share_rows = [[name, number(value, signed=True),
                   interval(boot.shapley_ci.get(name) if boot else None, signed=True,
                            method=method_of(boot, f"Shapley value of {name}"))]
                  for name, value in sorted(result.shapley.items(), key=lambda item: -abs(item[1]))]
    if share_rows:
        paragraphs = ["Each leak's Shapley share of the inflation (the shares add up to the inflation)."]
    else:
        paragraphs = ["No leak was found that can be fixed in this mode, so there is nothing to share out."]
    after = []
    if result.baseline is not None and result.baseline.n_removed:
        b = result.baseline
        where = "beyond" if b.significant else "within"
        after.append(f"Removing the same number of test rows ({b.n_removed}) at random would show an inflation of "
                     f"{interval(b.baseline_interval, signed=True)} (95% of {b.n_draws} draws); the fixes' "
                     f"inflation of {number(b.observed, signed=True)} is {where} that range (p = {b.p_value:.3f}).")
    sections.append({"title": "Leak shares", "paragraphs": paragraphs, "after": after,
                     "table": {"header": ["Leak", "Share of inflation", "95% interval"], "rows": share_rows}
                     if share_rows else None})

    if audit.proxy_check is not None:
        p = audit.proxy_check
        sections.append({"title": f"{p.what} (stand-in model)", "paragraphs": [
            f"Confirmed columns: {', '.join(p.columns)}. A {p.label}: {p.metric} with them "
            f"{number(p.with_proxies)}, without them {number(p.without_proxies)}; difference "
            f"{number(p.delta, signed=True)} (95% interval {interval(p.delta_ci, signed=True)})."]})

    limits = list(LIMITS.get(estimand, []))
    encoding = result.findings.get("target_encoding")
    if estimand == "reviewer_filter" and encoding is not None and encoding.detected:
        limits.append("A target encoding computed with the test rows was found, but its effect cannot be measured "
                      "from the authors' predictions. Run the review without the predictions file to measure it "
                      "with a stand-in model.")
    if result.baseline is not None:
        limits.append("Removing test rows changes which cases are scored, so the corrected score also reflects the "
                      "cleaned test set; the random-removal comparison shows how much removal alone would change it.")
    if result.bootstrap is not None:
        limits += result.bootstrap.notes
    limits += [f"Warning: {w}" for w in result.warnings if w not in emptied]
    sections.append({"title": "Limitations", "bullets": limits or ["None beyond the estimand described above."]})

    sections.append({"title": "How to reproduce", "paragraphs": [
        "Run `python reproduce.py` in this folder. It re-runs the review from the input files"
        + (" copied into `inputs/`" if copied else "")
        + " and writes the new results to `reproduced/`. `report.json` holds every number of this report."]})

    return {"title": "LeakDeflator reviewer report",
            "subtitle": f"LeakDeflator {__version__}, {datetime.now(timezone.utc).date().isoformat()}",
            "sections": sections}


def md_cell(value) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def to_markdown(content: dict) -> str:
    lines = [f"# {content['title']}", "", f"_{content['subtitle']}_", ""]
    for section in content["sections"]:
        lines += [f"## {section['title']}", ""]
        for paragraph in section.get("paragraphs", []):
            lines += [f"**{paragraph}**" if section.get("alert") and paragraph is section["paragraphs"][0]
                      else paragraph, ""]
        table = section.get("table")
        if table:
            lines.append("| " + " | ".join(md_cell(h) for h in table["header"]) + " |")
            lines.append("|" + " --- |" * len(table["header"]))
            lines += ["| " + " | ".join(md_cell(c) for c in row) + " |" for row in table["rows"]]
            lines.append("")
        for paragraph in section.get("after", []):
            lines += [paragraph, ""]
        for bullet in section.get("bullets", []):
            lines.append(f"- {bullet}")
        if section.get("bullets"):
            lines.append("")
    return "\n".join(lines)


STYLE = """
body { font-family: -apple-system, "Segoe UI", Roboto, Arial, sans-serif; color: #191919; max-width: 60rem;
       margin: 1.5rem auto; padding: 0 1rem; font-size: 10.5pt; line-height: 1.4; }
h1 { font-size: 1.4rem; margin: 0; } .sub { color: #666; margin: 0.2rem 0 1rem; }
h2 { font-size: 1.05rem; margin: 1.1rem 0 0.4rem; border-bottom: 1px solid #ddd; padding-bottom: 0.15rem; }
p { margin: 0.3rem 0; } .alert { background: #fdecea; border-left: 4px solid #c62828; padding: 0.4rem 0.6rem; }
table { border-collapse: collapse; width: 100%; margin: 0.4rem 0; }
th, td { text-align: left; padding: 0.2rem 0.4rem; border-bottom: 1px solid #eee; vertical-align: top; }
th { color: #555; font-weight: 600; } code, .hash { font-family: Consolas, monospace; font-size: 0.85em; }
td.hash { word-break: break-all; } ul { margin: 0.3rem 0; padding-left: 1.2rem; }
@media print { body { margin: 0; font-size: 9.5pt; } h2 { break-after: avoid; } }
"""


def to_html(content: dict) -> str:
    e = html.escape
    parts = ["<!DOCTYPE html>", '<html lang="en"><head><meta charset="utf-8">',
             f"<title>{e(content['title'])}</title><style>{STYLE}</style></head><body>",
             f"<h1>{e(content['title'])}</h1>", f'<p class="sub">{e(content["subtitle"])}</p>']
    for section in content["sections"]:
        parts.append(f"<h2>{e(section['title'])}</h2>")
        for i, paragraph in enumerate(section.get("paragraphs", [])):
            text = re.sub(r"`([^`]+)`", r"<code>\1</code>", e(paragraph))
            alert = ' class="alert"' if section.get("alert") and i == 0 else ""
            parts.append(f"<p{alert}>{text}</p>")
        table = section.get("table")
        if table:
            parts.append("<table><thead><tr>" + "".join(f"<th>{e(h)}</th>" for h in table["header"])
                         + "</tr></thead><tbody>")
            for row in table["rows"]:
                cells = []
                for header, cell in zip(table["header"], row):
                    css = ' class="hash"' if header == "SHA-256" else ""
                    cells.append(f"<td{css}>{e(str(cell))}</td>")
                parts.append("<tr>" + "".join(cells) + "</tr>")
            parts.append("</tbody></table>")
        for paragraph in section.get("after", []):
            parts.append(f"<p>{e(paragraph)}</p>")
        if section.get("bullets"):
            parts.append("<ul>" + "".join(f"<li>{e(b)}</li>" for b in section["bullets"]) + "</ul>")
    parts.append("</body></html>")
    return "\n".join(parts)


def write_reviewer_report(audit, folder: Path, copied: bool = False) -> list[Path]:
    """Write reviewer_report.md and reviewer_report.html into `folder`."""
    content = review_content(audit, copied)
    md_path, html_path = folder / "reviewer_report.md", folder / "reviewer_report.html"
    md_path.write_text(to_markdown(content), encoding="utf-8")
    html_path.write_text(to_html(content), encoding="utf-8")
    return [md_path, html_path]
