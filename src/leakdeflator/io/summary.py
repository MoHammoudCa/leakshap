"""report.html: the audit explained in plain words, for someone who has never seen LeakDeflator.

It opens with the answer, then each leak that was found and what it cost, then a guide to
the other files of the export. The numbers and wording come from the same helpers as the
window (gui/controller.py has no Tkinter in it), so the report and the window agree.
"""
from __future__ import annotations

import html
import math
from datetime import datetime
from pathlib import Path

from leakdeflator.gui import controller as ctl

# What each leak is, for a reader who has not met the word before.
EXPLAIN = {
    "exact_duplicates": "Some test rows are exact copies of training rows. The model has already seen the answer "
                        "for those rows, so it gets them right without having learned anything.",
    "near_duplicates": "Some test rows are almost identical to a training row, with only tiny differences. The "
                       "model is being tested on rows it has in effect already seen.",
    "group_leakage": "Rows that belong to the same person or object (the same value in the group column) sit on "
                     "both sides of the split. The model can recognise the person instead of learning the pattern.",
    "hidden_groups": "There is no group column, but a few columns together work like an ID (age and sex, for "
                     "example), and the same entity shows up in both training and test.",
    "temporal_leakage": "The split ignores time. The model was trained on rows that come after some of the test "
                        "rows, so it learned from the future.",
    "target_proxy": "A column predicts the target almost on its own, like a disguised copy of the answer. In real "
                    "use that information would not be there yet.",
    "id_leakage": "An ID-like column (a record number, for example) tells the model something about the target, "
                  "usually because of how the rows were sorted or collected.",
    "missingness_proxy": "Whether a cell is empty gives the target away. That usually means the column was filled "
                         "in after the outcome was already known.",
    "target_encoding": "A column was encoded from the target with the test rows included, so the test answers "
                       "leaked into a feature.",
    "oversampling": "Rows were oversampled (with SMOTE or by copying) before the split, so copies of test rows, or "
                    "rows made from them, are in the training set.",
    "batch_confounding": "Some batches or sites appear only in the test set. This does not inflate the score by "
                         "itself, but the test set is not like the training data. It is reported, not fixed.",
}

# The other files of the export, in the order a reader is likely to need them.
FILES = [
    ("cleaned_data.csv", "Your data with the leaky rows taken out.", "Retrain your model on this."),
    ("fixed_split.csv", "Which rows are train and which are test after the fixes. Rows marked removed were taken "
                        "out.", "Use it with the cleaned data, or with your own code."),
    ("removed_rows.csv", "Every row that was removed, with the reason.", "Check that the removals make sense."),
    ("safe_pipeline.py", "A scikit-learn script that trains on the corrected split, with preprocessing inside the "
                         "pipeline so nothing leaks.", "A starting point for the corrected model."),
    ("reproduce.py", "Runs this exact audit again and should give the same numbers.", "For a supervisor, a "
                     "reviewer or an appendix."),
    ("report.json", "Every number in this report, plus every setting.", "If you need the numbers in code."),
    ("model_info_sheet.md", "The leakage checklist of Kapoor and Narayanan (2023), filled in from this audit.",
     "Paste it into a paper or a thesis."),
    ("environment.txt", "The Python and package versions that were used.", "Only if the numbers will not "
                        "reproduce."),
    ("reviewer_report.html", "The formal one-page reviewer report.", "To send with a review."),
    ("reviewer_report.md", "The same reviewer report as Markdown.", "To paste into a review form."),
    ("inputs", "Copies of the files you gave LeakDeflator.", "So the folder alone reproduces the audit."),
]

STYLE = """
* { box-sizing: border-box; }
body { font-family: -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; color: #1d2327;
       background: #f4f6f7; margin: 0; line-height: 1.5; font-size: 15px; }
main { max-width: 52rem; margin: 0 auto; padding: 2rem 1.25rem 3rem; }
h1 { font-size: 1rem; font-weight: 600; color: #55626a; margin: 0 0 0.2rem; letter-spacing: 0.02em; }
.meta { color: #6b777e; font-size: 0.85rem; margin: 0 0 1.5rem; }
h2 { font-size: 1.15rem; margin: 2.2rem 0 0.7rem; }
p { margin: 0.4rem 0; }
.card { background: #fff; border: 1px solid #e1e6e8; border-radius: 10px; padding: 1.2rem 1.4rem; margin: 0.8rem 0; }
.answer h2 { font-size: 1.6rem; margin: 0 0 0.4rem; line-height: 1.25; }
.answer .num { color: #b3261e; } .answer .ok { color: #1e7a46; }
.lead { font-size: 1.05rem; color: #33404a; }
.tiles { display: flex; gap: 0.8rem; margin-top: 1.1rem; flex-wrap: wrap; }
.tile { flex: 1 1 10rem; background: #f4f6f7; border-radius: 8px; padding: 0.7rem 0.9rem; }
.tile .k { font-size: 0.8rem; color: #6b777e; text-transform: uppercase; letter-spacing: 0.04em; }
.tile .v { font-size: 1.7rem; font-weight: 650; }
.tile .r { font-size: 0.8rem; color: #6b777e; }
.tile.inflation .v { color: #b3261e; }
.todo { background: #eaf5ef; border-color: #bfe0cc; }
.todo.warn { background: #fdf3e7; border-color: #f0d3ab; }
.todo strong { display: block; margin-bottom: 0.25rem; }
.verdict { background: #fdecea; border-color: #f2c1bd; font-weight: 600; }
.verdict.reproduced { background: #eaf5ef; border-color: #bfe0cc; }
.leak h3 { font-size: 1.02rem; margin: 0 0 0.3rem; display: flex; justify-content: space-between; gap: 1rem; }
.leak h3 .count { font-weight: 500; color: #6b777e; font-size: 0.9rem; white-space: nowrap; }
.leak .found { color: #55626a; font-size: 0.9rem; margin-top: 0.5rem; }
.bar-row { margin: 0.9rem 0; }
.bar-label { display: flex; justify-content: space-between; gap: 1rem; font-weight: 600; }
.bar-label span:last-child { font-variant-numeric: tabular-nums; }
.bar { background: #edf0f1; border-radius: 4px; height: 12px; margin: 0.3rem 0; overflow: hidden; }
.bar div { height: 100%; background: #c0574f; border-radius: 4px; }
.bar.lowers div { background: #4f8fc0; }
.small { font-size: 0.85rem; color: #6b777e; }
ul.clean { padding-left: 1.1rem; margin: 0.3rem 0; } ul.clean li { margin: 0.15rem 0; }
table { border-collapse: collapse; width: 100%; font-size: 0.9rem; }
th, td { text-align: left; padding: 0.45rem 0.5rem; border-bottom: 1px solid #e8ecee; vertical-align: top; }
th { color: #55626a; font-weight: 600; }
td code, p code { font-family: Menlo, Consolas, monospace; font-size: 0.85em; background: #f0f2f3;
                  padding: 0.05rem 0.3rem; border-radius: 4px; white-space: nowrap; }
details { margin-top: 2rem; } summary { cursor: pointer; font-weight: 600; font-size: 1.05rem; }
details h3 { font-size: 0.95rem; margin: 1.2rem 0 0.4rem; }
@media print { body { background: #fff; } .card { break-inside: avoid; } details { display: block; } }
"""


def _e(value) -> str:
    return html.escape(str(value))


def _missing(value) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def _could_be_chance(result) -> bool:
    """True when the inflation's interval reaches zero, so the difference may be noise."""
    ci = result.inflation_ci
    if ci is None or any(_missing(v) for v in ci):
        return False
    return ci[0] <= 0 <= ci[1]


def _what_to_do(result) -> tuple[str, str, str]:
    """A heading, a paragraph and a style for the 'what this means for you' box."""
    metric = ctl.metric_name(result.metric)
    leaky, corrected = ctl.fmt(result.leaky), ctl.fmt(result.corrected)
    review = result.review is not None
    if not result.shapley:
        return ("Nothing to change", "No leak that changes the score was found in the data, so the score stands. "
                "Keep this report as evidence that the split was checked.", "")
    if _missing(result.inflation):
        return ("The difference could not be measured", "Look at the warnings under Technical details at the end "
                "of this report.", "warn")
    if _could_be_chance(result):
        return ("The difference is small enough to be chance", f"The leaks moved {metric} from {leaky} to "
                f"{corrected}, but the 95% range of that difference includes zero. Fix the leaks anyway, since "
                "they are real, and report the corrected score with its range.", "warn")
    if review and result.inflation > 0:
        return ("The published score is likely too high", f"With the leaks fixed, {metric} drops from {leaky} to "
                f"{corrected}. The reviewer report in the files explains this in the form a review needs.", "warn")
    if result.inflation > 0:
        return ("Report the corrected score", f"The honest {metric} is {corrected}, not {leaky}. Retrain on "
                "cleaned_data.csv with fixed_split.csv (safe_pipeline.py does this for you) and report that "
                "number.", "warn")
    return ("The leaks did not help the model", f"Fixing them changed {metric} from {leaky} to {corrected}. They "
            "are still worth fixing, but the score was not inflated.", "")


def _tiles(result) -> str:
    parts = ['<div class="tiles">']
    for tile in ctl.score_tiles(result):
        span = f'<div class="r">95% range {_e(tile.interval)}</div>' if tile.interval else ""
        parts.append(f'<div class="tile {tile.kind}"><div class="k">{_e(tile.label)}</div>'
                     f'<div class="v">{_e(tile.value)}</div>{span}</div>')
    parts.append("</div>")
    return "".join(parts)


def _leak_cards(audit) -> str:
    cards = ctl.finding_cards(list(audit.findings.values()))
    if not cards:
        return '<div class="card"><p>No leak was found.</p></div>'
    parts = []
    for card in cards:
        count = f'<span class="count">{_e(card.count)} {_e(card.unit)}</span>' if card.count else ""
        parts.append(f'<div class="card leak"><h3><span>{_e(card.name)}</span>{count}</h3>'
                     f'<p>{_e(EXPLAIN.get(card.leak, ""))}</p>'
                     f'<p class="found">What the check saw: {_e(card.sentence)}</p></div>')
    return "".join(parts)


def _share_bars(result) -> str:
    bars = ctl.share_bars(result)
    if not bars:
        return ""
    parts = ['<h2>How much each leak cost</h2><div class="card">',
             f'<p>The difference of {_e(ctl.fmt(result.inflation, True))} is split between the leaks with Shapley '
             "values: every combination of fixes was scored, so the parts add up exactly to the total. A negative "
             "part means fixing that leak raised the score.</p>"]
    for bar in bars:
        width = max(2.0, round(abs(bar.part) * 100, 1)) if bar.part else 0     # the window may sign `part`
        span = f' <span class="small">(95% range {_e(bar.interval)})</span>' if bar.interval else ""
        parts.append(f'<div class="bar-row"><div class="bar-label"><span>{_e(bar.name)}</span>'
                     f'<span>{_e(bar.share)}{span}</span></div>'
                     f'<div class="bar {"lowers" if bar.kind == "lowers" else ""}"><div style="width:{width}%">'
                     f'</div></div><div class="small">{_e(bar.note)}</div></div>')
    lines = _combine_lines(result)
    if lines:
        parts.append('<p class="small" style="margin-top:1rem">' + " ".join(_e(line) for line in lines) + "</p>")
    parts.append("</div>")
    return "".join(parts)


def _combine_lines(result) -> list[str]:
    """How each pair of leaks combines, in a sentence a reader can follow."""
    lines = []
    for (a, b), value in sorted(result.interactions.items(), key=lambda item: -abs(item[1])):
        meaning = ctl.describe_interaction(value, result.inflation)
        a_name, b_name = ctl.label(a), ctl.label(b).lower()
        if meaning.startswith("Overlap"):
            lines.append(f"{a_name} and {b_name} overlap: fixing one already removes part of the other.")
        elif meaning.startswith("Mask"):
            lines.append(f"{a_name} and {b_name} cover for each other: fixing either one alone changes little, "
                         "and most of the drop appears only when both are fixed.")
    return lines


def _warnings(result) -> str:
    """The warnings a reader must see before trusting the numbers, outside the technical section."""
    if not result.warnings:
        return ""
    return ('<div class="card todo warn"><strong>Before you use these numbers</strong><ul class="clean">'
            + "".join(f"<li>{_e(w)}</li>" for w in result.warnings) + "</ul></div>")


def _clean_checks(audit) -> str:
    clean, skipped = ctl.clean_checks(list(audit.findings.values())), ctl.skipped_checks(list(audit.findings.values()))
    if not clean and not skipped:
        return ""
    parts = ['<h2>Checks that found nothing</h2><div class="card">']
    if clean:
        parts.append('<p>These leaks were looked for and are not in your data:</p><ul class="clean">'
                     + "".join(f"<li>{_e(name)}</li>" for name, _ in clean) + "</ul>")
    if skipped:
        parts.append('<p style="margin-top:0.8rem">These checks could not run:</p><ul class="clean">'
                     + "".join(f"<li><strong>{_e(name)}</strong>: {_e(why)}</li>" for name, why in skipped)
                     + "</ul>")
    parts.append("</div>")
    return "".join(parts)


def _script(result) -> str:
    script = result.script
    if script is None:
        return ""
    parts = [f'<h2>What we saw in your code</h2><div class="card"><p><code>{_e(script["file"])}</code> was read '
             "(not run) for leaks that leave no trace in the data. These are listed here but are not part of the "
             "numbers above.</p>"]
    if not script["findings"]:
        parts.append("<p>No leak was found in the code.</p>")
    else:
        parts.append("<table><tr><th>Where</th><th>Leak</th><th>Sure?</th><th>What to change</th></tr>")
        for f in script["findings"]:
            where = script["where"].get(str(f["line"]), f"line {f['line']}")
            sure = "yes" if f["level"] == "found" else "possibly"
            parts.append(f"<tr><td>{_e(where)}</td><td>{_e(f['title'])}</td><td>{sure}</td>"
                         f"<td>{_e(f['message'])} {_e(f['fix'])}</td></tr>")
        parts.append("</table>")
    parts.append("</div>")
    return "".join(parts)


def _files(names: set[str], prefix: str) -> str:
    rows = [(name, what, when) for name, what, when in FILES if name in names]
    if not rows:
        return ""
    where = f"in the <code>{_e(prefix.rstrip('/'))}</code> folder" if prefix else "next to this report"
    parts = [f'<h2>The other files</h2><div class="card"><p>Everything else is {where}. You do not need to open '
             "them to understand the result.</p><table><tr><th>File</th><th>What it is</th><th>When you need it"
             "</th></tr>"]
    for name, what, when in rows:
        parts.append(f"<tr><td><code>{_e(name)}</code></td><td>{_e(what)}</td><td>{_e(when)}</td></tr>")
    parts.append("</table></div>")
    return "".join(parts)


def _details(audit) -> str:
    result = audit.result
    settings = audit.settings
    rows = [("How the scores were made", ctl.estimand_detail(result).removeprefix("Estimand: ").rstrip(".")),
            *ctl.result_facts(result),
            ("Model", settings.get("model", "–")),
            ("Bootstrap samples", settings.get("n_boot", "–")),
            ("Random seed", audit.sources.get("seed", "–"))]
    parts = ["<details><summary>Technical details</summary>", "<h3>Settings</h3><table>"]
    parts += [f"<tr><th>{_e(k)}</th><td>{_e(v)}</td></tr>" for k, v in rows]
    parts.append("</table>")

    share = ctl.share_rows(result)
    if share:
        parts.append("<h3>Shares of the inflation</h3><table><tr><th>Leak</th><th>Share</th><th>95% range</th>"
                     "<th>Fixed alone</th><th>Fixed last</th></tr>")
        parts += ["<tr>" + "".join(f"<td>{_e(c)}</td>" for c in row) + "</tr>" for row in share]
        parts.append("</table>")
    if audit.sensitivity is not None:
        parts.append("<h3>Preprocessing check</h3>"
                     + "".join(f"<p>{_e(line)}</p>" for line in ctl.sensitivity_text(audit.sensitivity).split("\n")))
    if audit.proxy_check is not None:
        parts.append(f"<h3>Stand-in model check</h3><p>{_e(ctl.proxy_check_text(audit.proxy_check))}</p>")
    notes = list(result.bootstrap.notes) if result.bootstrap is not None else []
    if notes:
        parts.append('<h3>Notes on the intervals</h3><ul class="clean">'
                     + "".join(f"<li>{_e(n)}</li>" for n in notes) + "</ul>")
    parts.append("</details>")
    return "".join(parts)


def summary_html(audit, names: set[str] | None = None, prefix: str = "") -> str:
    """The whole report as one HTML page. `names` are the export's other files, `prefix` their folder."""
    from leakdeflator import __version__

    result = audit.result
    data = audit.sources.get("data")
    data_name = Path(data).name if isinstance(data, str) else "data passed in memory"
    words, number = ctl.answer_title(result)
    title_number = f'<span class="num">{_e(number)}</span>' if number else ""
    kind = "Review of published work" if result.review is not None else "Audit of your own model"
    to_do, why, style = _what_to_do(result)

    verdict = ""
    text, status = ctl.verdict(result)
    if text:
        verdict = f'<div class="card verdict {"reproduced" if status == "reproduced" else ""}">{_e(text)}</div>'

    body = [
        "<h1>LeakDeflator report</h1>",
        f'<p class="meta">{_e(kind)} · {_e(data_name)} · {datetime.now().strftime("%d %B %Y, %H:%M")} · '
        f"LeakDeflator {_e(__version__)}</p>",
        verdict,
        f'<div class="card answer"><h2>{_e(words)}{title_number}</h2>'
        f'<p class="lead">{_e(ctl.answer_lead(result))}</p>{_tiles(result)}'
        '<p class="small" style="margin-top:0.8rem">Each 95% range shows how much the number could move with a '
        "different sample of test rows. The wider it is, the less certain the number.</p></div>",
        f'<div class="card todo {style}"><strong>{_e(to_do)}</strong>{_e(why)}</div>',
        _warnings(result),
        f"<h2>{_e(ctl.findings_title(list(audit.findings.values()))[0])}</h2>",
        _leak_cards(audit),
        _share_bars(result),
        _script(result),
        _clean_checks(audit),
        _files(names or set(), prefix),
        _details(audit),
    ]
    return ("<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
            f"<title>LeakDeflator report: {_e(data_name)}</title><style>{STYLE}</style></head>"
            f"<body><main>{''.join(body)}</main></body></html>\n")


def write_summary(audit, path: Path, names: set[str] | None = None, prefix: str = "") -> Path:
    path.write_text(summary_html(audit, names, prefix), encoding="utf-8")
    return path
