"""Join what the code shows with what the data audit found.

A leak can show in the code, in the data, or in both. Where both are possible, the data settles what the
code can only suspect: a column that looks like a group is one if its values repeat on both sides of the split.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from .rules import ScriptFinding

# the data checks that can show the same leak as a rule of the script check
IN_THE_DATA = {
    "S4": ("oversampling",),
    "S7": ("target_encoding",),
    "S9": ("exact_duplicates",),
    "S12": ("group_leakage", "hidden_groups"),
    "S13": ("temporal_leakage",),
    "S14": ("target_proxy",),
    "S15": ("id_leakage",),
    "S16": ("exact_duplicates", "near_duplicates", "oversampling"),
}
BOTH, CODE_ONLY, NOT_IN_DATA = "code and data", "code only", "code, not seen in the data"


@dataclass(frozen=True)
class Linked:
    finding: ScriptFinding
    evidence: str               # "code and data", "code only", or "code, not seen in the data"
    data_leaks: tuple = ()      # the data findings that show the same leak
    note: str = ""

    def to_dict(self) -> dict:
        f = self.finding
        return {"rule": f.rule, "leak": f.leak, "title": f.title, "level": f.level, "line": f.line,
                "column": f.column, "step": f.step, "message": f.message, "fix": f.fix, "evidence": self.evidence,
                "data_leaks": list(self.data_leaks), "note": self.note}


def flagged_columns(finding) -> list[str]:
    return list(finding.details.get("flagged", [])) if finding is not None else []


def group_in_the_data(state, column: str) -> tuple[int, int] | None:
    """How many values of a column have rows on both sides, and how many values there are (None: one row each)."""
    if column not in state.data.columns:
        return None
    values = state.data[column]
    if values.nunique() >= len(values.dropna()):
        return 0, 0
    both = set(values.iloc[state.train_idx].dropna()) & set(values.iloc[state.test_idx].dropna())
    return len(both), int(values.nunique())


def link(findings: list[ScriptFinding], audit) -> list[Linked]:
    """Each script finding with the evidence the data adds. A suspicion the data rules out is left out."""
    data = audit.findings
    out = []
    for item in findings:
        kinds = IN_THE_DATA.get(item.rule)
        if kinds is None:
            out.append(Linked(item, CODE_ONLY, note="The data file looks the same with or without this leak."))
            continue
        shown = tuple(k for k in kinds if k in data and data[k].detected)
        if item.rule in ("S14", "S15") and item.column:       # the data finding must be about the same column
            shown = tuple(k for k in shown if item.column in flagged_columns(data[k]))
        if item.rule == "S12" and item.column and not shown:
            counts = group_in_the_data(audit.state, item.column)
            if counts == (0, 0):
                continue                                      # every row has its own value: not a group
            if counts is not None and counts[0] == 0:
                continue                                      # groups exist, and the split keeps them apart
            if counts is not None:
                note = f"In the data, {counts[0]} of {counts[1]} values of '{item.column}' have rows on both sides."
                if audit.state.group_col != item.column:
                    note += f" Name '{item.column}' as the group column to measure what this does to the score."
                out.append(Linked(replace(item, level="found"), BOTH, note=note))
                continue
        if shown:
            out.append(Linked(replace(item, level="found"), BOTH, shown, "The data audit shows the same leak."))
        else:
            out.append(Linked(item, NOT_IN_DATA, note="The data audit did not find it. The file may have been saved "
                                                      "before this step of the script."))
    return out


def only_in_the_data(findings: list[ScriptFinding], audit) -> list[str]:
    """Leaks the data audit found that no line of the script explains."""
    explained = {kind for item in findings for kind in IN_THE_DATA.get(item.rule, ())}
    return [name for name, found in audit.findings.items() if found.detected and name not in explained]
