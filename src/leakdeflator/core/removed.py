"""Which rows the fixes take out, and why: the source of cleaned_data.csv and removed_rows.csv."""
from __future__ import annotations

import numpy as np
import pandas as pd

from leakdeflator.core.detectors import HiddenGroupDetector
from leakdeflator.core.state import AuditState

COLUMNS = ["row_id", "split_before", "reason", "detail"]


def row_ids(state: AuditState) -> np.ndarray:
    """The ID of every row: the ID column when there is one, else the row number."""
    if state.id_col:
        return state.data[state.id_col].to_numpy()
    return np.arange(len(state.data))


def in_split(state: AuditState) -> np.ndarray:
    return np.union1d(state.train_idx, state.test_idx)


def group_details(detector, state: AuditState, rows) -> list[str]:
    labels = detector.labels(state)
    if labels is None:
        return [""] * len(rows)
    if isinstance(detector, HiddenGroupDetector):
        found = detector.search(state)
        name = "hidden ID " + " + ".join(found["columns"]) if found else "hidden ID"
    else:
        name = detector._column(state)
    return [f"{name} '{labels[r]}' is also in training" for r in rows]


def temporal_details(detector, state: AuditState, rows, how: str) -> list[str]:
    col = detector._column(state)
    if col is None:
        return [""] * len(rows)
    values = state.data[col].to_numpy()
    if how == "filter":
        return [f"{col} {values[r]} is older than the latest training row" for r in rows]
    return [f"{col} {values[r]} falls in the gap before the time cutoff" for r in rows]


def oversampling_details(detector, state: AuditState, rows, ids) -> list[str]:
    result = detector.scan(state)
    if result.get("status") != "synthetic":
        return [""] * len(rows)
    parents = dict(zip(result["synthetic_rows"].tolist(), result["parents"].tolist()))
    children = {}
    for child, pair in parents.items():
        for parent in pair:
            children.setdefault(parent, []).append(child)
    details = []
    for r in rows:
        if r in parents:
            details.append("synthetic row made from rows " + " and ".join(str(ids[p]) for p in parents[r]))
        elif r in children:
            details.append("test row used to make synthetic rows "
                           + ", ".join(str(ids[c]) for c in children[r][:5])
                           + (" and more" if len(children[r]) > 5 else ""))
        else:
            details.append("")
    return details


def explain(detector, how: str, state: AuditState, rows, ids) -> list[str]:
    """One short reason per removed row, read from the state just before the fix."""
    name = detector.leak_type
    if name in ("exact_duplicates", "near_duplicates"):
        matches = detector.matches(state, rows)
        word = "copy" if name == "exact_duplicates" else "near copy"
        return [f"{word} of training row {ids[matches[r]]}" if r in matches else "" for r in rows]
    if name in ("group_leakage", "hidden_groups"):
        return group_details(detector, state, rows)
    if name == "temporal_leakage":
        return temporal_details(detector, state, rows, how)
    if name == "oversampling":
        return oversampling_details(detector, state, rows, ids)
    return [""] * len(rows)


def removed_rows(audit) -> pd.DataFrame:
    """Replay the fixes in the game's order; each row that leaves the split is listed once."""
    return replay(audit)[1]


def replay(audit) -> tuple[np.ndarray, pd.DataFrame]:
    """The positions of the removed rows and the removed_rows table."""
    state0 = audit.state
    ids = row_ids(state0)
    split_before = pd.Series("", index=range(len(state0.data)), dtype=object)
    split_before.iloc[state0.train_idx] = "train"
    split_before.iloc[state0.test_idx] = "test"
    detectors = {d.leak_type: d for d in audit.detectors.values()}
    seen: set[int] = set()
    records = []

    def trace(player, how, before, after):
        gone = np.setdiff1d(in_split(before), in_split(after))
        gone = [int(r) for r in gone if int(r) not in seen]
        if not gone:
            return
        seen.update(gone)
        detector = detectors.get(player.name)
        how = "filter" if how == "filter" or player.kind == "test_filter" else "apply"
        details = explain(detector, how, before, gone, ids) if detector is not None else [""] * len(gone)
        records.extend((ids[r], split_before.iloc[r], player.name, d) for r, d in zip(gone, details))

    audit.corrected_state(trace=trace)
    return np.array(sorted(seen), dtype=int), pd.DataFrame(records, columns=COLUMNS)


def cleaned_data(audit, positions) -> pd.DataFrame:
    """The original data without the removed rows (given by position), with a row_id column first."""
    state = audit.state
    ids = row_ids(state)
    keep = np.ones(len(state.data), dtype=bool)
    keep[np.asarray(positions, dtype=int)] = False
    frame = state.data.loc[keep].reset_index(drop=True)
    name = "row_id"
    if name in frame.columns and name != state.id_col:
        name = "leakdeflator_row_id"
    if name not in frame.columns:
        frame.insert(0, name, ids[keep])
    else:
        frame = frame[[name] + [c for c in frame.columns if c != name]]
    return frame
