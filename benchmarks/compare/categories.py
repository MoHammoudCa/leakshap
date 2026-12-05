"""One vocabulary for what each tool reports, and which reports count as finding which planted leak.

Every tool's findings are mapped to these categories by its adapter. The rule for "the tool found the planted
leak" (ACCEPTED) was written before the comparison run and is not changed after seeing results (WP4b plan, section 7).
"""
from __future__ import annotations

CATEGORIES = {
    "overlap": "the same or nearly the same rows in training and test data",
    "oversampling": "synthetic rows made before the split",
    "group": "one entity (person, patient, record) on both sides of the split",
    "time": "test rows older than training rows",
    "proxy": "a feature that stands in for the target",
    "preprocessing": "a transformation or feature selection fitted on the test data too",
    "multi_test": "the same test data used to choose between models",
    "other": "a finding the tool reports without a leak type",
}

# planted leak (LeakBench short names, plus the code-level scenarios) -> categories that count as finding it.
# A group leak shows up as near-identical rows of the same entity, so "overlap" also counts for it.
ACCEPTED = {
    "dup": {"overlap"},
    "near": {"overlap"},
    "smote": {"oversampling", "overlap"},
    "group": {"group", "overlap"},
    "hidden": {"group", "overlap"},
    "temporal": {"time"},
    "proxy": {"proxy"},
    "oversampling_code": {"oversampling", "overlap"},
    "preprocessing_code": {"preprocessing"},
    "selection_code": {"preprocessing"},
    "multi_test_code": {"multi_test"},
    "split_groups_code": {"group", "overlap"},
    "split_time_code": {"time"},
    "duplicates_code": {"overlap"},
}


def found(planted: list[str], reported: set[str]) -> dict:
    """For each planted leak, whether a reported category counts as finding it."""
    return {leak: bool(ACCEPTED[leak] & reported) for leak in planted}
