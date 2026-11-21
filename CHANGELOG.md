# Changelog

## [Unreleased]

### Added
- `AuditState`, the shared state holding data, split, column roles and the global seed.
- `Finding`, the result object every detector returns.
- Detectors with `detect()` and `fix()`: exact duplicates, near-duplicates, group leakage.
- `suggest_group_columns()` to pre-select likely entity columns.
- Test suite and GitHub Actions CI on Windows and Linux.
