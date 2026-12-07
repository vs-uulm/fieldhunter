---
name: fieldhunter-testing
description: >-
  Run tiered pytest and doctest verification, isolate test outputs to tmp_path,
  and perform mandatory post-edit diff and integrity checks in fieldhunter. Use
  this skill whenever writing tests, modifying code, or validating changes in
  this repository.
---

# Testing, Doctests & Post-Edit Integrity Checks

Aligned with `contrib/nemesys/.aiassistant/rules/testing-and-doctests.md` and `patch.md`.

## 1. Live Doctests in `src/fieldhunter/`

- `pyproject.toml` configures `pytest` with `addopts = "-vv --doctest-modules"` and `testpaths = ["src", "tests"]`.
- Any `>>>` / `...` docstring examples in `src/fieldhunter/` execute as live tests. Whenever you change an import path, signature, return type, or attribute name, update affected doctests in the same change.

## 2. Tiered `pytest` Workflow

1. **During iteration**: Run targeted test module(s) plus modified library modules (for doctests):
   ```bash
   uv run pytest tests/test_base.py tests/test_fieldtypes.py src/fieldhunter/
   ```
2. **Before intermediate commits**: Run unit and doctest suites quickly:
   ```bash
   uv run pytest --ignore=tests/test_scripts_e2e.py
   ```
3. **Before finishing refactors or CLI/batch changes**: Run the full suite including E2E tests:
   ```bash
   uv run pytest
   ```

## 3. Test Isolation & Fixtures

- **Zero side effects in `reports/`**: Always route script and report-writer outputs in tests to pytest's `tmp_path` (`-o str(tmp_path)` for CLI scripts, `report_folder=str(tmp_path)` for `FieldTypeReport.save_workbook` / `csv_append` / `write_coverage_report`). Never let tests write artifacts into the repository's `reports/` directory.
- **Synthetic & lightweight test data**: Prefer synthetic `L4NetworkMessage` fixtures for unit tests and committed lightweight traces (`contrib/nemesys/data/deduped-orig/dns_ictf2010_deduped-2.pcap`, `contrib/nemesys/data/maxdiff-fromOrig/ntp_SMIA-20111010_maxdiff-100.pcap`) for E2E tests.
- **Matplotlib cleanup**: Close figures explicitly (`plt.close(fig)` / `plt.close("all")`) in tests and non-interactive script runs to prevent figure leaks or headless backend hangs.

## 4. Mandatory Post-Edit Integrity Checks

After every code modification:

1. Prefer targeted patch edits over whole-file rewrites when changing parts of existing files.
2. Inspect `git diff --stat` and `git diff` to verify only intended lines changed and no existing functionality was accidentally dropped.
3. Run `uv run pytest` (tiered during iteration, full suite before finishing) and confirm `reports/` was not polluted.
