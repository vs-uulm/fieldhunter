---
name: fieldhunter-conventions
description: >-
  Enforce fieldhunter coding style, module/identifier naming conventions,
  nemere API usage, and report/CLI contracts aligned with contrib/nemesys. Use
  this skill whenever creating, renaming, refactoring, or reviewing Python
  modules, CLI scripts, or batch scripts in this repository.
---

# Naming Conventions, Architecture & Contracts

Aligned with `contrib/nemesys/.aiassistant/rules/naming-conventions.md` and `architecture-and-pipelines.md`.

## 1. Directories & Filenames

- **Package (`src/fieldhunter/`)**: Lowercase `snake_case` package directory (`inference/`, `utils/`).
- **Library modules (`src/fieldhunter/**/*.py`)**: Use **`lowerCamelCase`** for multi-word module filenames (intentional project convention matching `nemere`), e.g., `fieldtypesRelaxed.py`. Use lowercase for single-word modules (`base.py`, `eval.py`, `common.py`, `fieldtypes.py`, `cli.py`).
- **Scripts (`scripts/*.py`)**: Lowercase `snake_case`, e.g., `fh.py`, `fh_relaxed.py`, `trace_statistics.py`.
- **Tests (`tests/test_*.py`)**: Lowercase `snake_case` prefixed with `test_`.

## 2. Python Identifiers (PEP 8)

- **Classes & Exceptions**: `PascalCase` (`NgramIterator`, `Flows`, `FieldType`, `FieldTypeReport`, `GroundTruth`, `FieldHunterResult`).
- **Functions, Methods, Properties, Parameters, and Public Attributes**: Strict PEP 8 `snake_case` across `src/fieldhunter/`, `scripts/`, and `tests/` (e.g., `match_query_response`, `split_directions`, `list_to_ranges`, `segmented_messages_and_symbols`, `lookup_overlap`, `save_workbook`).
- **Private / Internal Helpers & Attributes**: Leading underscore(s) + `snake_case` (e.g., `_pos_len_to_segments`, `_values_to_correlate`, `_src_dst_bytes`).
- **No numeric shorthands**: Spell out words such as `to` and `for` instead of `2` or `4` (e.g., `list_to_ranges`, `_pos_len_to_segments`, `_values_to_correlate`).
- **Constants**: `UPPER_SNAKE_CASE` (e.g., `PRECEDENCE`, `HEADERS`, `OVERVIEW_HEADERS`, `OV_TITLE`, `FIELDTYPES`, `DEFAULT_REPORT_FOLDER`).
- **Tests**: Name test functions and methods `test_<behavior>()` in `snake_case`.

## 3. Architecture & `nemere` API Usage

- **No Netzob dependency**: Use `nemere`'s native message and symbol abstractions (`nemere.core.message.AbstractMessage`, `L4NetworkMessage`, `nemere.core.symbol.Symbol`) directly.
- **`nemere` API usage**:
  - Use `nemere`'s current `snake_case` APIs (`SpecimenLoader.message_pool`, `SpecimenLoader.pcap_file_name`, `MessageComparator.field_overlap`, `MessageComparator.lookup_field`, `MessageComparator.lookup_values_for_field_name`, `MessageComparator.parsed_messages`, `MessageComparator.pprint_interleaved`, `ParsedMessage.get_values_by_name`, `MessageAnalyzer.calc_entropy`, `is_overlapping`, `symbols_from_segments`, `segments_from_symbols`, `write_and_print_fms_report`, `nemere.core.cli` helpers).
  - Always load traces at `TRANSPORT_LAYER` (`4`) from `nemere.core.pcapImporter` (FieldHunter requires TCP/UDP over IP, Section 6.6).
  - Extract IP/port metadata via `extract_ip_bytes` / `extract_l4_endpoints` in `fieldhunter.utils.base` (modern `L4NetworkMessage` stores `source`/`destination` as IP strings, `source_port`/`destination_port` as separate ints, and transport protocol in `protocol_stack["l4"]["proto"]`).
  - Use `uv run python contrib/nemesys/batch/combine-reports.py nemesys-fms <report_dir>` for FMS report consolidation.
- **No wildcard imports**: Always use explicit imports across `src/fieldhunter/`, `scripts/`, and `tests/`.
- **CLI structure**:
  - Scripts in `scripts/` expose `build_parser() -> argparse.ArgumentParser` and `main(argv: Optional[Sequence[str]] = None) -> int`, use `from __future__ import annotations`, and reuse `nemere.core.cli` argument helpers.
  - Accept `-o`/`--output-dir` so callers and tests never implicitly write into `reports/`.

## 4. Refactoring & Data Contracts

- **No legacy aliases or deprecation wrappers**: When renaming symbols or modules, update all call sites (imports, doctests, scripts, batch runners, skills, and tests) directly instead of keeping compatibility aliases.
- **Preserve external data contracts**: Keep standard `nemere` FMS report outputs (`ScoreStatistics.csv`, `FormatMatchMetrics.csv`, `Symbols.csv`, `example-inference-minmeanmax.tikz`, `run-metadata.md`) alongside FieldHunter outputs (`FieldTypeReport_*.xlsx`, `fh-coverage.csv`, `flows.csv`, `typeAndLengthEntropies.csv`) so `contrib/nemesys/batch/combine-reports.py` and `batch/report-overview.py` (`reports/index.html`) remain compatible.
- **Decouple computation from disk I/O**: Keep inference functions free of filesystem side effects; pass explicit output directories to report writers.
