---
name: fieldhunter-environment
description: >-
  Set up and verify the fieldhunter uv environment (with editable nemere from
  contrib/nemesys), run pytest and evaluation scripts, and follow repository git
  hygiene rules. Use this skill whenever running pytest, running evaluation
  scripts, modifying dependencies, or working with git history/submodules in
  this repository.
---

# FieldHunter Environment & Git Hygiene Runbook

This repository uses a single `uv`-managed Python environment (`.venv`, Python >= 3.10) defined by `pyproject.toml`:

- Installs `fieldhunter` (from `src/`) and `nemere` (editable from `contrib/nemesys`) along with `openpyxl`, `pyitlib`, `matplotlib`, `tabulate`, `ipython`, and `pytest`.
- No external `netzob` package is required because `contrib/nemesys` provides native `AbstractMessage`, `L4NetworkMessage`, and `Symbol` implementations.

## Setup Procedure

```bash
uv sync
```

System prerequisites on Linux: `tshark` (Wireshark CLI) for ground-truth dissector evaluation.

## Validation Steps

1. Run the full test suite (including live doctests):
   ```bash
   uv run pytest
   ```
2. Optional quick CLI smoke test on a fast trace (output isolated to a temporary directory):
   ```bash
   uv run scripts/fh_relaxed.py contrib/nemesys/data/maxdiff-fromOrig/ntp_SMIA-20111010_maxdiff-100.pcap -o /tmp/fh-smoke
   ```

## Git Hygiene & Cross-Platform Practices

Adopted from `contrib/nemesys/.aiassistant/rules/git-and-environment.md`:

- **Atomic, verified commits**: Commit one logical fix or refactor layer per commit, ensuring `uv run pytest` passes before each commit.
- **Clean working tree**: Never commit generated artifacts from `reports/`, `.pytest_cache/`, `__pycache__/`, or ad-hoc scratch scripts. Verify `git status -s` is clean after committing.
- **History safety**: Do not push, force-push, rebase, or amend published commits unless the user explicitly asks.
- **Line endings**: Keep LF (`\n`) line endings in Python/shell files; preserve existing EOL style in `.idea/*.xml` when editing them.
- **Case-only renames on case-insensitive filesystems**: Use a two-step `git mv` via a temporary filename if renaming files by case only.
