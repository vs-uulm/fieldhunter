#!/usr/bin/env python3
"""
Generate a self-contained interactive HTML/JavaScript overview dashboard (``reports/index.html``)
for all FieldHunter evaluation reports in ``reports/``.

Delegates scanning and HTML rendering to ``contrib/nemesys/batch/report-overview.py`` so the
dashboard format, KPIs, charts, heatmap matrix, CSV export, and CLI options stay aligned with
``contrib/nemesys`` without duplicating the template.
"""
from __future__ import annotations

import importlib.util
import re
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
NEMESYS_OVERVIEW_PATH = REPO_ROOT / "contrib" / "nemesys" / "batch" / "report-overview.py"


def _load_nemesys_overview_module():
    if not NEMESYS_OVERVIEW_PATH.is_file():
        raise FileNotFoundError(
            f"NEMESYS report overview script not found at '{NEMESYS_OVERVIEW_PATH}'. "
            "Ensure the contrib/nemesys submodule is initialized."
        )
    spec = importlib.util.spec_from_file_location("_nemesys_report_overview", NEMESYS_OVERVIEW_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    module._BATCH_NAME_RE = re.compile(
        r"^(?P<prefix>[A-Za-z0-9_-]+?)-(?P<seq>\d+)-(?P<kind>[A-Za-z0-9_-]+?)-(?P<commit>[0-9a-f]{6,40}|unknown)$"
    )
    module.HTML_TEMPLATE = (
        module.HTML_TEMPLATE
        .replace(
            "<title>NEMESYS Evaluation Reports Overview</title>",
            "<title>FieldHunter Evaluation Reports Overview</title>",
        )
        .replace("<h1>NEMESYS Reports Overview</h1>", "<h1>FieldHunter Reports Overview</h1>")
    )
    return module


def scan_reports(reports_dir: Path, output_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Scan ``reports_dir`` and return the structured dashboard payload."""
    module = _load_nemesys_overview_module()
    return module.scan_reports(reports_dir, output_dir=output_dir)


def generate_report_overview(
    reports_dir: Path,
    output_path: Path,
    json_out: Optional[Path] = None,
) -> Dict[str, Any]:
    """Scan ``reports_dir`` and write ``output_path`` (typically ``reports/index.html``)."""
    module = _load_nemesys_overview_module()
    return module.generate_report_overview(reports_dir, output_path, json_out=json_out)


def main(argv: Optional[Sequence[str]] = None) -> int:
    module = _load_nemesys_overview_module()
    return int(module.main(argv))


if __name__ == "__main__":
    raise SystemExit(main())
