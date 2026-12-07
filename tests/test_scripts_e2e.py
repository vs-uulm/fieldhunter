"""
End-to-end integration tests for FieldHunter scripts, batch drivers, report combining,
and HTML overview generation, routing all generated artifacts to ``tmp_path``.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
TRACE_DNS_2 = str(REPO_ROOT / "contrib" / "nemesys" / "data" / "deduped-orig" / "dns_ictf2010_deduped-2.pcap")
TRACE_NTP_100 = str(REPO_ROOT / "contrib" / "nemesys" / "data" / "maxdiff-fromOrig" / "ntp_SMIA-20111010_maxdiff-100.pcap")


def run_script(
    script_name: str,
    args: Sequence[str],
    input_text: Optional[str] = None,
    timeout: int = 120,
) -> subprocess.CompletedProcess:
    """Run a python script from ``scripts/`` using ``uv run`` in the repo root."""
    script_path = str(REPO_ROOT / "scripts" / script_name)
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{REPO_ROOT / 'src'}:{REPO_ROOT / 'contrib' / 'nemesys' / 'src'}:{env.get('PYTHONPATH', '')}"

    cmd = ["uv", "run", script_path, *args]
    return subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        env=env,
        input=input_text,
        text=True,
        capture_output=True,
        timeout=timeout,
    )


class TestFieldHunterScriptsE2E:
    """End-to-end tests for scripts/fh.py, scripts/fh_relaxed.py, and scripts/trace_statistics.py."""

    def test_fh_literal_default_trace(self, tmp_path):
        res = run_script("fh.py", [TRACE_DNS_2, "-o", str(tmp_path)])
        assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        assert "Dissection complete." in res.stdout
        assert "Calculate FMS..." in res.stdout

        run_dirs = list(tmp_path.glob("fieldhunter-literal_*"))
        assert len(run_dirs) == 1
        assert (run_dirs[0] / "ScoreStatistics.csv").is_file()
        assert (run_dirs[0] / "FormatMatchMetrics.csv").is_file()
        assert (run_dirs[0] / "Symbols.csv").is_file()
        assert (run_dirs[0] / "fh-coverage.csv").is_file()
        assert len(list(run_dirs[0].glob("FieldTypeReport_*.xlsx"))) == 1
        assert (tmp_path / "run-metadata.md").is_file()

    def test_fh_relaxed_ntp_trace_and_debug(self, tmp_path):
        res = run_script("fh_relaxed.py", [TRACE_NTP_100, "-d", "-o", str(tmp_path)])
        assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        assert "Coverage (ratio of TP bytes):" in res.stdout

        run_dirs = list(tmp_path.glob("fieldhunter-relaxed_*"))
        assert len(run_dirs) == 1
        assert (run_dirs[0] / "ScoreStatistics.csv").is_file()
        assert (run_dirs[0] / "example-inference-minmeanmax.tikz").is_file()
        assert (run_dirs[0] / "fh-coverage.csv").is_file()
        assert len(list(run_dirs[0].glob("FieldTypeReport_*.xlsx"))) == 1
        assert (tmp_path / "run-metadata.md").is_file()

    def test_fh_interactive_mode(self, tmp_path):
        res = run_script(
            "fh.py",
            [TRACE_DNS_2, "-i", "-o", str(tmp_path)],
            input_text="exit\n",
        )
        assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        assert "segmented_messages, symbols" in res.stdout

    def test_fh_invalid_file(self):
        res = run_script("fh.py", ["nonexistent_path.pcap"])
        assert res.returncode != 0
        assert "File not found" in res.stdout or "File not found" in res.stderr

    def test_trace_statistics_default(self, tmp_path):
        res = run_script("trace_statistics.py", [TRACE_DNS_2, "-o", str(tmp_path)])
        assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        assert (tmp_path / "flows.csv").is_file()
        assert (tmp_path / "typeAndLengthEntropies.csv").is_file()
        assert (tmp_path / "dns_ictf2010_deduped-2.pdf").is_file()
        assert (tmp_path / "run-metadata.md").is_file()

    def test_trace_statistics_invalid_file(self):
        res = run_script("trace_statistics.py", ["nonexistent_path.pcap"])
        assert res.returncode != 0
        assert "File not found" in res.stdout or "File not found" in res.stderr


class TestFieldHunterBatchScriptsE2E:
    """End-to-end tests for batch runners, report combining, and HTML overview generation."""

    def test_eval_fh_dry_run(self):
        batch_script = REPO_ROOT / "batch" / "eval-fh.sh"
        res = subprocess.run(
            ["bash", str(batch_script), "--dry-run", "-c", "batch/configs/test-ntp-single.env"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        assert "Planned Execution Matrix:" in res.stdout
        assert "Dry run complete" in res.stdout

    def test_eval_fh_relaxed_dry_run(self):
        batch_script = REPO_ROOT / "batch" / "eval-fh-relaxed.sh"
        res = subprocess.run(
            ["bash", str(batch_script), "--dry-run", "-c", "batch/configs/test-ntp-single.env"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        assert "Planned Execution Matrix:" in res.stdout
        assert "Dry run complete" in res.stdout

    def test_eval_traces_dry_run(self):
        batch_script = REPO_ROOT / "batch" / "eval-traces.sh"
        res = subprocess.run(
            ["bash", str(batch_script), "--dry-run", "-c", "batch/configs/test-ntp-single.env"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        assert "Planned Execution Matrix:" in res.stdout
        assert "Dry run complete" in res.stdout

    def test_report_combining_and_html_overview(self, tmp_path):
        lit_batch = tmp_path / "fieldhunter-001-literal-abc1234"
        lit_trace_dir = lit_batch / "dns_ictf2010_deduped-2"
        rel_batch = tmp_path / "fieldhunter-001-relaxed-abc1234"
        rel_trace_dir = rel_batch / "dns_ictf2010_deduped-2"

        res_lit = run_script("fh.py", [TRACE_DNS_2, "-o", str(lit_trace_dir)])
        assert res_lit.returncode == 0, f"LIT STDERR:\n{res_lit.stderr}"

        res_rel = run_script("fh_relaxed.py", [TRACE_DNS_2, "-o", str(rel_trace_dir)])
        assert res_rel.returncode == 0, f"REL STDERR:\n{res_rel.stderr}"

        combine_script = str(REPO_ROOT / "contrib" / "nemesys" / "batch" / "combine-reports.py")
        for batch_dir in (lit_batch, rel_batch):
            comb = subprocess.run(
                ["uv", "run", "python", combine_script, "nemesys-fms", "--force", str(batch_dir)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=30,
            )
            assert comb.returncode == 0, f"COMB STDERR:\n{comb.stderr}"
            assert (batch_dir / "ScoreStatistics-combined.xls").is_file()

        index_html = tmp_path / "index.html"
        json_out = tmp_path / "overview.json"
        overview = subprocess.run(
            [
                "uv",
                "run",
                "python",
                str(REPO_ROOT / "batch" / "report-overview.py"),
                "-r",
                str(tmp_path),
                "-o",
                str(index_html),
                "--json-out",
                str(json_out),
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert overview.returncode == 0, f"OVERVIEW STDERR:\n{overview.stderr}"
        assert index_html.is_file()
        html_text = index_html.read_text(encoding="utf-8")
        assert "FieldHunter Evaluation Reports Overview" in html_text
        assert "fieldhunter-001-literal-abc1234" in html_text
        assert "fieldhunter-001-relaxed-abc1234" in html_text

        data = json.loads(json_out.read_text(encoding="utf-8"))
        assert data["summary"]["batchCount"] == 2
        assert data["summary"]["runCount"] == 2
