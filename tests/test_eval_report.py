"""Unit tests for FieldHunter evaluation reporting utilities."""
from __future__ import annotations

import csv
from pathlib import Path

from openpyxl import load_workbook

from nemere.core.loader import SpecimenLoader
from nemere.core.pcapImporter import TRANSPORT_LAYER
from nemere.validation.dissectorMatcher import MessageComparator
from nemere.validation.parsedMessage import ParsedMessage

from fieldhunter.inference.common import run_fieldhunter_inference
from fieldhunter.utils.base import Flows
from fieldhunter.utils.eval import (
    FieldTypeReport,
    GroundTruth,
    calculate_coverage,
    csv_append,
    write_coverage_report,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
TRACE_DNS_2 = str(REPO_ROOT / "contrib" / "nemesys" / "data" / "deduped-orig" / "dns_ictf2010_deduped-2.pcap")


class TestEvalReporting:
    def test_csv_append_writes_header_once(self, tmp_path):
        out_dir = str(tmp_path / "nested")
        path1 = csv_append(out_dir, "metrics", ["a", "b"], [[1, 2]])
        path2 = csv_append(out_dir, "metrics", ["a", "b"], [[3, 4]])
        assert path1 == path2

        with open(path1, newline="", encoding="utf-8") as fh:
            rows = list(csv.reader(fh))
        assert rows == [["a", "b"], ["1", "2"], ["3", "4"]]

    def test_field_type_report_workbook_and_coverage_on_dns_trace(self, tmp_path):
        specimens = SpecimenLoader(TRACE_DNS_2, layer=TRANSPORT_LAYER)
        messages = list(specimens.message_pool.keys())
        flows = Flows(messages)
        result = run_fieldhunter_inference(messages, flows, relaxed=True)
        comparator = MessageComparator(specimens, layer=TRANSPORT_LAYER, failOnUndissectable=False)

        try:
            wb = FieldTypeReport.new_workbook()
            for infields in result.sorted_inferred_types:
                report = FieldTypeReport(infields, comparator, result.segmented_messages)
                report.add_xl_worksheet(wb, FieldTypeReport.OV_TITLE)

            saved_path = FieldTypeReport.save_workbook(wb, "dns_test", report_folder=str(tmp_path))
            assert Path(saved_path).is_file()

            loaded = load_workbook(saved_path)
            assert FieldTypeReport.OV_TITLE in loaded.sheetnames
            for infields in result.sorted_inferred_types:
                assert infields.type_label in loaded.sheetnames
            ov_rows = list(loaded[FieldTypeReport.OV_TITLE].iter_rows(values_only=True))
            assert list(ov_rows[0]) == FieldTypeReport.OVERVIEW_HEADERS
            assert len(ov_rows) == 1 + len(result.sorted_inferred_types)

            tp_bytes, payload_bytes, coverage = calculate_coverage(result.segmented_messages, comparator)
            assert payload_bytes > 0
            assert 0.0 <= coverage <= 1.0
            cov_csv = write_coverage_report(str(tmp_path), "dns_test", tp_bytes, payload_bytes, coverage)
            assert Path(cov_csv).is_file()

            gt = GroundTruth(comparator)
            entropies = gt.type_and_len_entropies()
            assert any(row[0] == "dns.flags" and row[2] == 2 for row in entropies)
        finally:
            ParsedMessage.closetshark()
