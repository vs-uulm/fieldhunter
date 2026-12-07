"""
Evaluation reporting, ground-truth mappings, Excel field-type workbooks, and coverage helpers.
"""
from __future__ import annotations

import csv
import logging
import os
from collections import Counter
from itertools import chain
from os.path import exists, join
from time import strftime
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy
from openpyxl import Workbook, utils
from openpyxl.worksheet.worksheet import Worksheet
from pyitlib import discrete_random_variable as drv
from tabulate import tabulate

from nemere.core import reportFolder as DEFAULT_REPORT_FOLDER
from nemere.core.message import AbstractMessage
from nemere.inference.segments import MessageSegment, TypedSegment
from nemere.validation.dissectorMatcher import MessageComparator

from fieldhunter.inference.fieldtypes import (
    Accumulator,
    FieldType,
    HostID,
    MSGlen,
    MSGtype,
    SessionID,
    TransID,
)
from fieldhunter.utils.base import ints_from_ngrams


def csv_append(
    report_folder: str,
    file_name: str,
    header: Sequence[str],
    rows: Iterable[Iterable[Any]],
) -> str:
    """
    Append rows to ``<report_folder>/<file_name>.csv``, writing ``header`` if the file does not exist yet.

    :param report_folder: Target directory (created if missing).
    :param file_name: CSV filename stem (without ``.csv``).
    :param header: Column header sequence.
    :param rows: Iterable of row iterables.
    :return: Full path to the written CSV file.
    """
    os.makedirs(report_folder, exist_ok=True)
    csv_path = join(report_folder, f"{file_name}.csv")
    write_header = not exists(csv_path)

    print(f"Write statistics to {csv_path}...")
    with open(csv_path, "a", newline="", encoding="utf-8") as csvfile:
        statistics_csv = csv.writer(csvfile)
        if write_header:
            statistics_csv.writerow(header)
        statistics_csv.writerows(rows)
    return csv_path


class FieldTypeReport:
    """Generate per-field-type overlap tables and Excel workbooks against tshark ground truth."""

    HEADERS = [
        "hexbytes",
        "segment offset",
        "segment end",
        "overlap ratio",
        "overlap index",
        "overlap offset",
        "overlap end",
        "overlap value",
        "message date",
        "message type",
        "field name",
        "field type",
        "TP/FP",
        "isVisible",
    ]
    # (column isVisible could also be called: "not hidden by other type")

    OVERVIEW_HEADERS = ["field type", "FN", "FP", "TP", "P", "R"]
    OV_TITLE = "Overview"

    def __init__(
        self,
        fieldtype: FieldType,
        comparator: MessageComparator,
        segmented_messages: Optional[Dict[AbstractMessage, List[MessageSegment]]] = None,
    ) -> None:
        """
        :param fieldtype: Field type object to generate a report for.
        :param comparator: NEMERE ``MessageComparator`` to look up true fields overlapping our inference.
        :param segmented_messages: Optional dict of segmented messages to check whether another field type got
            precedence for single inference instances. See :data:`fieldhunter.inference.fieldtypes.PRECEDENCE`
            and :func:`fieldhunter.inference.common.segmented_messages_and_symbols`.
        """
        self._fieldtype = fieldtype
        self._comparator = comparator
        self._segmented_messages = segmented_messages

    def lookup_overlap(self) -> List[List[Any]]:
        """
        Lookup the overlap with ground truth for all segments inferred for the given FieldHunter field type.

        :return: Table (list of lists) of statistics for each inferred segment according to :attr:`HEADERS`.
        """
        tab_data: List[List[Any]] = []
        visible_segments = (
            set(chain.from_iterable(self._segmented_messages.values()))
            if self._segmented_messages is not None
            else None
        )

        for seg in (seg for msg_segs in self._fieldtype.segments for seg in msg_segs if msg_segs):
            # field: from ground truth; seg(ment): inferred; overlap: intersection of field and segment
            overlap_ratio, overlap_index, overlap_offset, overlap_end = self._comparator.field_overlap(seg)
            message_type, field_name, field_type = self._comparator.lookup_field(seg)
            overlap_value = "'" + seg.message.data[overlap_offset:overlap_end].hex() + "'"

            # determine what is a TP (True) / FP (False) using GroundTruth
            tpfp = field_name in GroundTruth.FIELDTYPES[self.type_label]

            # check precedence of multiple overlapping inferred fields
            is_visible: Any = seg in visible_segments if visible_segments is not None else "n/a"

            tab_data.append(
                [
                    "'" + seg.bytes.hex() + "'",
                    seg.offset,
                    seg.next_offset,
                    overlap_ratio,
                    overlap_index,
                    overlap_offset,
                    overlap_end,
                    overlap_value,
                    seg.message.date,
                    message_type,
                    field_name,
                    field_type,
                    tpfp,
                    is_visible,
                ]
            )
        return tab_data

    @property
    def type_label(self) -> str:
        """The label for the field type this report is generated for."""
        assert self._fieldtype.type_label is not None
        return self._fieldtype.type_label

    def count_true_occurrences(self) -> int:
        counter = 0
        for field_name in GroundTruth.FIELDTYPES[self.type_label]:
            counter += len(self._comparator.lookup_values_for_field_name(field_name))
        return counter

    def add_xl_worksheet(self, workbook: Workbook, overview: Optional[str] = None) -> Workbook:
        """Add data as worksheet to an openpyxl workbook. Caller saves the workbook afterwards."""
        worksheet = workbook.create_sheet(self.type_label)
        worksheet.append(FieldTypeReport.HEADERS)
        for row in self.lookup_overlap():
            worksheet.append(row)
        quoted_sheet = utils.quote_sheetname(self.type_label)
        only_visible = f",{quoted_sheet}!N:N,TRUE()" if self._segmented_messages is not None else ""
        if overview is not None:
            try:
                ov_sheet: Worksheet = workbook[overview]
                current_row = ov_sheet.max_row + 1
                tp_coord = f"{utils.get_column_letter(4)}{current_row}"
                ov_sheet.append(
                    [
                        self.type_label,
                        f"={self.count_true_occurrences()} - {tp_coord}",  # FN
                        f"=COUNTIFS({quoted_sheet}!M:M,FALSE(){only_visible})",  # FP
                        f"=COUNTIFS({quoted_sheet}!M:M,TRUE(){only_visible})",  # TP
                        f"=D{current_row}/(D{current_row}+C{current_row})",  # P
                        f"=D{current_row}/(D{current_row}+B{current_row})",  # R
                    ]
                )
            except KeyError:
                logging.getLogger(__name__).info(
                    "Overview sheet with title %s not found. Not writing overview.", overview
                )
        return workbook

    @staticmethod
    def new_workbook() -> Workbook:
        """Prepare a new workbook to hold worksheets generated by :meth:`add_xl_worksheet`."""
        infield_workbook = Workbook()
        assert infield_workbook.active is not None
        infield_workbook.active.title = FieldTypeReport.OV_TITLE
        ov_sheet = infield_workbook[FieldTypeReport.OV_TITLE]
        ov_sheet.append(FieldTypeReport.OVERVIEW_HEADERS)
        return infield_workbook

    @staticmethod
    def save_workbook(
        infield_workbook: Workbook,
        pcap_stripped_name: str,
        report_folder: str = DEFAULT_REPORT_FOLDER,
    ) -> str:
        """
        Save the field-type Excel workbook to ``report_folder``.

        :param infield_workbook: Populated openpyxl workbook.
        :param pcap_stripped_name: Trace filename stem.
        :param report_folder: Target output directory (created if missing).
        :return: Path to the saved workbook file.
        """
        os.makedirs(report_folder, exist_ok=True)
        infield_filename = join(
            report_folder,
            f"FieldTypeReport_{pcap_stripped_name}_{strftime('%Y%m%d-%H%M%S')}.xlsx",
        )
        if not exists(infield_filename):
            print("Write field type report to", infield_filename)
            infield_workbook.save(infield_filename)
        else:
            print("Could not write", infield_filename, "- File exists")
            for worksheet in infield_workbook.worksheets:
                rows = list(worksheet.iter_rows(values_only=True))
                headers = rows[0] if rows else []
                cells = rows[1:] if len(rows) > 1 else []
                print(f"\nReport for {worksheet.title}:\n" + tabulate(cells, headers=headers))
        return infield_filename


class GroundTruth:
    """tshark dissector field names for sample protocols mapped from the FieldHunter field type class."""

    FIELDTYPES: Dict[str, List[str]] = {
        MSGlen.type_label: ["nbss.length"],
        MSGtype.type_label: [
            "dhcp.option.dhcp",
            "ntp.flags",
            "ntp.stratum",
            "dns.flags",
            "nbns.flags",
            "smb.cmd",
            "smb.flags",
        ],
        HostID.type_label: ["dhcp.ip.client", "dhcp.ip.your", "dhcp.ip.server", "dhcp.hw.mac_addr", "ntp.refid"],
        SessionID.type_label: ["dhcp.id", "smb.pid", "smb.uid", "smb.mid"],
        TransID.type_label: ["dns.id", "nbns.id"],
        Accumulator.type_label: [],
    }

    def __init__(self, comparator: MessageComparator, endianness: str = "big") -> None:
        self._comparator = comparator
        self._endianness = endianness

    def entropy_per_field(self, field_name: str) -> Tuple[int, float]:
        """Collect true field values and calculate their normalized entropy for the current trace."""
        field_values = [
            bytes.fromhex(hex_val) for hex_val in self._comparator.lookup_values_for_field_name(field_name)
        ]
        if len(field_values) > 0:
            field_lengths = Counter(len(bv) for bv in field_values)
            # should normally be a constant value for this kind of field
            most_common_len = field_lengths.most_common(1)[0][0]
            logging.getLogger(__name__).debug("Field lengths of %s: %r", field_name, field_lengths)
            entropy = (
                float(drv.entropy(ints_from_ngrams(field_values, self._endianness)) / (most_common_len * 8))
                if most_common_len > 0
                else numpy.nan
            )
        else:
            entropy = numpy.nan
        return len(field_values), entropy

    def type_and_len_entropies(self) -> List[List[Any]]:
        """
        Collect MSG-Type / MSG-Len true fields according to :attr:`GroundTruth.FIELDTYPES`
        to inspect normalized field entropies (cf. Max. Entropy Threshold analysis in FH, Sec. 4.4, Fig. 7).

        :return: List of ``[field_name, type_label, sample_count, entropy]`` rows.
        """
        entropy_list: List[List[Any]] = []
        for type_label in (MSGtype.type_label, MSGlen.type_label):
            for field_name in GroundTruth.FIELDTYPES[type_label]:
                entropy_list.append([field_name, type_label, *self.entropy_per_field(field_name)])
        return entropy_list


def calculate_coverage(
    segmented_messages: Dict[AbstractMessage, List[MessageSegment]],
    comparator: MessageComparator,
) -> Tuple[int, int, float]:
    """
    Compute true-positive byte coverage across all segmented messages
    (inspired by the Coverage metric in FH, Sec. 4.2, here measured as TP bytes over total payload bytes).

    :return: Tuple of ``(tp_byte_sum, payload_sum, coverage_ratio)``.
    """
    tp_byte_sum = sum(
        sum(
            len(seg)
            for seg in msg_segs
            if isinstance(seg, TypedSegment)
            and seg.fieldtype in GroundTruth.FIELDTYPES
            and comparator.lookup_field(seg)[1] in GroundTruth.FIELDTYPES[seg.fieldtype]
        )
        for msg_segs in segmented_messages.values()
    )
    payload_sum = sum(len(msg.data) for msg in segmented_messages.keys())
    coverage = tp_byte_sum / payload_sum if payload_sum > 0 else 0.0
    return tp_byte_sum, payload_sum, coverage


def write_coverage_report(
    report_folder: str,
    trace_name: str,
    tp_byte_sum: int,
    payload_sum: int,
    coverage: float,
) -> str:
    """Append coverage metrics to ``<report_folder>/fh-coverage.csv``."""
    return csv_append(
        report_folder,
        "fh-coverage",
        ["trace", "tp_bytes", "payload_bytes", "coverage"],
        [[trace_name, tp_byte_sum, payload_sum, coverage]],
    )
