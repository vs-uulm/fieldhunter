"""Shared CLI parser and runner helpers for FieldHunter evaluation scripts."""
from __future__ import annotations

import argparse
import logging
import os
import sys
from os.path import isfile

from tabulate import tabulate

from nemere.core.cli import (
    add_interactive_argument,
    add_output_dir_argument,
    add_pcap_argument,
)
from nemere.core.evaluationHelpers import StartupFilecheck
from nemere.core.loader import SpecimenLoader
from nemere.core.pcapImporter import TRANSPORT_LAYER
from nemere.core.reportWriter import write_and_print_fms_report
from nemere.inference.segmentHandler import segments_from_symbols
from nemere.validation.dissectorMatcher import MessageComparator
from nemere.validation.parsedMessage import ParsedMessage

from fieldhunter.inference.common import run_fieldhunter_inference
from fieldhunter.utils.base import Flows
from fieldhunter.utils.eval import FieldTypeReport, calculate_coverage, write_coverage_report


def build_fieldhunter_parser(description: str) -> argparse.ArgumentParser:
    """Build standard CLI argument parser for FieldHunter evaluation scripts."""
    parser = argparse.ArgumentParser(description=description)
    add_pcap_argument(parser)
    add_interactive_argument(
        parser,
        help_text="Open IPython prompt after finishing the analysis.",
    )
    add_output_dir_argument(
        parser,
        help_text="Optional output directory for reports (default: reports/<trace>).",
    )
    parser.add_argument("-d", "--debug", action="store_true", help="Enable verbose debug output.")
    # Layer selection options are intentionally omitted: FH requires TCP/UDP over IP (FH, Section 6.6).
    return parser


def run_fieldhunter_cli(
    args: argparse.Namespace,
    *,
    relaxed: bool,
    inference_title: str,
) -> int:
    """Execute FieldHunter inference, FMS/FTR/coverage reporting, and optional interactive shell."""
    if not isfile(args.pcapfilename):
        print(f"File not found: {args.pcapfilename}", file=sys.stderr)
        return 1

    log_level = logging.DEBUG if args.debug else logging.INFO
    logging.basicConfig(level=log_level)
    logging.getLogger().setLevel(log_level)

    if args.output_dir is not None:
        os.makedirs(args.output_dir, exist_ok=True)
    filechecker = StartupFilecheck(args.pcapfilename, reportFullPath=args.output_dir)

    # FH requires TCP/UDP over IP (FH, Section 6.6) -> TRANSPORT_LAYER (4)
    specimens = SpecimenLoader(args.pcapfilename, layer=TRANSPORT_LAYER)
    messages = list(specimens.message_pool.keys())
    flows = Flows(messages)

    print("Hunting fields in", filechecker.pcapstrippedname)
    result = run_fieldhunter_inference(messages, flows, relaxed=relaxed)

    # Statistics for all inferred field types
    print(
        tabulate(
            [
                (
                    infield.type_label,
                    sum(1 for msg_segs in infield.segments if len(msg_segs) > 0),
                    max((len(msg_segs) for msg_segs in infield.segments), default=0),
                )
                for infield in result.sorted_inferred_types
            ],
            headers=["typelabel", "messages", "max inferred per msg"],
        )
    )

    nontrivial_symbols = [sym for sym in result.symbols if len(sym.fields) > 1]
    comparator = MessageComparator(
        specimens,
        layer=TRANSPORT_LAYER,
        failOnUndissectable=False,
        debug=args.debug,
    )
    print("Dissection complete.")
    comparator.pprint_interleaved(nontrivial_symbols)
    print(f"\n   + {len(result.symbols) - len(nontrivial_symbols)} messages without any inferred fields.")

    run_dir = filechecker.report_with_timestamp(inference_title)

    # Calculate FMS per message and write nemere-standard FMS reports
    print("Calculate FMS...")
    gap_filled_segments = segments_from_symbols(result.symbols)
    write_and_print_fms_report(
        comparator,
        gap_filled_segments,
        result.inference_duration,
        inference_title,
        run_dir,
    )

    # FTR validation: calculate TP/FP/FN ==> P/R per protocol and per type
    infield_workbook = FieldTypeReport.new_workbook()
    for infields in result.sorted_inferred_types:
        infield_report = FieldTypeReport(infields, comparator, result.segmented_messages)
        infield_report.add_xl_worksheet(infield_workbook, FieldTypeReport.OV_TITLE)
    FieldTypeReport.save_workbook(infield_workbook, filechecker.pcapstrippedname, report_folder=run_dir)

    # Coverage metric
    tp_byte_sum, payload_sum, coverage = calculate_coverage(result.segmented_messages, comparator)
    print(f"Coverage (ratio of TP bytes): {coverage:.5f}")
    write_coverage_report(run_dir, filechecker.pcapstrippedname, tp_byte_sum, payload_sum, coverage)

    filechecker.write_report_metadata(scriptRuntime=result.inference_duration)
    ParsedMessage.closetshark()

    if args.interactive:
        import IPython

        msglen_fields = result.msglen_fields  # noqa: F841 - exposed in interactive session
        msgtype_fields = result.msgtype_fields  # noqa: F841
        hostid_fields = result.hostid_fields  # noqa: F841
        sessionid_fields = result.sessionid_fields  # noqa: F841
        transid_fields = result.transid_fields  # noqa: F841
        accumulator_fields = result.accumulator_fields  # noqa: F841
        segmented_messages = result.segmented_messages  # noqa: F841
        symbols = result.symbols  # noqa: F841
        print(
            "\nThe inference of individual field types can be found in:\n"
            "    msglen_fields, msgtype_fields, hostid_fields, sessionid_fields, "
            "transid_fields, accumulator_fields\n\n"
            "A combination per message is in:\n"
            "    segmented_messages, symbols\n"
        )
        IPython.embed()

    return 0
