#!/usr/bin/env python3
"""
Statistics about a given PCAP trace that impact FieldHunter inference.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from os.path import isfile, join
from typing import Optional, Sequence

import matplotlib.pyplot as plt
import numpy
from pyitlib import discrete_random_variable as drv
from tabulate import tabulate

from nemere.core.cli import (
    add_interactive_argument,
    add_output_dir_argument,
    add_pcap_argument,
)
from nemere.core.evaluationHelpers import StartupFilecheck
from nemere.core.loader import SpecimenLoader
from nemere.core.pcapImporter import TRANSPORT_LAYER
from nemere.validation.dissectorMatcher import MessageComparator
from nemere.validation.parsedMessage import ParsedMessage

from fieldhunter.utils.base import (
    Flows,
    extract_ip_bytes,
    ints_from_ngrams,
    pyit_ngram_entropy,
)
from fieldhunter.utils.eval import GroundTruth, csv_append


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Statistics about the given PCAP trace that have impact on FieldHunter inference."
    )
    add_pcap_argument(parser)
    add_interactive_argument(
        parser,
        help_text="Open IPython prompt after finishing the analysis.",
    )
    add_output_dir_argument(
        parser,
        help_text="Optional output directory for CSVs and entropy plot PDF (default: reports/<trace>).",
    )
    parser.add_argument("-d", "--debug", action="store_true", help="Enable verbose debug output.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not isfile(args.pcapfilename):
        print(f"File not found: {args.pcapfilename}", file=sys.stderr)
        return 1

    log_level = logging.DEBUG if args.debug else logging.INFO
    logging.basicConfig(level=log_level)
    logging.getLogger().setLevel(log_level)

    if args.output_dir is not None:
        os.makedirs(args.output_dir, exist_ok=True)
    filechecker = StartupFilecheck(args.pcapfilename, reportFullPath=args.output_dir)
    output_dir = filechecker.report_full_path

    # FH always requires the protocol to be inside TCP/UDP over IP (FH, Section 6.6)
    specimens = SpecimenLoader(args.pcapfilename, layer=TRANSPORT_LAYER)
    messages = list(specimens.message_pool.keys())
    comparator = MessageComparator(
        specimens,
        layer=TRANSPORT_LAYER,
        failOnUndissectable=False,
        debug=args.debug,
    )

    # Relevant for MSG-Type: flow and query-response matching statistics
    flows = Flows(messages)
    print("Conversations:\n")
    print(tabulate(flows.conversations().keys()))
    mqr = flows.match_query_response()
    coverage_pct = (len(mqr) * 200) / len(messages) if len(messages) > 0 else 0.0
    print("\nNumber of matching queries and responses:", len(mqr), "in", len(flows.flows), "flows")
    print("Found in", len(messages), f"messages. Coverage: {coverage_pct:.1f}%")
    flow_header = ["trace", "matching", "conversations", "flows", "messages", "coverage"]
    # Amount/percentage of messages in the trace that are of "singular flows", i.e., a single message without either
    # a matching request or reply, is calculated by (100% - coverage).
    csv_append(
        output_dir,
        "flows",
        flow_header,
        [[
            filechecker.pcapstrippedname,
            len(mqr),
            len(flows.conversations()),
            len(flows.flows),
            len(messages),
            coverage_pct,
        ]],
    )
    # TODO
    #   discern types: broadcasts, c2s/s2c without matching flow

    # Entropy filter threshold rationale: entropy statistics for ground truth fields.
    # Since the entropy_thresh used in MSGtype/MSGlen (NonConstantNonRandomEntropyFieldType) is not given in FH,
    # we use our traces to back our chosen value.
    gt = GroundTruth(comparator)
    gt_type_and_length_entropies = gt.type_and_len_entropies()
    entropy_header = ["trace", "field name", "type label", "sample count", "entropy"]
    csv_append(
        output_dir,
        "typeAndLengthEntropies",
        entropy_header,
        (
            [filechecker.pcapstrippedname, *row]
            for row in gt_type_and_length_entropies
            if not numpy.isnan(row[-1])
        ),
    )

    # Relevant for MSG-Len
    # TODO length of messages, something like:
    #         keyfunc = lambda m: len(m.data)
    #         msg_by_len = {k: list(v) for k, v in groupby(sorted(direction, key=keyfunc), keyfunc)}

    # Entropy plots: relevant for MSG-Type and Trans-ID
    c2s, s2c = flows.split_directions()
    c2s_entropy = pyit_ngram_entropy(c2s, 1)
    s2c_entropy = pyit_ngram_entropy(s2c, 1)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6, 6))
    for ax, entropy in ((ax1, c2s_entropy), (ax2, s2c_entropy)):
        if len(entropy) > 0:
            ax.stem(entropy)
        else:
            ax.text(1, 0.5, "no entries")
            ax.set_xlim(0, 32)
        ax.set_ylim(0.0, 1.0)
        ax.grid(which="major", axis="y")
        ax.set_xlabel("byte offset")
        ax.set_ylabel("normalized entropy")
    fig.suptitle("Entropies per byte offset", fontsize="x-large")
    ax1.set_title("Client to Server Collection")
    ax2.set_title("Server to Client Collection")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(join(output_dir, f"{filechecker.pcapstrippedname}.pdf"))
    if not args.interactive:
        plt.close(fig)

    # DHCP "Transaction ID" that is a FH Session-ID
    if "dhcp" in specimens.pcap_file_name.lower():
        sess_id_tuples = []
        for msg in messages:
            parsed = comparator.parsed_messages.get(specimens.message_pool[msg])
            if parsed is None:
                continue
            dhcp_ids = parsed.get_values_by_name("dhcp.id")
            if dhcp_ids and msg.source and msg.destination:
                sess_id_tuples.append((dhcp_ids[0], msg.source, msg.destination))
        sess_id_tuples.sort(key=lambda x: x[0])
        if sess_id_tuples:
            participants_tuples = [(a, *sorted([b, c])) for a, b, c in sess_id_tuples]
            field_to_value = [
                (
                    ints_from_ngrams([bytes.fromhex(a)])[0],
                    ints_from_ngrams([extract_ip_bytes(b) + extract_ip_bytes(c)])[0],
                )
                for a, b, c in participants_tuples
            ]
            ng_sc = numpy.array(list(zip(*field_to_value)))
            joint_ent = float(drv.entropy_joint(ng_sc))
            print(float(drv.information_mutual(ng_sc[0], ng_sc[1]) / joint_ent) if joint_ent != 0 else numpy.nan)
            # 0.5073953157493724
            # For dhcp_SMIA2011101X_deduped-1000.pcap this is just about .5 which is quite surprising.

            ignore_list = {"0.0.0.0", "255.255.255.255"}
            filtered_field_to_value = [
                (
                    ints_from_ngrams([bytes.fromhex(a)])[0],
                    ints_from_ngrams([extract_ip_bytes(b) + extract_ip_bytes(c)])[0],
                )
                for a, b, c in participants_tuples
                if b not in ignore_list and c not in ignore_list and a != "00000000"
            ]
            if filtered_field_to_value:
                ng_sc_filtered = numpy.array(list(zip(*filtered_field_to_value)))
                joint_ent_filtered = float(drv.entropy_joint(ng_sc_filtered))
                print(
                    float(drv.information_mutual(ng_sc_filtered[0], ng_sc_filtered[1]) / joint_ent_filtered)
                    if joint_ent_filtered != 0
                    else numpy.nan
                )
                # 0.566225418688138
                # Ignoring some trivial cases raises the correlation only marginally.

    filechecker.write_report_metadata()
    ParsedMessage.closetshark()

    if args.interactive:
        import IPython

        print()
        IPython.embed()
        plt.close("all")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
