"""
Common handling of inference intermediates, consolidation, and orchestration.
"""
from __future__ import annotations

from dataclasses import dataclass
from time import time
from typing import Dict, Iterable, List, Sequence, Tuple

from nemere.core.message import AbstractMessage, L4NetworkMessage
from nemere.core.symbol import Symbol
from nemere.inference.analyzers import Value
from nemere.inference.formatRefinement import is_overlapping
from nemere.inference.segmentHandler import symbols_from_segments
from nemere.inference.segments import MessageSegment

from fieldhunter.inference import fieldtypes, fieldtypesRelaxed
from fieldhunter.inference.fieldtypes import FieldType
from fieldhunter.utils.base import Flows


@dataclass
class FieldHunterResult:
    """Container for per-type FieldHunter inferences, consolidated segments, symbols, and runtime."""

    msgtype_fields: FieldType
    msglen_fields: FieldType
    hostid_fields: FieldType
    sessionid_fields: FieldType
    transid_fields: FieldType
    accumulator_fields: FieldType
    sorted_inferred_types: List[FieldType]
    segmented_messages: Dict[AbstractMessage, List[MessageSegment]]
    symbols: List[Symbol]
    inference_duration: float


def segmented_messages_and_symbols(
    typed_fields: Iterable[FieldType],
    messages: Sequence[AbstractMessage],
) -> Tuple[Dict[AbstractMessage, List[MessageSegment]], List[Symbol]]:
    """
    Consolidate the inferred fields into segmented messages and additionally into symbols.

    Note: FH, Sec. 3.2 allows a field to carry multiple labels and FH, Sec. 3.3 summarizes
    fields per direction while skipping unlabeled bytes; this helper resolves overlaps into
    single-label non-overlapping segments in ``PRECEDENCE`` order for NEMERE evaluation.

    >>> from tabulate import tabulate
    >>> from nemere.core.message import L4NetworkMessage
    >>> from nemere.visualization.simplePrint import SegmentPrinter
    >>> from fieldhunter.inference.common import segmented_messages_and_symbols
    >>> from fieldhunter.inference.fieldtypes import FieldType
    >>> import logging
    >>> logging.getLogger().setLevel(30)
    >>>
    >>> message_list = [
    ...    L4NetworkMessage(b"QQQ456789"), L4NetworkMessage(b"RRR567890"), L4NetworkMessage(b"QQQ7890AB"),
    ...    L4NetworkMessage(b"RRR567890"), L4NetworkMessage(b"QQQ123456789"), L4NetworkMessage(b"RRR890A"),
    ...    L4NetworkMessage(b"QQQ6789"), L4NetworkMessage(b"RRR890ABCDEFGH")
    ... ]
    >>>
    >>> # Normally performed by a subclass of FieldType internally; here constructed for testing.
    >>> segments_a = FieldType._pos_len_to_segments(message_list, [(0, 3), (5, 2)])
    >>> del segments_a[5][1]; del segments_a[3]; del segments_a[1][1]; del segments_a[0][0]
    >>> segments_b = FieldType._pos_len_to_segments(message_list, [(2, 2), (5, 4)])
    >>> ft_a = FieldType()
    >>> ft_a._segments = segments_a
    >>> ft_b = FieldType()
    >>> ft_b._segments = segments_b
    >>>
    >>> sm, sym = segmented_messages_and_symbols([ft_a, ft_b], message_list)
    >>> sp = SegmentPrinter(sm.values())  # doctest: +SKIP
    >>> sp.to_console()  # doctest: +SKIP
    >>> print(tabulate(sm.values()))
    ---------------------------------------------------------------  -------------------------------------------------------------------
    MessageSegment 2 bytes at (2, 4): 5134 | values: (81, 52)        MessageSegment 2 bytes at (5, 7): 3637 | values: (54, 55)
    MessageSegment 3 bytes at (0, 3): 525252 | values: (82, 82, 82)  MessageSegment 4 bytes at (5, 9): 37383930 | values: (55, 56, 57...
    MessageSegment 3 bytes at (0, 3): 515151 | values: (81, 81, 81)  MessageSegment 2 bytes at (5, 7): 3930 | values: (57, 48)
    MessageSegment 2 bytes at (2, 4): 5235 | values: (82, 53)        MessageSegment 4 bytes at (5, 9): 37383930 | values: (55, 56, 57...
    MessageSegment 3 bytes at (0, 3): 515151 | values: (81, 81, 81)  MessageSegment 2 bytes at (5, 7): 3334 | values: (51, 52)
    MessageSegment 3 bytes at (0, 3): 525252 | values: (82, 82, 82)
    MessageSegment 3 bytes at (0, 3): 515151 | values: (81, 81, 81)  MessageSegment 2 bytes at (5, 7): 3839 | values: (56, 57)
    MessageSegment 3 bytes at (0, 3): 525252 | values: (82, 82, 82)  MessageSegment 2 bytes at (5, 7): 3041 | values: (48, 65)
    ---------------------------------------------------------------  -------------------------------------------------------------------
    >>> for s in sym:
    ...     print(s.str_data())  # doctest: +NORMALIZE_WHITESPACE
    Field | Field | Field | Field | Field
    ----- | ----- | ----- | ----- | -----
    'QQ'  | 'Q4'  | '5'   | '67'  | '89'
    ----- | ----- | ----- | ----- | -----
    Field | Field | Field
    ----- | ----- | ------
    'RRR' | '56'  | '7890'
    ----- | ----- | ------
    Field | Field | Field | Field
    ----- | ----- | ----- | -----
    'QQQ' | '78'  | '90'  | 'AB'
    ----- | ----- | ----- | -----
    Field | Field | Field | Field
    ----- | ----- | ----- | ------
    'RR'  | 'R5'  | '6'   | '7890'
    ----- | ----- | ----- | ------
    Field | Field | Field | Field
    ----- | ----- | ----- | -------
    'QQQ' | '12'  | '34'  | '56789'
    ----- | ----- | ----- | -------
    Field | Field
    ----- | ------
    'RRR' | '890A'
    ----- | ------
    Field | Field | Field
    ----- | ----- | -----
    'QQQ' | '67'  | '89'
    ----- | ----- | -----
    Field | Field | Field | Field
    ----- | ----- | ----- | ---------
    'RRR' | '89'  | '0A'  | 'BCDEFGH'
    ----- | ----- | ----- | ---------

    :param typed_fields: Inferred fields of different types in order of their precedence
        (field types with smaller index suppress overlapping subsequent ones).
    :param messages: Messages to expect inference for.
    :return: Tuple of ``(segmented_messages, symbols)`` where ``segmented_messages`` maps each message to its
        non-overlapping sorted segment list and ``symbols`` are ``nemere.core.symbol.Symbol`` objects.
    """
    # combine inferred fields per message to facilitate validation
    typed_sequences = [
        {segs[0].message: segs for segs in fields.segments if len(segs) > 0}
        for fields in typed_fields
    ]

    segmented_messages: Dict[AbstractMessage, List[MessageSegment]] = {}
    for msg in messages:
        seg_msg: List[MessageSegment] = []
        # in order of PRECEDENCE!
        for typed_messages in typed_sequences:
            if msg in typed_messages:
                for cand in typed_messages[msg]:
                    if any(is_overlapping(cand, seg) for seg in seg_msg):
                        continue
                    seg_msg.append(cand)
        # symbols_from_segments fixes gaps, but cannot know anything about the message in an empty list,
        # so we add a dummy segment for these cases here.
        segmented_messages[msg] = (
            sorted(seg_msg, key=lambda s: s.offset)
            if len(seg_msg) > 0
            else [MessageSegment(Value(msg), 0, len(msg.data))]
        )

    symbols = symbols_from_segments(segmented_messages.values())
    return segmented_messages, symbols


def run_fieldhunter_inference(
    messages: Sequence[L4NetworkMessage],
    flows: Flows,
    *,
    relaxed: bool = False,
) -> FieldHunterResult:
    """
    Run all six FieldHunter field-type heuristics (MSG-Type, MSG-Len, Host-ID, Session-ID,
    Trans-ID, Accumulator) and consolidate the results according to ``PRECEDENCE``.

    :param messages: L4 application payload messages.
    :param flows: Flow grouping constructed from ``messages``.
    :param relaxed: If True, use the relaxed heuristics from :mod:`fieldhunter.inference.fieldtypesRelaxed`.
    :return: :class:`FieldHunterResult` holding per-type results, consolidated segments, symbols, and runtime.
    """
    ft_mod = fieldtypesRelaxed if relaxed else fieldtypes

    inference_start = time()

    # MSG-Type (FH, Section 3.2.1)
    print("Inferring", ft_mod.MSGtype.type_label)
    msgtype_fields = ft_mod.MSGtype(flows)

    # MSG-Len (FH, Section 3.2.2)
    print("Inferring", ft_mod.MSGlen.type_label)
    msglen_fields = ft_mod.MSGlen(flows)

    # Host-ID (FH, Section 3.2.3)
    print("Inferring", ft_mod.HostID.type_label)
    hostid_fields = ft_mod.HostID(messages)

    # Session-ID (FH, Section 3.2.4)
    print("Inferring", ft_mod.SessionID.type_label)
    sessionid_fields = ft_mod.SessionID(messages)

    # Trans-ID (FH, Section 3.2.5)
    print("Inferring", ft_mod.TransID.type_label)
    transid_fields = ft_mod.TransID(flows)

    # Accumulators (FH, Section 3.2.6)
    print("Inferring", ft_mod.Accumulator.type_label)
    accumulator_fields = ft_mod.Accumulator(flows)

    # Sort in order of PRECEDENCE!
    sorted_inferred_types = sorted(
        (msglen_fields, msgtype_fields, hostid_fields, sessionid_fields, transid_fields, accumulator_fields),
        key=lambda field_type: ft_mod.PRECEDENCE[field_type.type_label],
    )
    segmented_messages, symbols = segmented_messages_and_symbols(sorted_inferred_types, messages)
    inference_duration = time() - inference_start

    return FieldHunterResult(
        msgtype_fields=msgtype_fields,
        msglen_fields=msglen_fields,
        hostid_fields=hostid_fields,
        sessionid_fields=sessionid_fields,
        transid_fields=transid_fields,
        accumulator_fields=accumulator_fields,
        sorted_inferred_types=sorted_inferred_types,
        segmented_messages=segmented_messages,
        symbols=symbols,
        inference_duration=inference_duration,
    )
