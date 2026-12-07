"""
Infer message field types according to the FieldHunter paper Section 3.2
with relaxed thresholds and assumptions.

Reference: Bermudez et al. (2016), "Towards automatic protocol field inference",
Computer Communications 84, pp. 40-51 (referred to as FH).
"""
from __future__ import annotations

import logging
from abc import ABC
from collections import Counter
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy

from nemere.core.message import AbstractMessage, L4NetworkMessage

from fieldhunter.inference import fieldtypes
from fieldhunter.inference.fieldtypes import Accumulator, NonConstantNonRandomEntropyFieldType
from fieldhunter.utils.base import FlowKey, Flows, ints_from_ngrams


class MSGtype(fieldtypes.MSGtype):
    """
    Relaxed version of message type (MSG-Type) inference (FH, Section 3.2.1, Fig. 3 left).

    See :class:`fieldhunter.inference.fieldtypes.MSGtype`.
    """

    causality_thresh: float = 0.7
    """
    FH, Sec. 3.2.1 uses 0.8, which leaves no candidates for our NTP traces;
    0.7 still lies within the high-scoring Min. Correlation band in FH, Sec. 4.4, Fig. 7.
    Reduces TP and FP for SMB 100.
    """


class MSGlen(fieldtypes.MSGlen):
    """
    Relaxed version of message length (MSG-Len) inference (FH, Section 3.2.2, Fig. 3 center).

    See :class:`fieldhunter.inference.fieldtypes.MSGlen`.
    """

    def __init__(self, flows: Flows) -> None:
        super(NonConstantNonRandomEntropyFieldType, self).__init__()

        # The FH paper wants to handle each direction separately (FH, Sec. 3.2.2, Fig. 3 center),
        # which is pointless for MSG-Len, so we place all messages in one Direction object.
        self._msg_direction = [type(self).Direction(flows.messages)]
        # TODO It might rather be useful to separate message types (distinct formats) in this manner.
        #   However, this requires combination with some message type classification approach. => Future Work.

    class Direction(fieldtypes.MSGlen.Direction):
        @staticmethod
        def _candidate_is_acceptable(
            solution_acceptable: Dict[Tuple[AbstractMessage, AbstractMessage], bool],
            x_array: numpy.ndarray,
        ) -> bool:
            """
            FH (Sec. 3.2.2, last paragraph) does not require that either the values in X[0]/a or X[1]/b are equal
            for all X in Xes.
            Thus, different values are accepted, although a message length typically is calculated using the same
            multiplicator X[0], even if the offset X[1] may change, so X[0] must be a scalar value.

            Otherwise we end up with lots of FPs. Examples:
                * In SMB, the 'Msg. Len. Model Parameters' (a, b) == [1., 4.]
                  of the 4-gram at offset 0, 4 is nbss.length, i.e., a TP!
                  Offsets 16 and 22 are FP, but with diverging A and B vectors.
                * Another example: In DNS, the beginning of the queried name is a FP
                  (probably due to DNS' subdomain numbered separator scheme).

            Thus, we require that X[0] is the same constant value throughout the checked solutions.
            (We use the majority criterion via ``MSGlen.len_hypo_thresh`` to account for random error,
            as FH does.)

            >>> import numpy
            >>> from fieldhunter.inference.fieldtypesRelaxed import MSGlen
            >>> ok = {(0, 1): True, (0, 2): True}
            >>> MSGlen.Direction._candidate_is_acceptable(ok, numpy.array([[1.0, 4.0], [1.0, 4.0]]))
            True
            >>> MSGlen.Direction._candidate_is_acceptable(ok, numpy.array([[1.0, 4.0], [2.0, 4.0]]))
            False

            :param solution_acceptable: Dict of which solution is acceptable for which combination of messages.
            :param x_array: Array of linear solution vectors ``(a, b)``.
            :return: Whether the given candidate is acceptable.
            """
            if not solution_acceptable or x_array.size == 0:
                return False
            accept_count = Counter(solution_acceptable.values())
            mostly_acceptable = bool(accept_count[True] / len(solution_acceptable) > MSGlen.len_hypo_thresh)
            constant_multiplicator = bool(numpy.all(numpy.round(x_array[0, 0], 8) == numpy.round(x_array[1:, 0], 8)))
            logging.getLogger(__name__).debug(
                "Candidate mostly_acceptable=%s and constant_multiplicator=%s.",
                mostly_acceptable,
                constant_multiplicator,
            )
            return mostly_acceptable and constant_multiplicator


class CategoricalCorrelatedField(fieldtypes.CategoricalCorrelatedField, ABC):
    """
    Abstract class for inferring field types using categorical correlation of n-gram values with external values, e.g.,
    environmental information like addresses from encapsulation.

    Enhancement of :class:`fieldhunter.inference.fieldtypes.CategoricalCorrelatedField` to iteratively check
    n-grams from size four down to smaller sizes.
    """

    @classmethod
    def correlate(cls, messages: Sequence[L4NetworkMessage], n_max: int = 4, n_min: int = 1) -> List[float]:
        """
        Generate n-grams with n from large to small at the same offsets for each message and correlate each n-gram
        using categorical correlation.

        See :meth:`fieldhunter.inference.fieldtypes.CategoricalCorrelatedField.correlate` and :class:`HostID`.

        >>> from nemere.core.message import L4NetworkMessage
        >>> from fieldhunter.inference.fieldtypesRelaxed import HostID
        >>> msgs = [
        ...     L4NetworkMessage(b"\\x00\\x0a\\x01\\x01\\x01", source="10.1.1.1", destination="10.1.1.254"),
        ...     L4NetworkMessage(b"\\x00\\x0a\\x01\\x01\\x02", source="10.1.1.2", destination="10.1.1.254"),
        ...     L4NetworkMessage(b"\\x00\\x0a\\x01\\x01\\x03", source="10.1.1.3", destination="10.1.1.254"),
        ... ]
        >>> HostID.correlate(msgs)
        [0.0, 1.0, 1.0, 1.0, 1.0]

        :param messages: Messages to generate n-grams to correlate to.
        :param n_max: Maximum n to correlate (decrease from large to small).
        :param n_min: Minimum n to correlate.
        :return: Correlation values for each offset of n-grams generated from the messages.
        """
        if not messages:
            return []
        categorical_correlation: Optional[List[float]] = None
        for n in range(n_max, n_min - 1, -1):
            # one correlation value for each n-gram starting at the offset
            corr_at_offset = super().correlate(messages, n)
            if not corr_at_offset:
                continue
            if categorical_correlation is None:  # initial fill
                categorical_correlation = [-1.0] * (len(corr_at_offset) + n - 1)
            if len(corr_at_offset) + n - 1 != len(categorical_correlation):  # validity check
                raise RuntimeError("Too few values to correlate.")
            for offset, corr in enumerate(corr_at_offset):  # iterate all n-gram offsets
                for n_off in range(offset, offset + n):  # check/set the correlation for ALL bytes of this n-gram
                    if categorical_correlation[n_off] < corr:
                        categorical_correlation[n_off] = corr
            cor_repr = [round(cc, 3) for cc in categorical_correlation]
            logging.getLogger(__name__).debug("Correlation of %d-ngrams: %s", n, cor_repr)
        return categorical_correlation if categorical_correlation is not None else []

    @classmethod
    def _combine_ngrams_to_values(
        cls,
        ngrams: Iterable[bytes],
        values: Sequence[Union[int, float]],
    ) -> numpy.ndarray:
        r"""
        The correlation is perfect if null values are omitted.

        >>> ngrand = [b'\xa2\xe7', b'r\x06', b'\x0f?', b'd\x8a', b'\xa0X', b'\x04\xba', b'\x19r', b'\x17M', b',\xda',
        ...           b'9K', b'<3', b'\xaa\xdf']
        >>> val_rnd = [0.601, 0.601, 0.601, 0.601, 0.804, 0.804, 0.804, 0.804, 0.804, 0.792, 0.731, 0.722]
        >>> from fieldhunter.inference.fieldtypesRelaxed import CategoricalCorrelatedField
        >>> CategoricalCorrelatedField._combine_ngrams_to_values(ngrand, val_rnd)
        array([[4.1703e+04, 2.9190e+04, 3.9030e+03, 2.5738e+04, 4.1048e+04,
                1.2100e+03, 6.5140e+03, 5.9650e+03, 1.1482e+04, 1.4667e+04,
                1.5411e+04, 4.3743e+04],
               [6.0100e-01, 6.0100e-01, 6.0100e-01, 6.0100e-01, 8.0400e-01,
                8.0400e-01, 8.0400e-01, 8.0400e-01, 8.0400e-01, 7.9200e-01,
                7.3100e-01, 7.2200e-01]])
        """
        non_null = list(zip(*filter(lambda x: set(x[0]) != {0}, zip(ngrams, values))))
        if len(non_null) == 0:
            return numpy.array([[], []])
        return super()._combine_ngrams_to_values(non_null[0], non_null[1])


class HostID(CategoricalCorrelatedField, fieldtypes.HostID):
    """
    Relaxed version of host identifier (Host-ID) inference (FH, Sec. 3.2.3).
    Find n-gram that is strongly correlated with IP address of sender.

    See :class:`fieldhunter.inference.fieldtypes.HostID`.

    Rationale: We investigated the low ``categorical_correlation`` for all but one byte within an
    address field (see NTP offset 12 REF ID, often DST IP address, and DHCP offsets 12, 17, and 20 IPs).
    While the whole 4-byte field (e.g. ``dhcp.ip.server`` at ``[20:24]``) correlates strongly with the
    sender IP (and is perfect when null values are omitted), single 1-byte n-grams lose the correlation.
    Thus, this is not an implementation error, but raises doubts about the completeness of FH's Host-ID
    description: it likely omits an entropy filter, direction separation, or—most plausibly—an iterative
    n-gram size search (as used for MSG-Len in FH, Sec. 3.1.2 & Sec. 3.2.2). We therefore implement
    iterative n-gram analysis in this class's relaxed superclass :class:`CategoricalCorrelatedField`.
    """


class SessionID(CategoricalCorrelatedField, fieldtypes.SessionID):
    r"""
    Relaxed version of session identifier (Session-ID) inference (FH, Section 3.2.4).
    Find n-gram that is strongly correlated with IP addresses of sender and receiver
    using categorical correlation like Host-ID.

    See :class:`fieldhunter.inference.fieldtypes.SessionID`.

    >>> from fieldhunter.inference.fieldtypesRelaxed import SessionID
    >>> from nemere.core.message import L4NetworkMessage
    >>> messages = [
    ...     L4NetworkMessage(b"session111\x42\x17\x23\x00\x08\x15",
    ...         source="1.2.3.100", destination="1.2.3.1"),
    ...     L4NetworkMessage(b"session111\xe4\x83\x82\x85\xbf",
    ...         source="1.2.3.1", destination="1.2.3.100"),
    ...     L4NetworkMessage(b"session111\x23\x17\xf9\x0b\x00b\x12",
    ...         source="1.2.3.100", destination="1.2.3.1"),
    ...     L4NetworkMessage(b"session222\x42\x17Jk\x8a1e\xb5",
    ...         source="1.2.3.2", destination="1.2.3.100"),
    ...     L4NetworkMessage(b"session222L\xab\x83\x1a\xef\x13",
    ...         source="1.2.3.100", destination="1.2.3.2"),
    ... ]
    >>> SessionID.correlate(messages)
    [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.4181656600790516, 0.4181656600790516, 0.4181656600790516, 0.5, 0.5]

    A problem similar to Host-ID's leads to the same bad quality, thus we apply the same enhancement
    via the relaxed superclass :class:`CategoricalCorrelatedField`.
    """

    @classmethod
    def _filter_messages(cls, messages: Sequence[L4NetworkMessage]) -> List[L4NetworkMessage]:
        """
        Drop messages with unspecified or broadcast IPv4/IPv6 addresses before correlation.

        >>> from nemere.core.message import L4NetworkMessage
        >>> from fieldhunter.inference.fieldtypesRelaxed import SessionID
        >>> msgs = [
        ...     L4NetworkMessage(b"a", source="0.0.0.0", destination="255.255.255.255"),
        ...     L4NetworkMessage(b"b", source="10.0.0.1", destination="10.0.0.2"),
        ... ]
        >>> [m.data for m in SessionID._filter_messages(msgs)]
        [b'b']
        """
        ignore_list = {b"\x00" * 4, b"\xff" * 4, b"\x00" * 16}
        logging.getLogger(__name__).debug("Ignoring non-set and broadcast addresses.")
        return [
            msg
            for msg, src_dst in zip(messages, cls._src_dst_bytes(messages))
            if ignore_list.isdisjoint(src_dst)
        ]

    @classmethod
    def _values_to_correlate(cls, messages: Sequence[L4NetworkMessage]) -> List[int]:
        """
        Get source AND destination addresses in the same manner as (just) the source for Host-ID.

        Compared to the original FH paper (FH, Sec. 3.2.4), treat source and destination IPs as an
        unordered set, ignoring their role as sender or receiver and interpreting them as equal participants.
        """
        participant_pairs = [sorted(src_dst) for src_dst in cls._src_dst_bytes(messages)]
        return ints_from_ngrams(a + b for a, b in participant_pairs)


class TransID(fieldtypes.TransID):
    """
    Relaxed version of transaction identifier (Trans-ID) inference (FH, Section 3.2.5, Fig. 3 right).

    See :class:`fieldhunter.inference.fieldtypes.TransID`.
    """

    entropy_thresh: float = 0.6
    """
    This value is not given in FH! We improve the threshold compared to the paper
    by using it as factor for relative entropy amongst all entropies in the collection.
    """

    absolute_entropy: bool = False
    conv_len_one_thresh: float = 0.9
    min_conversation_length: int = 2
    """
    For the horizontal entropy require conversations longer than this amount of message exchanges to observe that the
    ID changes for each request/reply pair and is not a Session-ID/Cookie of some sort.
    (e.g., "Transaction ID" in DHCP would be a FP, since despite its name it is actually a Session-ID.)
    """

    # In _vertical_and_horizontal_random_ngrams(self):
    # for _c2s_combined_offsets
    # (TODO alternatively, deviating from FH, use the offset for each query specifically?)
    # and _s2c_combined_offsets
    # (TODO alternatively, deviating from FH, use the entry for each response specifically?)
    # This would allow offsets for different message types, but would require comparing values using
    # _constant_qr_values with the specific offsets per Q/R pair. ==> Future Work

    @classmethod
    def _horizontal_random_ngrams(
        cls,
        conversations: Dict[FlowKey, List[L4NetworkMessage]],
        vertical_entropy_filtered: List[int],
    ) -> Dict[Optional[FlowKey], List[int]]:
        """
        Compute horizontal random n-gram offsets per conversation (FH, Sec. 3.2.5; Fig. 3 right "Entropy Filter"),
        bypassing the horizontal filter when most conversations contain only a single message in a direction
        (e.g., DNS; cf. FH, Sec. 4.4).

        >>> from nemere.core.message import L4NetworkMessage
        >>> from fieldhunter.inference.fieldtypesRelaxed import TransID
        >>> single_msg_convs = {
        ...     ("UDP", "10.0.0.1", "10.0.0.2", 1000, 53): [L4NetworkMessage(b"\\x12\\x34\\x00")],
        ...     ("UDP", "10.0.0.1", "10.0.0.2", 1001, 53): [L4NetworkMessage(b"\\x56\\x78\\x00")],
        ... }
        >>> TransID._horizontal_random_ngrams(single_msg_convs, [0, 1])
        {None: [0, 1]}
        """
        if len(conversations) > 0:
            # With a conversation length of one, no meaningful horizontal entropy can be calculated
            # (e.g., DNS single request/response conversations, cf. FH, Sec. 4.4)
            conv_lens = Counter(len(c) for c in conversations.values())
            len_one_ratio = conv_lens[1] / sum(conv_lens.values())

            # New compared to original FH:
            # If most conversations (conv_len_one_thresh) are just one message long per direction (e.g. DNS),
            # ignore the horizontal entropy filter
            if len_one_ratio > cls.conv_len_one_thresh:
                return {None: vertical_entropy_filtered}
            filtered_output: Dict[Optional[FlowKey], List[int]] = {}
            for key, conv in conversations.items():
                # The horizontal entropy is too low if the number of specimens is low
                # -> Enhancing over FH, we use the threshold relative to max and ignore short conversations
                if len(conv) < cls.min_conversation_length:
                    continue
                filtered_output[key] = cls.entropy_filtered_offsets(conv, cls.absolute_entropy)
            return filtered_output
        return {}


# Host-ID will always return a subset of Session-ID fields, so Host-ID should get precedence.
# MSG-Len would be overwritten by MSG-Type (see SMB: nbss.length), so first use MSG-Len.
PRECEDENCE: Dict[str, int] = {
    MSGlen.type_label: 0,
    MSGtype.type_label: 1,
    HostID.type_label: 2,
    SessionID.type_label: 3,
    TransID.type_label: 4,
    Accumulator.type_label: 5,
}
"""
The order in which to map field types to messages.
Lower numbers take precedence over higher numbers, so that the type with the higher number will be ignored
if overlapping at the same offset range in the message.
Note: FH, Sec. 3.2 allows a field to receive multiple type labels (e.g., Trans-ID and Accumulator),
whereas ``PRECEDENCE`` resolves overlaps deterministically for single-label segmentation.
"""

__all__ = [
    "Accumulator",
    "CategoricalCorrelatedField",
    "HostID",
    "MSGlen",
    "MSGtype",
    "NonConstantNonRandomEntropyFieldType",
    "PRECEDENCE",
    "SessionID",
    "TransID",
]
