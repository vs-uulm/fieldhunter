"""
Infer message field types according to the FieldHunter paper Section 3.2:
Bermudez et al. (2016), "Towards automatic protocol field inference",
Computer Communications 84, pp. 40-51 (referred to as FH).
"""
from __future__ import annotations

import logging
import random
from abc import ABC, abstractmethod
from collections import Counter
from itertools import chain, combinations, groupby, product
from typing import Dict, Iterable, ItemsView, List, Optional, Sequence, Tuple, Union

import numpy
from pyitlib import discrete_random_variable as drv
from scipy.stats import pearsonr
from tabulate import tabulate

from nemere.core.message import AbstractMessage, L4NetworkMessage
from nemere.inference.analyzers import Value
from nemere.inference.segments import TypedSegment

from fieldhunter.utils.base import (
    FlowKey,
    Flows,
    NgramIterator,
    extract_ip_bytes,
    ints_from_ngrams,
    iterate_selected,
    list_to_ranges,
    mutual_information_normalized,
    ngram_is_overlapping,
    pyit_ngram_entropy,
    qr_association_correlation,
    vertical_byte_merge,
)


class FieldType(ABC):
    """
    Generic base class for field types. Holds segments and a type label for the inferred fields.

    For a doctest example see :func:`fieldhunter.inference.common.segmented_messages_and_symbols`.
    """

    type_label: Optional[str] = None

    def __init__(self) -> None:
        self._segments: List[List[TypedSegment]] = []

    @property
    def segments(self) -> List[List[TypedSegment]]:
        """
        :return: Final result as segments that are of the inferred type.
        """
        return self._segments

    @classmethod
    def _pos_len_to_segments(
        cls,
        messages: Sequence[AbstractMessage],
        pos_len: Union[Iterable[Tuple[int, int]], ItemsView[int, int]],
    ) -> List[List[TypedSegment]]:
        """
        Generate segments from (remaining) field ranges.

        For a doctest example see :func:`fieldhunter.inference.common.segmented_messages_and_symbols`.

        :param messages: Messages to create segments for.
        :param pos_len: Iterable of (start, length) tuples to create segments from for each message.
        :return: Lists of segments per message generated from ``pos_len``.
        """
        ranges = list(pos_len)
        segments: List[List[TypedSegment]] = []
        for message in messages:
            mval = Value(message)
            segs_for_msg: List[TypedSegment] = []
            for start, length in ranges:
                # check if boundaries fit into message
                if start + length <= len(mval.values):
                    segs_for_msg.append(TypedSegment(mval, start, length, cls.type_label))
            segments.append(segs_for_msg)
        return segments


class NonConstantNonRandomEntropyFieldType(FieldType, ABC):
    """
    Abstract class for inferring field types using entropy of n-gram values
    where the entropy may neither be 0 (constant n-gram values)
    nor equal or greater than a threshold (random n-gram values).
    """

    # Value for entropy_thresh not given explicitly in FH Sec. 3.2.1!
    # We use a constant entropy_thresh of 0.4 determined by own empirics (results of scripts/trace_statistics.py in
    #   nemesys-reports/NEMEFTR/fieldhunter/typeAndLengthEntropies.ods); this also aligns with the high-scoring
    #   Max. Entropy Threshold band (~0.25-0.45) in FH, Sec. 4.4, Fig. 7.
    entropy_thresh: float = 0.4

    @classmethod
    def entropy_filtered_offsets(cls, messages: Sequence[AbstractMessage], n: int) -> List[int]:
        """
        Find offsets of n-grams (with the same offset in different messages of the list) that are not constant and not
        random, i.e., that have an entropy between 0 and ``cls.entropy_thresh``.

        FH, Section 3.2.1

        >>> from nemere.core.message import L4NetworkMessage
        >>> from fieldhunter.inference.fieldtypes import MSGtype
        >>> # byte 0 is constant (entropy 0), byte 1 has 2 values (entropy 0.125 < 0.4),
        >>> # byte 2 has 16 distinct values (entropy 0.5 >= 0.4)
        >>> msgs = [L4NetworkMessage(bytes([0x00, i % 2, i])) for i in range(16)]
        >>> MSGtype.entropy_filtered_offsets(msgs, 1)
        [1]

        :param messages: Messages to generate n-grams from.
        :param n: The ``n`` in n-gram.
        :return: List of offsets that have non-constant and non-random (below ``entropy_thresh``) entropy.
        """
        entropy = pyit_ngram_entropy(messages, n)
        entropy_per_offset = [(offset, val) for offset, val in enumerate(entropy)]
        logging.getLogger(__name__).debug("Entropies per offset:\n%s", tabulate(entropy_per_offset))
        return [offset for offset, val in enumerate(entropy) if 0 < val < cls.entropy_thresh]


class MSGtype(NonConstantNonRandomEntropyFieldType):
    """
    Message type (MSG-Type) inference (FH, Section 3.2.1, Fig. 3 left).
    This type heuristic is based on the mutual information shared between n-grams at the same offset in the query and
    response messages. This assumes that message type fields are at the same position in query and response. Moreover,
    fields that solely denote whether a message is a query or a response yield an undefined mutual information and thus
    cannot be detected as fields denoting a message type.

    The properties of this class provide access to intermediate and final results.

    >>> from nemere.core.message import L4NetworkMessage
    >>> from fieldhunter.utils.base import Flows
    >>> from fieldhunter.inference.fieldtypes import MSGtype
    >>> proto = {"l4": {"proto": "UDP"}}
    >>> msgs = [
    ...     L4NetworkMessage(b"\\x01\\x00\\x00", date=1.0, source="10.0.0.1", destination="10.0.0.2",
    ...                      source_port=1000, destination_port=53, protocol_stack=proto),
    ...     L4NetworkMessage(b"\\x11\\x00\\x00", date=1.1, source="10.0.0.2", destination="10.0.0.1",
    ...                      source_port=53, destination_port=1000, protocol_stack=proto),
    ...     L4NetworkMessage(b"\\x02\\x00\\x00", date=2.0, source="10.0.0.1", destination="10.0.0.2",
    ...                      source_port=1001, destination_port=53, protocol_stack=proto),
    ...     L4NetworkMessage(b"\\x12\\x00\\x00", date=2.1, source="10.0.0.2", destination="10.0.0.1",
    ...                      source_port=53, destination_port=1001, protocol_stack=proto),
    ... ]
    >>> mt = MSGtype(Flows(msgs))
    >>> mt.offsets, mt.ranges
    ([0], [(0, 1)])
    """

    type_label = "MSG-Type"
    causality_thresh: float = 0.8  # causality threshold 0.8 (FH, Sec. 3.2.1; cf. Sec. 4.4, Fig. 7)

    def __init__(self, flows: Flows) -> None:
        super().__init__()

        logger = logging.getLogger(__name__)
        c2s, s2c = flows.split_directions()

        # discard constant and random offsets (FH, Sec. 3.2.1; Fig. 3 left "Entropy Filter")
        self._c2s_entropy_filtered = type(self).entropy_filtered_offsets(c2s, 1)
        self._s2c_entropy_filtered = type(self).entropy_filtered_offsets(s2c, 1)
        logger.info("c2s_entropy_filtered offsets: %s", self.c2s_entropy_filtered)
        logger.info("s2c_entropy_filtered offsets: %s", self.s2c_entropy_filtered)

        # compute Q->R association (FH, Sec. 3.2.1; Fig. 3 left "Match Query/Resp.")
        mqr = flows.match_query_response()
        if len(mqr) < 2:
            # not enough query response pairs to continue analysis: create valid empty instance state and return
            self._qr_causality: Dict[int, float] = {}
            self._filtered_causality: Dict[int, float] = {}
            self._merging_offsets: List[int] = []
            self._merged_causality: float = numpy.nan
            self._msgtype_ranges: List[Tuple[int, int]] = []
            self._segments = []
            return

        # Mutual information (FH, Sec. 3.2.1; Fig. 3 left "Compute Q->R Association"),
        # computed only for offsets passing both direction entropy filters
        candidate_offsets = sorted(set(self.c2s_entropy_filtered).intersection(self.s2c_entropy_filtered))
        self._qr_causality = qr_association_correlation(mqr, offsets=candidate_offsets)
        # filter: only offsets with causality > causality_thresh
        self._filtered_causality = {
            offset: causality
            for offset, causality in self.qr_causality.items()
            if causality > type(self).causality_thresh
        }
        # filtered_causality are offsets of MSG-Type candidate n-grams
        logger.info("filtered causality: %s", sorted(self.filtered_causality.items()))

        # Merge n-grams above causality threshold and recheck correlation
        # (FH, Sec. 3.2.1, last paragraph; Fig. 3 left "Merge n-grams into Fields" /
        # "Check Field Correlation" / "Filter Problematic n-grams")
        self._merging_offsets = []
        for offset in sorted(self.filtered_causality.keys()):
            self._merging_offsets.append(offset)
            q_merged_field, r_merged_field = vertical_byte_merge(mqr, self.offsets)
            merged_causality = mutual_information_normalized(q_merged_field, r_merged_field)
            if not (merged_causality > type(self).causality_thresh):
                # Filter problematic n-grams
                self._merging_offsets.pop()

        # re-calculate in case the last iteration removed a problematic n-gram
        q_merged_field, r_merged_field = vertical_byte_merge(mqr, self.offsets)
        self._merged_causality = mutual_information_normalized(q_merged_field, r_merged_field)
        logger.info("merged_causality: %s", self.merged_causality)
        logger.info("  merged_offsets: %s", self._merging_offsets)
        logger.info("   from offsets: %s", sorted(self.filtered_causality.keys()))

        # create segments from bytes in merging_offsets
        self._msgtype_ranges = list_to_ranges(self.offsets)
        self._segments = type(self)._pos_len_to_segments(c2s + s2c, self._msgtype_ranges)

    @property
    def s2c_entropy_filtered(self) -> List[int]:
        """
        :return: Offsets for which vertical entropies of server-to-client messages are in (0, entropy_thresh).
        """
        return self._s2c_entropy_filtered

    @property
    def c2s_entropy_filtered(self) -> List[int]:
        """
        :return: Offsets for which vertical entropies of client-to-server messages are in (0, entropy_thresh).
        """
        return self._c2s_entropy_filtered

    @property
    def qr_causality(self) -> Dict[int, float]:
        return self._qr_causality

    @property
    def filtered_causality(self) -> Dict[int, float]:
        return self._filtered_causality

    @property
    def merged_causality(self) -> float:
        return self._merged_causality

    @property
    def offsets(self) -> List[int]:
        """
        :return: Final result as individual byte offsets that are MSG-Types.
        """
        return self._merging_offsets

    @property
    def ranges(self) -> List[Tuple[int, int]]:
        """
        :return: Final result as ranges of offsets that are MSG-Types.
        """
        return self._msgtype_ranges


class MSGlen(NonConstantNonRandomEntropyFieldType):
    """
    Message length (MSG-Len) inference (FH, Section 3.2.2, Fig. 3 center).
    Find values in the message that linearly correlate with the application-layer message size.

    Properties enable access to intermediate and final results.
    """

    type_label = "MSG-Len"
    # coefficient threshold 0.6 (FH, Section 3.2.2)
    min_correlation: float = 0.6
    # MSG-Len hypothesis threshold 0.9 (FH, Section 3.2.2)
    len_hypo_thresh: float = 0.9

    def __init__(self, flows: Flows) -> None:
        super().__init__()

        self._msg_direction: List[MSGlen.Direction] = []
        c2s, s2c = flows.split_directions()
        # per direction - for MSG-Len this is pointless, but the paper says to do it.
        #   it might rather be useful to separate message types (distinct formats) in this manner.
        for direction in (c2s, s2c):
            self._msg_direction.append(type(self).Direction(direction))

    @property
    def accepted_candidates_per_dir(self) -> List[Dict[int, int]]:
        return [mldir.accepted_candidates for mldir in self._msg_direction]

    @property
    def segments(self) -> List[List[TypedSegment]]:
        return list(chain.from_iterable(mldir.segments for mldir in self._msg_direction))

    class Direction:
        """
        Encapsulates direction-wise inference of MSGlen fields.
        Roughly corresponds to either the S2C-collection or C2S-collection branch
        depicted in the flow graph of FH, Fig. 3 center.

        Provides methods to extract different size collections, find candidates by Pearson correlation coefficient,
        and verify the hypothesis of candidates denoting the length of the message.
        """

        # TODO also support little endian (for our test traces, it was irrelevant);
        # FH, Sec. 3.1.2 (second paragraph) repeats numerical heuristics for both big- and little-endianness.
        endianness: str = "big"

        def __init__(self, direction: Sequence[L4NetworkMessage]) -> None:
            self._direction = list(direction)
            self._msg_by_len: Dict[int, List[L4NetworkMessage]] = {}
            """Homogeneous Size Collections"""
            self._msg_mix_len: List[L4NetworkMessage] = []
            self._candidate_at_ngram: Dict[int, List[int]] = {}
            self._accepted_candidates: Dict[int, int] = {}
            """Associates offset with a field length (n-gram's n) to define unambiguous MSG-Len candidates."""
            self._accepted_x: Dict[int, numpy.ndarray] = {}
            """Maps offsets to (a, b) that solve the linear equation in verify_candidates()
            (FH, Sec. 3.2.2; Fig. 3 center: 'Get Msg. Len. Model Parameters')."""

            self.different_size_collections()
            self.find_candidates()
            self.verify_candidates()

            # create segments for each accepted candidate
            self._segments = MSGlen._pos_len_to_segments(self._direction, self.accepted_candidates.items())

        def different_size_collections(self) -> None:
            """
            Stratify messages by length: extract a size-heterogeneous collection containing an equal
            number of messages of each length
            (FH, Sec. 3.2.2, second paragraph; Fig. 3 center "Extract Different Size Collection").
            """
            if len(self._direction) == 0:
                self._msg_mix_len = []
                self._msg_by_len = {}
                return
            keyfunc = lambda m: len(m.data)
            # Homogeneous Size Collections
            self._msg_by_len = {k: list(v) for k, v in groupby(sorted(self._direction, key=keyfunc), keyfunc)}
            min_coll_size = min(len(v) for v in self._msg_by_len.values())
            # generate size-heterogeneous collection by random sampling
            msg_mix_len: List[L4NetworkMessage] = []
            for _k, v in self._msg_by_len.items():
                random.seed(42)
                if len(v) > min_coll_size:
                    msg_mix_len.extend(random.sample(v, k=min_coll_size))
                else:
                    msg_mix_len.extend(v)
            self._msg_mix_len = msg_mix_len

        def find_candidates(self) -> None:
            """
            Find message-length candidates (FH, Sec. 3.1.2 & Sec. 3.2.2, second paragraph;
            in parentheses: block names from FH, Fig. 3 center):
            * filter for message offsets where the n-gram is not constant and not random (Entropy Filter)
            * build matrix of numerical n-gram values (Compute Fields Values Matrix)
            * correlate n-grams to message lengths (Pearson Correlation)
            """
            # "Extract Vector of Message Length"
            lens_for_msg_mix = [len(m.data) for m in self._msg_mix_len]
            candidate_at_ngram: Dict[int, List[int]] = {}
            # iterate n-grams' n=32, 24, 16 bits (4, 3, 2 bytes), shifted by 8 bits (FH, Sec. 3.1.2 & Sec. 3.2.2)
            for n in (4, 3, 2):
                # entropy filter for each n-gram offset for "Field Values Matrix" below
                offsets = MSGlen.entropy_filtered_offsets(self._msg_mix_len, n)
                if not offsets or len(set(lens_for_msg_mix)) < 2:
                    candidate_at_ngram[n] = []
                    continue
                # TODO for textual protocols decode the n-gram as (ASCII) number (FH, Sec. 3.2.2, second paragraph)
                ng_iters = (
                    ints_from_ngrams(iterate_selected(NgramIterator(msg, n), offsets), type(self).endianness)
                    for msg in self._msg_mix_len
                )
                # "Field Values Matrix"
                ngrams_at_offsets = numpy.array(list(ng_iters))

                # correlate columns of ngrams_at_offsets to lens_for_msg_mix
                pearson_at_offset: List[float] = []
                for ngrams in ngrams_at_offsets.T:
                    # Pearson correlation coefficient (numeric value of n-gram) -> (len(msg.data))
                    pearson_at_offset.append(float(pearsonr(ngrams, lens_for_msg_mix)[0]))
                candidate_at_ngram[n] = [
                    o for pao, o in zip(pearson_at_offset, offsets) if pao > MSGlen.min_correlation
                ]
            self._candidate_at_ngram = candidate_at_ngram

        def verify_candidates(self) -> None:
            r"""
            Verify the length-hypothesis for candidates by solving the linear equation
            for values at the candidate n-grams in ``_candidate_at_ngram`` (precedence for larger n)
            (FH, Sec. 3.2.2, last paragraph; Fig. 3 center "Get Msg. Len. Model Parameters" / "Check Model"):

              MSG_len = a * value + b  (a > 0, b \in N, i.e. non-negative integer starting byte offset)

            More than ``MSGlen.len_hypo_thresh`` (0.9) of message pairs with different lengths must fulfill
            the hypothesis.
            """
            accepted_candidates: Dict[int, int] = {}
            accepted_x: Dict[int, numpy.ndarray] = {}
            # specifying found acceptable solutions at offset (key) with n (value) for this direction
            for n in (4, 3, 2):
                for offset in self._candidate_at_ngram.get(n, []):
                    # check precedence: if longer already-accepted n-gram overlaps this offset ignore
                    if not MSGlen.check_precedence(offset, n, accepted_candidates.items()):
                        continue
                    # MSG-len hypothesis test - for ALL message pairs with different lengths (FH, 3.2.2 last paragraph)
                    solution_acceptable: Dict[Tuple[AbstractMessage, AbstractMessage], bool] = {}
                    xes: List[numpy.ndarray] = []
                    for l1, l2 in combinations(self._msg_by_len.keys(), 2):
                        for msg0, msg1 in product(self._msg_by_len[l1], self._msg_by_len[l2]):
                            ngram_pair = [msg0.data[offset : offset + n], msg1.data[offset : offset + n]]
                            if ngram_pair[0] == ngram_pair[1]:
                                solution_acceptable[(msg0, msg1)] = False
                                continue
                            mat_a = numpy.array([ints_from_ngrams(ngram_pair, type(self).endianness), [1, 1]]).T
                            vec_b = numpy.array([len(msg0.data), len(msg1.data)])
                            try:
                                sol_x = numpy.linalg.solve(mat_a, vec_b)
                                b_rounded = round(float(sol_x[1]), 8)
                                solution_acceptable[(msg0, msg1)] = bool(
                                    sol_x[0] > 0 and b_rounded >= 0 and b_rounded.is_integer()
                                )
                                xes.append(sol_x)
                            except numpy.linalg.LinAlgError:
                                logging.getLogger(__name__).debug(
                                    "LinAlgError occurred at offset %d (n=%d). Solution considered non-acceptable.",
                                    offset,
                                    n,
                                )
                                solution_acceptable[(msg0, msg1)] = False
                    x_array = numpy.array(xes)
                    logging.getLogger(__name__).debug("Checking candidate with n = %d at offset %d.", n, offset)
                    if type(self)._candidate_is_acceptable(solution_acceptable, x_array):
                        accepted_candidates[offset] = n
                        accepted_x[offset] = x_array
            self._accepted_candidates = accepted_candidates
            self._accepted_x = accepted_x

        @staticmethod
        def _candidate_is_acceptable(
            solution_acceptable: Dict[Tuple[AbstractMessage, AbstractMessage], bool],
            x_array: numpy.ndarray,
        ) -> bool:
            """
            Count the message pairs for which the solution is acceptable according to the MSG-len hypothesis test
            (FH, Sec. 3.2.2, last paragraph: acceptable in > 90% of pairs).

            :param solution_acceptable: Results of the MSG-len hypothesis test for the Cartesian product of messages.
            :param x_array: Array of linear solution vectors ``(a, b)``.
            :return: Whether this candidate is acceptable using ``MSGlen.len_hypo_thresh``.
            """
            if not solution_acceptable:
                return False
            accept_count = Counter(solution_acceptable.values())
            return bool(accept_count[True] / len(solution_acceptable) > MSGlen.len_hypo_thresh)

        @property
        def accepted_candidates(self) -> Dict[int, int]:
            """Associates offset with a field length (n-gram's n) to define unambiguous MSG-Len candidates."""
            return self._accepted_candidates

        @property
        def segments(self) -> List[List[TypedSegment]]:
            return self._segments

    @staticmethod
    def check_precedence(offset: int, n: int, ngrams: Iterable[Tuple[int, int]]) -> bool:
        """
        Check whether the n-gram at ``(offset, n)`` does not overlap any already-accepted n-gram
        (supports top-down iterative n-gram sizes with precedence for larger ``n``; FH, Sec. 3.1.2 & Sec. 3.2.2).

        >>> from fieldhunter.inference.fieldtypes import MSGlen
        >>> MSGlen.check_precedence(4, 2, [(0, 4)])
        True
        >>> MSGlen.check_precedence(2, 2, [(0, 4)])
        False

        :param offset: Candidate byte offset.
        :param n: Candidate byte length.
        :param ngrams: Iterable of already-accepted ``(offset, length)`` tuples.
        :return: True if non-overlapping (has precedence), False otherwise.
        """
        for o1, n1 in ngrams:
            if ngram_is_overlapping(offset, n, o1, n1):
                return False
        return True


class CategoricalCorrelatedField(FieldType, ABC):
    """
    Abstract class for inferring field types using categorical correlation of n-gram values with external values, e.g.,
    environmental information like addresses from encapsulation (FH, Sec. 3.2, Sec. 3.2.3, Sec. 3.2.4).

    ``CategoricalCorrelatedField.correlate()`` uses ``_values_to_correlate()`` to determine what to correlate.
    This is different for the subclasses (``HostID``, ``SessionID``). It iterates the n-grams (n=1) and creates
    n-grams-to-source-IP tuples for Host-ID or (n-grams, (source IP, destination IP)) tuples for Session-ID.
    """

    correlation_thresh: float = 0.9  # threshold for correlation between host ID and IP address(es) (FH, Sec. 3.2.3)
    min_len_thresh: int = 4  # host ID fields must at least be 4 bytes long (FH, Sec. 3.2.3)

    def __init__(self, messages: Sequence[L4NetworkMessage]) -> None:
        super().__init__()
        self._messages = list(messages)
        filtered_messages = type(self)._filter_messages(self._messages)
        # We correlate only the filtered messages...
        self._categorical_correlation = type(self).correlate(filtered_messages)
        self._cat_corr_pos_len = type(self).cat_corr_pos_len(self._categorical_correlation)
        # ... but use the positions to generate segments for all messages. This might not always be wise.
        self._segments = type(self)._pos_len_to_segments(self._messages, self._cat_corr_pos_len)

    @classmethod
    def _filter_messages(cls, messages: Sequence[L4NetworkMessage]) -> List[L4NetworkMessage]:
        """
        Filter messages used to correlate in the first place. To be overridden by subclasses.
        This basic implementation passes the input list unchanged.
        """
        return list(messages)

    @classmethod
    @abstractmethod
    def _values_to_correlate(cls, messages: Sequence[L4NetworkMessage]) -> List[int]:
        """
        Implement to determine the external values to correlate the n-grams of messages with.

        :param messages: Messages for which to generate correlation values.
        :return: List of integer values, one for each message in the given order, to correlate to.
        """
        raise NotImplementedError("Implement this abstract class method in a subclass.")

    @classmethod
    def correlate(cls, messages: Sequence[L4NetworkMessage], n: int = 1) -> List[float]:
        r"""
        Generate n-grams at the same offsets for each message and correlate each n-gram using
        categorical correlation: R(x, y) = I(x: y) / H(x, y) \in [0, 1] (FH, Sec. 3.2 & Sec. 3.2.3, Fig. 5).
        Uses ``cls._values_to_correlate()`` to obtain external data to correlate.

        >>> from fieldhunter.inference.fieldtypes import SessionID
        >>> from nemere.core.message import L4NetworkMessage
        >>> messages = [
        ...     L4NetworkMessage(b"session111\x42\x17\x23\x00\x08\x15",
        ...         source="1.2.3.100", destination="1.2.3.1"),
        ...     L4NetworkMessage(b"session111xe4\x83\x82\x85\xbf",
        ...         source="1.2.3.100", destination="1.2.3.1"),
        ...     L4NetworkMessage(b"session111\x42\x17\xf9\x0b\x00b\x12O",
        ...         source="1.2.3.100", destination="1.2.3.1"),
        ...     L4NetworkMessage(b"session222\x42\x17Jk\x8a1e\xb5",
        ...         source="1.2.3.2", destination="1.2.3.100"),
        ...     L4NetworkMessage(b"session222L\xab\x83\x1a\xef\x13",
        ...         source="1.2.3.2", destination="1.2.3.100"),
        ... ]
        >>> SessionID.correlate(messages)
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.21851654863632566, 0.21851654863632566, 0.4181656600790516, 0.4181656600790516, 0.4181656600790516, 0.4181656600790516]

        :param messages: Messages to generate n-grams to correlate to.
        :param n: Host-ID uses 8-bit/1-byte n-grams according to FH, Sec. 3.1.2, but this does not work well
            (see ``fieldtypesRelaxed.CategoricalCorrelatedField``).
        :return: Correlation values for each offset of n-grams generated from the messages.
        """
        categorical_correlation: List[float] = []
        if not messages:
            return categorical_correlation
        corr_values = cls._values_to_correlate(messages)
        # Iterate n-grams of all messages
        for ngrams in zip(*(NgramIterator(msg, n=n) for msg in messages)):
            ng_sc = cls._combine_ngrams_to_values(ngrams, corr_values)
            if ng_sc.size > 0:
                joint_entropy = float(drv.entropy_joint(ng_sc))
                if joint_entropy != 0:
                    # categorical_correlation: R(x, y) = I(x: y) / H(x, y) in [0, 1]
                    cat_corr = float(drv.information_mutual(ng_sc[0], ng_sc[1]) / joint_entropy)
                else:
                    cat_corr = numpy.nan
            else:
                cat_corr = numpy.nan
            categorical_correlation.append(cat_corr)
        return categorical_correlation

    @classmethod
    def cat_corr_pos_len(cls, categorical_correlation: Sequence[float]) -> List[Tuple[int, int]]:
        """
        Merge consecutive candidate n-grams with ``categorical_correlation > correlation_thresh``.
        Filters n-gram offsets on defined thresholds (FH, Sec. 3.2.3):
            * correlation between host ID and IP address(es) > ``correlation_thresh``
            * discard short fields < ``min_len_thresh``

        >>> from fieldhunter.inference.fieldtypes import HostID
        >>> HostID.cat_corr_pos_len([0.0, 1.0, 1.0, 1.0, 1.0, 0.2, 1.0, 1.0])
        [(1, 4)]

        :param categorical_correlation: Correlation values for each offset of n-grams generated from the messages.
        :return: List of ``(start, length)`` tuples above threshold meeting minimum length.
        """
        cat_corr_offsets = [
            offset for offset, cat_corr in enumerate(categorical_correlation) if cat_corr > cls.correlation_thresh
        ]
        cat_corr_ranges = list_to_ranges(cat_corr_offsets)
        # discard short fields < min_len_thresh
        return [(start, length) for start, length in cat_corr_ranges if length >= cls.min_len_thresh]

    @property
    def categorical_correlation(self) -> List[float]:
        return self._categorical_correlation

    @classmethod
    def _combine_ngrams_to_values(cls, ngrams: Iterable[bytes], values: Sequence[Union[int, float]]) -> numpy.ndarray:
        return numpy.array([ints_from_ngrams(ngrams), list(values)])

    @classmethod
    def _src_dst_bytes(cls, messages: Sequence[L4NetworkMessage]) -> List[Tuple[bytes, bytes]]:
        return [(extract_ip_bytes(msg.source), extract_ip_bytes(msg.destination)) for msg in messages]


class HostID(CategoricalCorrelatedField):
    """
    Host identifier (Host-ID) inference (FH, Sec. 3.2.3, Fig. 5).
    Find n-gram that is strongly correlated with IP address of sender.
    """

    type_label = "Host-ID"

    @classmethod
    def _values_to_correlate(cls, messages: Sequence[L4NetworkMessage]) -> List[int]:
        """
        Recover byte representations of the sender IP addresses from all messages and convert each into an integer
        (FH, Sec. 3.2.3).

        >>> from nemere.core.message import L4NetworkMessage
        >>> from fieldhunter.inference.fieldtypes import HostID
        >>> msgs = [
        ...     L4NetworkMessage(b"a", source="10.0.0.1", destination="10.0.0.2"),
        ...     L4NetworkMessage(b"b", source="10.0.0.2", destination="10.0.0.1"),
        ... ]
        >>> [hex(v) for v in HostID._values_to_correlate(msgs)]
        ['0xa000001', '0xa000002']
        """
        return ints_from_ngrams(src for src, _dst in cls._src_dst_bytes(messages))


class SessionID(CategoricalCorrelatedField):
    """
    Session identifier (Session-ID) inference (FH, Section 3.2.4).
    Find n-gram that is strongly correlated with IP addresses of sender and receiver
    using categorical correlation like Host-ID.

    Most of FH, Section 3.2.4 refers to Host-ID, so missing details reuse the Host-ID implementation.
    The only difference is the values to correlate (see :meth:`_values_to_correlate`).
    """

    type_label = "Session-ID"

    @classmethod
    def _values_to_correlate(cls, messages: Sequence[L4NetworkMessage]) -> List[int]:
        """
        Get source AND destination IP addresses in the same manner as (just) the source for Host-ID
        (FH, Sec. 3.2.4: pair of client and server IP addresses).
        """
        return ints_from_ngrams(src + dst for src, dst in cls._src_dst_bytes(messages))


class TransID(FieldType):
    """
    Transaction identifier (Trans-ID) inference (FH, Section 3.2.5, Fig. 3 right).
    """

    type_label = "Trans-ID"

    trans_support_thresh: float = 0.8  # enough support in conversations (FH, Sec. 3.2.5)
    min_field_length: int = 2  # merged n-grams must at least be 2 bytes long (FH, Sec. 3.2.5)
    # n-gram size is not explicitly given in FH, but the description (merging, sharp drops in entropy in Fig. 6)
    #   leads to assuming it should be 1.
    n: int = 1
    entropy_thresh: float = 0.6  # Value is not given in FH paper!
    """
    Entropy in c2s/s2c + flows: threshold for high entropy is not given in FH!
    We use a value determined by own empirics: see entropy plots from scripts/trace_statistics.py.
    """
    absolute_entropy: bool = True

    def __init__(self, flows: Flows) -> None:
        super().__init__()

        # prepare instance attributes
        self._flows = flows
        self._c2s, self._s2c = self._flows.split_directions()
        self._c2s_entropy_filtered: List[int] = []
        self._s2c_entropy_filtered: List[int] = []
        self._c2s_convs_entropy_filtered: Dict[Optional[FlowKey], List[int]] = {}
        self._s2c_convs_entropy_filtered: Dict[Optional[FlowKey], List[int]] = {}
        self._c2s_horizontal_offsets: set[int] = set()
        self._s2c_horizontal_offsets: set[int] = set()
        self._c2s_combined_offsets: set[int] = set()
        self._s2c_combined_offsets: set[int] = set()
        self._value_match: Dict[Tuple[L4NetworkMessage, L4NetworkMessage], List[Tuple[int, int]]] = {}
        self._c2s_consistent_candidates: List[int] = []
        self._s2c_consistent_candidates: List[int] = []
        self._c2s_consistent_ranges: List[Tuple[int, int]] = []
        self._s2c_consistent_ranges: List[Tuple[int, int]] = []

        # Infer
        self._vertical_and_horizontal_random_ngrams()
        self._constant_qr_values()
        self._consistent_candidates()
        # TODO not needed for textual protocols (FH, Sec. 3.2.5, last sentence)
        self._c2s_consistent_ranges = type(self)._merge_and_filter(self._c2s_consistent_candidates)
        self._s2c_consistent_ranges = type(self)._merge_and_filter(self._s2c_consistent_candidates)
        self._segments = type(self)._pos_len_to_segments(self._c2s, self._c2s_consistent_ranges) + type(
            self
        )._pos_len_to_segments(self._s2c, self._s2c_consistent_ranges)

    @classmethod
    def entropy_filtered_offsets(cls, messages: Sequence[AbstractMessage], absolute: bool = True) -> List[int]:
        """
        Find offsets of n-grams (with the same offset in different messages of the list) that are random,
        i.e., that have an entropy greater than ``entropy_thresh`` (``cls.entropy_thresh`` or relative).

        FH, Section 3.2.5; Fig. 3 right ("Entropy Filter")

        :param messages: Messages to generate n-grams from.
        :param absolute: Use the absolute constant for the threshold if True,
            make it relative to the maximum entropy if False.
        :return: List of offsets with entropy above threshold.
        """
        if len(messages) > 0:
            entropy = pyit_ngram_entropy(messages, cls.n)
            if not entropy:
                return []
            threshold = cls.entropy_thresh if absolute else max(entropy) * cls.entropy_thresh
            return [offset for offset, val in enumerate(entropy) if val > threshold]
        return []

    def _vertical_and_horizontal_random_ngrams(self) -> None:
        """
        Determine n-grams that are "random across vertical and horizontal collections"
        (FH, Sec. 3.2.5; Fig. 3 right "Entropy Filter").

        Output is written to ``self._c2s_combined_offsets`` and ``self._s2c_combined_offsets``.
        Intermediate results are persisted in instance attributes for evaluation.
        """
        logger = logging.getLogger(__name__)
        # vertical collections
        c2s, s2c = self._flows.split_directions()
        self._c2s_entropy_filtered = type(self).entropy_filtered_offsets(c2s, type(self).absolute_entropy)
        self._s2c_entropy_filtered = type(self).entropy_filtered_offsets(s2c, type(self).absolute_entropy)
        logger.info("c2s_entropy_filtered offsets: %s", self._c2s_entropy_filtered)
        logger.info("s2c_entropy_filtered offsets: %s", self._s2c_entropy_filtered)

        # horizontal collections: entropy of n-gram per the same offset in all messages of one flow direction
        self._c2s_convs_entropy_filtered = type(self)._horizontal_random_ngrams(
            self._flows.c2s_in_conversations(), self._c2s_entropy_filtered
        )
        self._s2c_convs_entropy_filtered = type(self)._horizontal_random_ngrams(
            self._flows.s2c_in_conversations(), self._s2c_entropy_filtered
        )
        logger.info("c2s_convs_entropy_filtered: %r", self._c2s_convs_entropy_filtered.values())
        logger.info("s2c_convs_entropy_filtered: %r", self._s2c_convs_entropy_filtered.values())

        # intersection of all c2s and s2c filtered offset lists (per flow)
        c2s_offset_lists = [set(offsetlist) for offsetlist in self._c2s_convs_entropy_filtered.values()]
        self._c2s_horizontal_offsets = set.intersection(*c2s_offset_lists) if len(c2s_offset_lists) > 0 else set()
        s2c_offset_lists = [set(offsetlist) for offsetlist in self._s2c_convs_entropy_filtered.values()]
        self._s2c_horizontal_offsets = set.intersection(*s2c_offset_lists) if len(s2c_offset_lists) > 0 else set()

        # offsets in _c2s_entropy_filtered that are also in all lists of _c2s_convs_entropy_filtered
        self._c2s_combined_offsets = self._c2s_horizontal_offsets.intersection(self._c2s_entropy_filtered)
        self._s2c_combined_offsets = self._s2c_horizontal_offsets.intersection(self._s2c_entropy_filtered)

    @classmethod
    def _horizontal_random_ngrams(
        cls,
        conversations: Dict[FlowKey, List[L4NetworkMessage]],
        vertical_entropy_filtered: List[int],
    ) -> Dict[Optional[FlowKey], List[int]]:
        """
        Filter in offsets that are random horizontally across each conversation
        (FH, Sec. 3.2.5; Fig. 3 right "Entropy Filter").
        """
        filtered_output: Dict[Optional[FlowKey], List[int]] = {}
        for key, conv in conversations.items():
            filtered_output[key] = cls.entropy_filtered_offsets(conv, cls.absolute_entropy)
        return filtered_output

    def _constant_qr_values(self) -> None:
        """
        Request/Response pairs: search for n-grams with constant values (differing offsets allowed)
        (FH, Sec. 3.2.5; Fig. 3 right "Find C2S/S2C Constants").

        Output is placed in ``self._value_match``.
        """
        mqr = self._flows.match_query_response()
        for query, resp in mqr.items():
            qr_match_list = self._value_match[(query, resp)] = []
            for c2s_offset in self._c2s_combined_offsets:
                if len(query.data) < c2s_offset + type(self).n:
                    continue
                q_value = query.data[c2s_offset : c2s_offset + type(self).n]
                for s2c_offset in self._s2c_combined_offsets:
                    if len(resp.data) < s2c_offset + type(self).n:
                        continue
                    r_value = resp.data[s2c_offset : s2c_offset + type(self).n]
                    if q_value == r_value:
                        qr_match_list.append((c2s_offset, s2c_offset))

    def _consistent_candidates(self) -> None:
        """
        Measure consistency: ``(c2s_offset, s2c_offset)`` candidate pairs recognized in more than
        ``trans_support_thresh`` of matched query-response pairs
        (FH, Sec. 3.2.5; Fig. 3 right "Check Support").

        Output is written to ``self._c2s_consistent_candidates`` and ``self._s2c_consistent_candidates``.
        """
        pair_count: Counter[Tuple[int, int]] = Counter()
        for offset_list in self._value_match.values():
            if len(offset_list) < 1:
                continue
            pair_count.update(set(offset_list))
        num_qr_pairs = len(self._value_match)
        if num_qr_pairs == 0:
            self._c2s_consistent_candidates = []
            self._s2c_consistent_candidates = []
            return
        support_cutoff = type(self).trans_support_thresh * num_qr_pairs
        consistent_pairs = [pair for pair, count in pair_count.items() if count > support_cutoff]
        self._c2s_consistent_candidates = sorted({c2s_off for c2s_off, _s2c_off in consistent_pairs})
        self._s2c_consistent_candidates = sorted({s2c_off for _c2s_off, s2c_off in consistent_pairs})

    @classmethod
    def _merge_and_filter(cls, consistent_candidates: Iterable[int]) -> List[Tuple[int, int]]:
        """
        Merge consecutive offsets and filter candidates by minimum length (>= 2 bytes)
        (FH, Sec. 3.2.5; Fig. 3 right "Merge n-grams into Fields").

        >>> from fieldhunter.inference.fieldtypes import TransID
        >>> TransID._merge_and_filter([0, 2, 3, 4, 7])
        [(2, 3)]
        """
        return [ol for ol in list_to_ranges(consistent_candidates) if ol[1] >= cls.min_field_length]


class Accumulator(FieldType):
    """
    Accumulator inference (FH, Section 3.2.6).

    "Accumulators are fields that have increasing values over consecutive message within the same conversation."
    (FH, Sec. 3.2.6)
    """

    type_label = "Accumulator"

    # TODO also support little endian (for our test traces, it was irrelevant);
    # FH, Sec. 3.1.2 (second paragraph) repeats numerical heuristics for both big- and little-endianness.
    endianness: str = "big"
    # combined from FH, Sec. 3.1.2 (32, 24, 16 bits) and Sec. 3.2.6 (64, 32, 16 bits)
    ns: Tuple[int, ...] = (8, 4, 3, 2)
    delta_entropy_thresh: float = 0.8  # Not given in FH, own empirics: 0.2

    def __init__(self, flows: Flows) -> None:
        super().__init__()

        # search c2s and s2c independently (FH, Sec. 3.2.6)
        self._c2s_convs = {
            key: sorted(conv, key=lambda m: m.date) for key, conv in flows.c2s_in_conversations().items()
        }
        self._c2s_deltas = type(self).deltas(self._c2s_convs)
        self._c2s_delta_entropies = type(self).entropies(self._c2s_deltas)

        self._s2c_convs = {
            key: sorted(conv, key=lambda m: m.date) for key, conv in flows.s2c_in_conversations().items()
        }
        self._s2c_deltas = type(self).deltas(self._s2c_convs)
        self._s2c_delta_entropies = type(self).entropies(self._s2c_deltas)

        c2s, s2c = flows.split_directions()
        self._segments = self._pos_len_to_segments(c2s, type(self).filter(self._c2s_delta_entropies)) + (
            self._pos_len_to_segments(s2c, type(self).filter(self._s2c_delta_entropies))
        )

    @classmethod
    def deltas(cls, conversations: Dict[FlowKey, List[L4NetworkMessage]]) -> Dict[int, Dict[int, List[int]]]:
        """
        Value deltas per offset and n over all consecutive message pairs of all conversations
        (FH, Sec. 3.2.6, second paragraph: "considering each consecutive message pair in each conversation").

        >>> from nemere.core.message import L4NetworkMessage
        >>> from fieldhunter.inference.fieldtypes import Accumulator
        >>> convs = {
        ...     ("UDP", "10.0.0.1", "10.0.0.2", 1000, 123): [
        ...         L4NetworkMessage(b"\\x00\\x01\\x00\\x00"),
        ...         L4NetworkMessage(b"\\x00\\x0b\\x00\\x00"),
        ...         L4NetworkMessage(b"\\x00\\x15\\x00\\x00"),
        ...     ],
        ...     ("UDP", "10.0.0.1", "10.0.0.2", 1001, 123): [
        ...         L4NetworkMessage(b"\\x00\\x10\\x00\\x00"),
        ...     ],
        ... }
        >>> Accumulator.deltas(convs)[2][0]
        [10, 10]

        :param conversations: Conversations sorted in chronological order for meaningful deltas.
        :return: Pairwise deltas of values per n-gram size and offset.
        """
        deltas: Dict[int, Dict[int, List[int]]] = {}
        for _key, conv in conversations.items():
            if len(conv) < 2:
                continue
            # subsequent messages per direction per conversation
            for msg_a, msg_b in zip(conv[:-1], conv[1:]):
                # iterate n-grams' n = 8, 4, 3, 2
                # combined from FH, Sec. 3.1.2: n=32, 24, 16 bits (4, 3, 2 bytes)
                #       and FH, Sec. 3.2.6: n=64, 32, 16 bits (8, 4, 2 bytes)
                for n in cls.ns:
                    if n not in deltas:
                        deltas[n] = {}
                    for offset, (ngram_a, ngram_b) in enumerate(zip(NgramIterator(msg_a, n), NgramIterator(msg_b, n))):
                        # calculate delta between n-grams (n and offset identical) of two subsequent messages
                        delta = int.from_bytes(ngram_b, cls.endianness) - int.from_bytes(ngram_a, cls.endianness)
                        deltas[n].setdefault(offset, []).append(delta)
        return deltas

    @classmethod
    def entropies(cls, deltas: Dict[int, Dict[int, List[int]]]) -> Dict[int, Dict[int, float]]:
        """
        For positive delta values with enough samples to calculate a meaningful entropy (>= 2),
        calculate the normalized entropies of the logarithmically compressed (``floor(ln(delta))``) deltas
        (FH, Sec. 3.2.6, second paragraph).

        Discretizing ``ln(delta)`` into integer bins ensures that similar-scale increments
        (e.g., millisecond timers with small jitter) share the same bin before computing
        discrete Shannon entropy (FH, Sec. 3.2.6), normalized by the maximum possible bin entropy
        ``log2(floor(8 * n * ln(2)) + 1)`` so values remain in ``[0, 1]``.

        >>> from fieldhunter.inference.fieldtypes import Accumulator
        >>> Accumulator.entropies({2: {0: [998, 1000, 1002], 1: [0, 5], 2: [10]}})
        {2: {0: 0.0}}

        :param deltas: Pairwise deltas between values of subsequent messages in conversations
            at the same offset and with the same length (n): ``Dict[n, Dict[offset, List[delta]]]``.
        :return: Entropies of deltas per n-gram length and offset: ``Dict[n, Dict[offset, entropy]]``.
        """
        ln_deltas: Dict[int, Dict[int, numpy.ndarray]] = {}
        for n, off_del in deltas.items():
            ln_deltas[n] = {}
            for offset, dlts in off_del.items():
                # require more than 1 value to calculate a meaningful entropy
                if len(dlts) < 2:
                    continue
                np_dlts = numpy.array(dlts)
                # require all deltas to be positive
                if any(np_dlts <= 0):
                    continue
                # compress and discretize deltas by floor(ln(delta)) so discrete entropy captures scale consistency
                ln_deltas[n][offset] = numpy.floor(numpy.log(np_dlts)).astype(int)
        return {
            n: {
                offset: float(drv.entropy(dlts) / numpy.log2(int(numpy.floor(n * 8 * numpy.log(2))) + 1))
                for offset, dlts in off_del.items()
            }
            for n, off_del in ln_deltas.items()
        }

    @classmethod
    def filter(cls, delta_entropies: Dict[int, Dict[int, float]]) -> List[Tuple[int, int]]:
        """
        Filter the entropies per n-gram size and offset to yield unambiguous candidates for accumulators
        (FH, Sec. 3.1.2 & Sec. 3.2.6).
        Filtering criteria are:
            * "fairly constant": relatively low entropy (FH, Sec. 3.2.6)
            * previous filtering left over offsets for an n
            * prefer larger n and smaller offsets if candidates are overlapping (FH, Sec. 3.1.2)

        >>> from fieldhunter.inference.fieldtypes import Accumulator
        >>> Accumulator.filter({4: {0: 0.1}, 2: {0: 0.05, 6: 0.2, 10: 0.9}})
        [(0, 4), (6, 2)]

        :param delta_entropies: Entropies of deltas per n-gram length and offset.
        :return: List of ``(offset, length)`` tuples that are valid field candidates.
        """
        # "fairly constant": relatively low entropy -> threshold (value not given in FH)
        filtered_de = {
            n: {offs: entr for offs, entr in offs_delt.items() if entr < cls.delta_entropy_thresh}
            for n, offs_delt in delta_entropies.items()
        }
        candidates: Dict[int, List[int]] = {}
        for n in sorted(filtered_de.keys(), reverse=True):
            if len(filtered_de[n]) == 0:
                continue
            for offset in sorted(filtered_de[n].keys()):
                # precedence for larger ns and smaller offsets: those already added to candidates
                overlaps = False
                for cand_n, cand_offs in candidates.items():
                    for cand_o in cand_offs:
                        if ngram_is_overlapping(offset, n, cand_o, cand_n):
                            overlaps = True
                            break
                    if overlaps:
                        break
                if overlaps:
                    continue
                candidates.setdefault(n, []).append(offset)
        return [(o, n) for n, offsets in candidates.items() for o in offsets]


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
