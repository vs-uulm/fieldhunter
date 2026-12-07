"""Core n-gram, flow, entropy, and mutual-information primitives for FieldHunter."""
from __future__ import annotations

import ipaddress
from collections.abc import Iterator
from itertools import chain
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

from numpy import nan
from pyitlib import discrete_random_variable as drv

from nemere.core.message import AbstractMessage, L4NetworkMessage
from nemere.inference.segments import MessageAnalyzer


def extract_ip_bytes(address: Optional[str]) -> bytes:
    """
    Convert an IPv4 or IPv6 address string (optionally with ``:port`` suffix for IPv4)
    into its packed network-byte-order representation.

    >>> extract_ip_bytes("192.168.23.100")
    b'\\xc0\\xa8\\x17d'
    >>> extract_ip_bytes("192.168.23.100:10815")
    b'\\xc0\\xa8\\x17d'
    >>> extract_ip_bytes("::1")
    b'\\x00\\x00\\x00\\x00\\x00\\x00\\x00\\x00\\x00\\x00\\x00\\x00\\x00\\x00\\x00\\x01'

    :param address: IP address string (e.g. ``"192.168.23.100"``).
    :return: Packed address bytes (4 bytes for IPv4, 16 bytes for IPv6).
    """
    if not address:
        raise ValueError("Address must be a non-empty IP string.")
    addr_text = address.strip()
    if addr_text.count(":") == 1:
        # Legacy IPv4 "ip:port" representation
        addr_text = addr_text.rpartition(":")[0]
    elif addr_text.startswith("[") and "]:" in addr_text:
        # Bracketed IPv6 "[addr]:port" representation
        addr_text = addr_text[1:].rpartition("]:")[0]
    return ipaddress.ip_address(addr_text).packed


def extract_l4_endpoints(
    message: L4NetworkMessage,
) -> Tuple[str, str, str, Optional[int], Optional[int]]:
    """
    Extract the 5-tuple ``(l4_proto, src_ip, dst_ip, src_port, dst_port)`` from a
    ``nemere.core.message.L4NetworkMessage``.

    >>> msg = L4NetworkMessage(
    ...     b"hello",
    ...     source="192.168.23.100",
    ...     destination="192.168.23.245",
    ...     source_port=10815,
    ...     destination_port=42,
    ...     protocol_stack={"l4": {"proto": "UDP", "sport": 10815, "dport": 42}},
    ... )
    >>> extract_l4_endpoints(msg)
    ('UDP', '192.168.23.100', '192.168.23.245', 10815, 42)
    """
    if not isinstance(message, L4NetworkMessage):
        raise TypeError(
            "To identify flows, all messages need to be from a known encapsulation with known "
            "network and transport layer protocols. No flow determined for "
            f"{type(message).__name__}:\n{message}"
        )

    l4_info = message.protocol_stack.get("l4", {}) if isinstance(message.protocol_stack, dict) else {}
    l4_proto = str(l4_info.get("proto") or "unknown")

    src_ip = message.source or ""
    src_port = message.source_port
    if src_port is None and src_ip.count(":") == 1:
        src_ip, _, port_text = src_ip.rpartition(":")
        src_port = int(port_text) if port_text.isdigit() else None
    elif src_port is None and "sport" in l4_info:
        src_port = l4_info["sport"]

    dst_ip = message.destination or ""
    dst_port = message.destination_port
    if dst_port is None and dst_ip.count(":") == 1:
        dst_ip, _, port_text = dst_ip.rpartition(":")
        dst_port = int(port_text) if port_text.isdigit() else None
    elif dst_port is None and "dport" in l4_info:
        dst_port = l4_info["dport"]

    return l4_proto, src_ip, dst_ip, src_port, dst_port


class NgramIterator(Iterator):
    """
    Iterate over the byte n-grams in message.

    FH, Section 3.1.2

    >>> from fieldhunter.utils.base import NgramIterator
    >>> from nemere.core.message import L4NetworkMessage
    >>> ngi = NgramIterator(L4NetworkMessage(b"QQQ456789"))
    >>> for ngram in ngi:
    ...     print(ngram, ngi.offset, ngi.exhausted, ngi.lookahead)
    b'QQQ' 0 False True
    b'QQ4' 1 False True
    b'Q45' 2 False True
    b'456' 3 False True
    b'567' 4 False True
    b'678' 5 False True
    b'789' 6 False False
    >>> print(ngi.exhausted, ngi.lookahead)
    True False
    """

    def __init__(self, message: AbstractMessage, n: int = 3):
        """
        :param message: The message of which to iterate the n-grams.
        :param n: The n in n-gram (length of chunk in bytes).
        """
        if not isinstance(message, AbstractMessage):
            raise ValueError("Parameter needs to be a message object (AbstractMessage).")
        self._message = message
        self._n = n
        self.__offset = -1

    __step = 1

    def __iter__(self) -> NgramIterator:
        self.__offset = -1
        return self

    def __next__(self) -> bytes:
        self.__offset += NgramIterator.__step
        if self.exhausted:
            raise StopIteration()
        return self._message.data[self.__offset : self.__offset + self._n]

    @property
    def offset(self) -> int:
        """
        NgramIterator enumerates the offset of the n-gram its current iteration is taken from.

        :return: offset of the n-gram in the current iteration.
        """
        return self.__offset

    @property
    def exhausted(self) -> bool:
        """
        :return: Indicates that the last iteration has occurred.
        """
        return self.__offset > len(self._message.data) - self._n

    @property
    def lookahead(self) -> bool:
        """
        :return: True indicates that at least one more iteration is contained in this iterator.
        """
        return self.__offset + NgramIterator.__step <= len(self._message.data) - self._n


FlowKey = Tuple[str, str, str, Optional[int], Optional[int]]


class Flows:
    """
    In FH, a flow is defined by the 5-tuple:
    Layer-4 Protocol, Source IP, Destination IP, Source Port, Destination Port
    (FH, Section 2, Footnote 1).

    >>> from tabulate import tabulate
    >>> from nemere.core.message import L4NetworkMessage
    >>> from fieldhunter.utils.base import Flows
    >>> messages = [
    ...    L4NetworkMessage(b"QQQ456789", date=1445405280.01, source="192.168.23.100", destination="192.168.23.245", source_port=10815, destination_port=42, protocol_stack={"l4": {"proto": "dummy"}}),
    ...    L4NetworkMessage(b"RRR567890", date=1445405280.03, source="192.168.23.245", destination="192.168.23.100", source_port=42, destination_port=10815, protocol_stack={"l4": {"proto": "dummy"}}),
    ...    L4NetworkMessage(b"QQQ7890AB", date=1445405280.07, source="192.168.23.100", destination="192.168.23.245", source_port=10815, destination_port=42, protocol_stack={"l4": {"proto": "dummy"}}),
    ...    L4NetworkMessage(b"RRR567890", date=1445405280.05, source="192.168.23.245", destination="192.168.23.100", source_port=42, destination_port=10815, protocol_stack={"l4": {"proto": "dummy"}}),
    ...    L4NetworkMessage(b"QQQ123456789", date=1445405280.11, source="192.168.23.100", destination="192.168.23.245", source_port=1717, destination_port=2323, protocol_stack={"l4": {"proto": "dummy"}}),
    ...    L4NetworkMessage(b"RRR890A", date=1445405280.13, source="192.168.23.1", destination="192.168.23.100", source_port=2323, destination_port=1717, protocol_stack={"l4": {"proto": "dummy"}}),
    ...    L4NetworkMessage(b"QQQ6789", date=1445405280.17, source="192.168.23.1", destination="192.168.23.245", source_port=1717, destination_port=2323, protocol_stack={"l4": {"proto": "dummy"}}),
    ...    L4NetworkMessage(b"RRR890ABCDEFGH", date=1445405280.23, source="192.168.23.245", destination="192.168.23.100", source_port=2323, destination_port=1717, protocol_stack={"l4": {"proto": "dummy"}}),
    ... ]
    >>> # For the sake of the test case, RRR890A and QQQ6789 have src IPs that rule them out as
    >>> # valid conversations, so they should not be contained in the conversation lists below.
    >>> flows = Flows(messages)
    >>> mqr = flows.match_query_response()
    >>> print(tabulate([(q.date, r.date) for q, r in mqr.items()], floatfmt=""))
    -------------  -------------
    1445405280.01  1445405280.03
    1445405280.11  1445405280.23
    -------------  -------------
    >>> print(tabulate([(list(flowtuple) + [b" ".join(msg.data for msg in msglst)]) for flowtuple, msglst in flows.conversations().items()]))
    -----  --------------  --------------  -----  ----  ---------------------------------------
    dummy  192.168.23.100  192.168.23.245  10815    42  QQQ456789 QQQ7890AB RRR567890 RRR567890
    dummy  192.168.23.100  192.168.23.245   1717  2323  QQQ123456789 RRR890ABCDEFGH
    -----  --------------  --------------  -----  ----  ---------------------------------------
    >>> print(tabulate([(list(flowtuple) + [b" ".join(msg.data for msg in msglst)]) for flowtuple, msglst in flows.c2s_in_conversations().items()]))
    -----  --------------  --------------  -----  ----  -------------------
    dummy  192.168.23.100  192.168.23.245  10815    42  QQQ456789 QQQ7890AB
    dummy  192.168.23.100  192.168.23.245   1717  2323  QQQ123456789
    -----  --------------  --------------  -----  ----  -------------------
    >>> print(tabulate([(list(flowtuple) + [b" ".join(msg.data for msg in msglst)]) for flowtuple, msglst in flows.s2c_in_conversations().items()]))
    -----  --------------  --------------  -----  ----  -------------------
    dummy  192.168.23.100  192.168.23.245  10815    42  RRR567890 RRR567890
    dummy  192.168.23.100  192.168.23.245   1717  2323  RRR890ABCDEFGH
    -----  --------------  --------------  -----  ----  -------------------
    """

    def __init__(self, messages: Sequence[L4NetworkMessage]):
        self._messages = list(messages)
        self._flows = self._identify()

    @property
    def messages(self) -> List[L4NetworkMessage]:
        return self._messages

    def _identify(self) -> Dict[FlowKey, List[L4NetworkMessage]]:
        """
        Identify flows.

        :return: A dict mapping the 5-tuple
            (Layer-4 Protocol, Source IP, Destination IP, Source Port, Destination Port)
            to the list of messages in the flow denoted by the 5-tuple.
        """
        flows: Dict[FlowKey, List[L4NetworkMessage]] = {}
        # client is initiator, sort by packet date
        for msg in sorted(self._messages, key=lambda m: m.date):
            keytuple = extract_l4_endpoints(msg)
            flows.setdefault(keytuple, []).append(msg)
        return flows

    @property
    def flows(self) -> Dict[FlowKey, List[L4NetworkMessage]]:
        return self._flows

    def conversations(self) -> Dict[FlowKey, List[L4NetworkMessage]]:
        """
        "A conversation is formed of the two flows in opposite direction..." (FH, Section 2, Footnote 1)

        :return: Dict of conversations with the c2s flow tuple as key.
        """
        return {
            qkey: self._flows[qkey] + self._flows[rkey]
            for qkey, rkey in self._dialogs().items()
            if rkey is not None
        }

    def c2s_in_conversations(self) -> Dict[FlowKey, List[L4NetworkMessage]]:
        """
        "A conversation is formed of the two flows in opposite direction..." (FH, Section 2, Footnote 1)

        :return: Dict of c2s messages per conversation with the c2s flow tuple as key.
        """
        return {
            qkey: self._flows[qkey]
            for qkey, rkey in self._dialogs().items()
            if rkey is not None
        }

    def s2c_in_conversations(self) -> Dict[FlowKey, List[L4NetworkMessage]]:
        """
        "A conversation is formed of the two flows in opposite direction..." (FH, Section 2, Footnote 1)

        :return: Dict of s2c messages per conversation with the c2s flow tuple as key.
        """
        return {
            qkey: self._flows[rkey]
            for qkey, rkey in self._dialogs().items()
            if rkey is not None
        }

    def _dialogs(self) -> Dict[FlowKey, Optional[FlowKey]]:
        """Find pairs of flows with src/dst and ports reversed to each other."""
        dialogs: Dict[FlowKey, Optional[FlowKey]] = {}
        for keytuple in self._flows.keys():
            # exchange src and dst addresses and ports
            rkeytuple = (keytuple[0], keytuple[2], keytuple[1], keytuple[4], keytuple[3])
            if rkeytuple in dialogs:
                if dialogs[rkeytuple] is not None:
                    raise RuntimeError("Unexpected duplicate reverse flow key while pairing dialogs.")
                # identify the flow starting earlier as client (key in dialogs), the other as server (value in dialogs)
                if self._flows[rkeytuple][0].date < self._flows[keytuple][0].date:
                    dialogs[rkeytuple] = keytuple
                else:
                    del dialogs[rkeytuple]
                    dialogs[keytuple] = rkeytuple
            else:
                dialogs[keytuple] = None
        return dialogs

    def split_directions(self) -> Tuple[List[L4NetworkMessage], List[L4NetworkMessage]]:
        """
        Split list of messages into directions C2S and S2C based on flow information.
        Ignores all flows that have no reverse direction.

        FH, Section 2, Footnote 1

        :return: Lists of messages, the first is client-to-server, the second is server-to-client.
        """
        # merge all client flows into one and all server flows into another list of messages
        c2s = list(chain.from_iterable(self.c2s_in_conversations().values()))
        s2c = list(chain.from_iterable(self.s2c_in_conversations().values()))
        return c2s, s2c

    def match_query_response(self) -> Dict[L4NetworkMessage, L4NetworkMessage]:
        """
        Match queries with responses in the flows by identifying
        for each client-to-server message (query) the server-to-client message (response)
        that has the closest subsequent transmission time.
        """
        dialogs = self._dialogs()
        qr: Dict[L4NetworkMessage, L4NetworkMessage] = {}

        for keytuple, rkeytuple in dialogs.items():
            if rkeytuple is None:
                continue
            qlist = self._flows[keytuple].copy()
            rlist = self._flows[rkeytuple].copy()

            # assume qlist and rlist are sorted by query.date and resp.date
            prev_query = None
            for query in qlist:
                resp_found = False
                for resp in rlist:
                    # first response later than query
                    if query.date < resp.date:
                        qr[query] = resp
                        resp_found = True
                        break
                if not resp_found:
                    continue
                # if the response to query seems to be the same as to the previous query...
                if prev_query is not None and qr[query] == qr[prev_query]:
                    # ... ignore the earlier query since a response message in between seems to have gone missing.
                    del qr[prev_query]
                prev_query = query
        return qr


def ngram_entropy(messages: Sequence[AbstractMessage], n: int = 1) -> List[float]:
    """
    The vertical entropies for each offset of all the n-grams at the same offset throughout all messages.
    Own entropy calculation implementation. See :func:`pyit_ngram_entropy`.

    FH, Section 3.2.1
    """
    ng_iters = [NgramIterator(msg, n) for msg in messages]
    v_entropy: List[float] = []

    for ngrams in zip(*ng_iters):
        v_entropy.append(float(MessageAnalyzer.calc_entropy(ngrams, 256)))

    return v_entropy


def ints_from_ngrams(ngrams: Iterable[bytes], endianness: str = "big") -> List[int]:
    r"""
    Convert an iterable of byte n-grams into a single integer per n-gram.
    This is useful to simplify working around numpy's issue with null-bytes:
        Issue #3878 (https://github.com/numpy/numpy/issues/3878)

    >>> from fieldhunter.utils.base import ints_from_ngrams
    >>> ngramlist = [b"\x00\x00\x00", b"\x00\x11\x00", b"\xab\x00\x00", b"\xab\x11\x23", b"\x08\x15"]
    >>> ifn = ints_from_ngrams(ngramlist)
    >>> [hex(val) for val in ifn]
    ['0x0', '0x1100', '0xab0000', '0xab1123', '0x815']

    :param ngrams: Iterable of n-grams, one bytes string per n-gram.
    :param endianness: The endianness to use to interpret the bytes.
    :return: List of integers, one for the value of each bytes string n-gram.
    """
    return [int.from_bytes(b, endianness) for b in ngrams]


def pyit_ngram_entropy(
    messages: Sequence[AbstractMessage],
    n: int = 1,
    endianness: str = "big",
) -> List[float]:
    """
    The vertical entropies for each offset of all the n-grams at the same offset throughout all messages.
    Implementation of entropy calculation from pyitlib. See :func:`ngram_entropy`.

    FH, Section 3.2.1

    >>> from nemere.core.message import L4NetworkMessage
    >>> from fieldhunter.utils.base import pyit_ngram_entropy, ngram_entropy
    >>> message_list = [
    ...    L4NetworkMessage(b"QQQ456789"), L4NetworkMessage(b"RRR567890"), L4NetworkMessage(b"QQQ7890AB"),
    ...    L4NetworkMessage(b"RRR567890"), L4NetworkMessage(b"QQQ123456789"), L4NetworkMessage(b"RRR890A"),
    ...    L4NetworkMessage(b"QQQ6789"), L4NetworkMessage(b"RRR890ABCDEFGH")
    ... ]
    >>> ngram_entropy(message_list) == pyit_ngram_entropy(message_list)
    True

    :param messages: The list of messages to get the n-grams from.
    :param n: The n in n-gram.
    :param endianness: Endianness to interpret the n-grams in.
    """
    ng_iters = [NgramIterator(msg, n) for msg in messages]
    v_entropy: List[float] = []

    for ngrams in zip(*ng_iters):
        # int.from_bytes is necessary because of numpy's issue with null-bytes: #3878
        #   (https://github.com/numpy/numpy/issues/3878)
        v_entropy.append(float(drv.entropy(ints_from_ngrams(ngrams, endianness)) / (n * 8)))

    return v_entropy


def mutual_information_normalized(
    q_ints: Union[Sequence[Sequence[int]], Sequence[int]],
    r_ints: Union[Sequence[Sequence[int]], Sequence[int]],
) -> float:
    """
    Calculate the Mutual Information between two lists of n-grams, e.g.,
    one list being queries and the other the corresponding responses, normalized to the queries' entropy.
    Mutual information measures the information shared between the two lists. (FH, Section 3.2.1)

    >>> from fieldhunter.utils.base import mutual_information_normalized, ints_from_ngrams
    >>> query_ngrams_const = [b'QQQ', b'QQQ', b'QQQ', b'QQQ']
    >>> respo_ngrams_const = [b'RRR', b'RRR', b'RRR', b'RRR']
    >>> query_ngrams_corr = [b'42', b'40', b'42', b'23', b'17']
    >>> respo_ngrams_corr = [b'24', b'04', b'24', b'32', b'71']
    >>> query_ngrams_part = [b'42', b'40', b'42', b'23', b'17']
    >>> respo_ngrams_part = [b'04', b'04', b'04', b'32', b'71']
    >>> # query and response n-grams are always constant: This allows no conclusion about any correlation => nan
    >>> mutual_information_normalized(ints_from_ngrams(query_ngrams_const), ints_from_ngrams(respo_ngrams_const))
    nan
    >>> # query and response n-grams always have corresponding values => perfectly correlated
    >>> mutual_information_normalized(ints_from_ngrams(query_ngrams_corr), ints_from_ngrams(respo_ngrams_corr))
    1.0
    >>> # some query and response n-grams have corresponding values, multiple other queries have the same responses.
    >>> mutual_information_normalized(ints_from_ngrams(query_ngrams_part), ints_from_ngrams(respo_ngrams_part))
    0.7133...

    :param q_ints: List of (n-grams as int-list) or one int per realization.
    :param r_ints: List of (n-grams as int-list) or one int per realization.
    :return: Normalized mutual information in [0, 1], or NaN if query entropy is zero.
    """
    assert len(q_ints) > 0, "Entropy requires at least one query realization"
    assert len(r_ints) > 0, "Entropy requires at least one reply realization"
    assert len(q_ints) == len(r_ints), "Mutual information requires the same amount of query and reply realizations"
    q_entropy = float(drv.entropy(q_ints))
    if q_entropy != 0:
        return float(drv.information_mutual(q_ints, r_ints) / q_entropy)
    return nan


def qr_association_correlation(
    mqr: Dict[L4NetworkMessage, L4NetworkMessage],
    n: int = 1,
) -> Dict[int, float]:
    """
    Take the matched query-response pairs (mqr)
    and associate n-gram offsets by mutual information as correlation metric.

    >>> from tabulate import tabulate
    >>> from nemere.core.message import L4NetworkMessage
    >>> from fieldhunter.utils.base import qr_association_correlation
    >>> matched_qr = {
    ...    L4NetworkMessage(b"QQQ456789"): L4NetworkMessage(b"RRR567890"),
    ...    L4NetworkMessage(b"QQQ7890AB"): L4NetworkMessage(b"RRR567890"),
    ...    L4NetworkMessage(b"QQQ123456789"): L4NetworkMessage(b"RRR890A"),
    ...    L4NetworkMessage(b"QQQ6789"): L4NetworkMessage(b"RRR890ABCDEFGH"),
    ... }
    >>> qr_ac = qr_association_correlation(matched_qr)
    >>> print(tabulate(qr_ac.items()))
    -  -----
    0  nan
    1  nan
    2  nan
    3    0.5
    4    0.5
    5    0.5
    6    0.5
    7    0
    8    0
    -  -----

    For the first 3 bytes the normalized mutual information is undefined: see :func:`mutual_information_normalized`.

    :param mqr: Matched query-response pairs.
    :param n: The length of the n-grams to use (in bytes).
    :returns: Mapping of offset -> causality value.
    """
    # TODO optimize efficiency by supporting an input filter, i.e.,
    # calculate mutual information only for given n-gram offsets.
    mut_inf: Dict[int, float] = {}
    q_iterators: List[NgramIterator] = []
    r_iterators: List[NgramIterator] = []
    for query, resp in mqr.items():
        q_iterators.append(NgramIterator(query, n))
        r_iterators.append(NgramIterator(resp, n))
    while not all(q_iter.exhausted for q_iter in q_iterators) or all(r_iter.exhausted for r_iter in r_iterators):
        q_ngrams: List[bytes] = []
        r_ngrams: List[bytes] = []
        current_offset: Optional[int] = None
        # get two lists of n-grams with the same offset, one for queries, one for responses
        for q_iter, r_iter in zip(q_iterators, r_iterators):
            if not q_iter.lookahead or not r_iter.lookahead:
                # there are no more n-grams for either query or response for this pair of Q/R messages
                continue
            # Fetch the next iteration for both messages in parallel.
            # A StopIteration should never occur here, since we check lookahead before advancing.
            q_ngrams.append(next(q_iter))
            r_ngrams.append(next(r_iter))
            # NgramIterator remembers the offset of its current iteration; this must match in both messages.
            if q_iter.offset != r_iter.offset:
                raise RuntimeError(
                    "The offsets in qr_association_correlation calculation do not match: "
                    f"{q_iter.offset} {r_iter.offset}\n{q_ngrams}\n{r_ngrams}"
                )
            current_offset = q_iter.offset
        if len(q_ngrams) == 0 or len(r_ngrams) == 0 or current_offset is None:
            break
        q_ints = ints_from_ngrams(q_ngrams)
        r_ints = ints_from_ngrams(r_ngrams)
        mut_inf[current_offset] = mutual_information_normalized(q_ints, r_ints)
    return mut_inf


def vertical_byte_merge(
    mqr: Dict[L4NetworkMessage, L4NetworkMessage],
    offsets: Iterable[int],
) -> Tuple[List[int], List[int]]:
    """
    Returns two lists of integer representations of byte strings,
    one from all queries and one from all responses,
    containing the bytes at all offsets given as parameter.

    >>> from nemere.core.message import L4NetworkMessage
    >>> from fieldhunter.utils.base import vertical_byte_merge
    >>> message_map = {
    ...    L4NetworkMessage(b"QQQ456789"): L4NetworkMessage(b"RRR567890"),
    ...    L4NetworkMessage(b"QQQ7890AB"): L4NetworkMessage(b"RRR567890"),
    ...    L4NetworkMessage(b"QQQ123456789"): L4NetworkMessage(b"RRR890A"),
    ...    L4NetworkMessage(b"QQQ6789"): L4NetworkMessage(b"RRR890ABCDEFGH"),
    ... }
    >>> vertical_byte_merge(message_map, [1])
    ([81, 81, 81, 81], [82, 82, 82, 82])
    >>> vertical_byte_merge(message_map, [1, 2, 3])
    ([5329204, 5329207, 5329201, 5329206], [5394997, 5394997, 5395000, 5395000])
    >>> q_msgs, r_msgs = vertical_byte_merge(message_map, [3, 5, 6])
    >>> [int.to_bytes(val, 3, 'big') for val in q_msgs]
    [b'467', b'790', b'134', b'689']
    >>> [int.to_bytes(val, 3, 'big') for val in r_msgs]
    [b'578', b'578', b'80A', b'80A']

    :param mqr: Dict that maps one message to another.
    :param offsets: Offsets for which the byte values should be returned.
        The offset must exist in all messages.
    :return: Two lists of integer representations of the byte values at the given offsets,
        one list for the keys and one for the values of the input dict.
    :raises IndexError: If an offset does not exist in any message.
    """
    sorted_offs = sorted(offsets)
    q_merge: List[int] = []
    r_merge: List[int] = []
    for query, resp in mqr.items():
        # int.from_bytes is necessary because of numpy's issue with null-bytes: #3878
        #   (https://github.com/numpy/numpy/issues/3878)
        q_merge.append(int.from_bytes(bytes(query.data[o] for o in sorted_offs), "big"))
        r_merge.append(int.from_bytes(bytes(resp.data[o] for o in sorted_offs), "big"))
    return q_merge, r_merge


def iterate_selected(to_iter: Iterator, selectors: Sequence[int]):
    """
    Only return selected iterations from an iterator.

    >>> from fieldhunter.utils.base import iterate_selected
    >>> bytes_tuple = iter((b'QQQ456789', b'RRR567890', b'QQQ7890AB', b'RRR567890', b'QQQ123456789', b'RRR890A'))
    >>> bt2357 = iterate_selected(bytes_tuple, [2, 3, 5, 7])
    >>> next(bt2357)
    b'QQQ7890AB'
    >>> next(bt2357)
    b'RRR567890'
    >>> next(bt2357)
    b'RRR890A'
    >>> next(bt2357)  # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
    StopIteration

    :param to_iter: The iterator to traverse.
    :param selectors: The list of iteration indices to return.
    :return: A generator for all iterations in to_iter that have an index selected by selectors.
    """
    selector_set = set(selectors)
    return (element for offset, element in enumerate(to_iter) if offset in selector_set)


def list_to_ranges(offsets: Iterable[int]) -> List[Tuple[int, int]]:
    """
    Generate ranges from a list of integer values. The ranges denote the starts and lengths of any subsequence of
    adjacent values, e.g. the list ``[1, 2, 3, 6, 7, 20]`` results in ``[(1, 3), (6, 2), (20, 1)]``.

    >>> from fieldhunter.utils.base import list_to_ranges
    >>> list_to_ranges([1, 2, 3, 6, 7, 20])
    [(1, 3), (6, 2), (20, 1)]
    >>> list_to_ranges([2, 3, 6, 11, 12, 13, 23, 24, 25, 26])
    [(2, 2), (6, 1), (11, 3), (23, 4)]
    >>> list_to_ranges([2])
    [(2, 1)]
    >>> list_to_ranges([])
    []
    >>> list_to_ranges([-2])  # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
    ValueError: Offsets must be positive numbers.

    :param offsets: Iterable of non-negative integers.
    :return: List of ranges (tuples of offset and length) of consecutive offsets.
    """
    soffs = sorted(offsets)
    ranges: List[Tuple[int, int]] = []
    if len(soffs) == 0:
        return ranges
    if soffs[0] < 0:
        raise ValueError("Offsets must be positive numbers.")
    if len(soffs) == 1:
        return [(soffs[0], 1)]
    start = soffs[0]
    last = soffs[0]
    for offs in soffs[1:]:
        if offs > last + 1:
            ranges.append((start, last - start + 1))
            start = offs
        last = offs
    ranges.append((start, last - start + 1))

    return ranges


def ngram_is_overlapping(o0: int, n0: int, o1: int, n1: int) -> bool:
    """
    Check if two ranges are overlapping. The ranges are defined by offset and length each.

    >>> ngram_is_overlapping(2, 2, 0, 3)
    True
    >>> ngram_is_overlapping(2, 2, 0, 2)
    False
    >>> ngram_is_overlapping(2, 2, 3, 2)
    True
    >>> ngram_is_overlapping(2, 2, 4, 2)
    False

    :param o0: Offset of n-gram 0.
    :param n0: Length (n) of n-gram 0.
    :param o1: Offset of n-gram 1.
    :param n1: Length (n) of n-gram 1.
    :return: True if overlapping, False otherwise.
    """
    return o1 + n1 - 1 >= o0 and o1 < o0 + n0
