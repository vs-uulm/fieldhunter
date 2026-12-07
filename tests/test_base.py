"""Unit tests for fieldhunter.utils.base primitives."""
from __future__ import annotations

import math

import pytest

from nemere.core.message import L4NetworkMessage, RawMessage

from fieldhunter.utils.base import (
    Flows,
    NgramIterator,
    extract_ip_bytes,
    extract_l4_endpoints,
    ints_from_ngrams,
    list_to_ranges,
    mutual_information_normalized,
    ngram_entropy,
    ngram_is_overlapping,
    pyit_ngram_entropy,
    qr_association_correlation,
)


class TestEndpointAndIpHelpers:
    def test_extract_ip_bytes_ipv4_and_ipv6(self):
        assert extract_ip_bytes("10.0.0.1") == b"\x0a\x00\x00\x01"
        assert extract_ip_bytes("10.0.0.1:5353") == b"\x0a\x00\x00\x01"
        assert extract_ip_bytes("::1") == b"\x00" * 15 + b"\x01"
        assert extract_ip_bytes("[fe80::1]:443") == b"\xfe\x80" + b"\x00" * 13 + b"\x01"

    def test_extract_ip_bytes_rejects_empty(self):
        with pytest.raises(ValueError):
            extract_ip_bytes("")
        with pytest.raises(ValueError):
            extract_ip_bytes(None)

    def test_extract_l4_endpoints_standard_and_legacy(self):
        msg = L4NetworkMessage(
            b"abc",
            source="192.168.1.10",
            destination="192.168.1.20",
            source_port=5000,
            destination_port=53,
            protocol_stack={"l4": {"proto": "UDP", "sport": 5000, "dport": 53}},
        )
        assert extract_l4_endpoints(msg) == ("UDP", "192.168.1.10", "192.168.1.20", 5000, 53)

        legacy_msg = L4NetworkMessage(
            b"abc",
            source="192.168.1.10:5000",
            destination="192.168.1.20:53",
        )
        assert extract_l4_endpoints(legacy_msg) == ("unknown", "192.168.1.10", "192.168.1.20", 5000, 53)

    def test_extract_l4_endpoints_rejects_non_l4(self):
        with pytest.raises(TypeError):
            extract_l4_endpoints(RawMessage(b"abc"))  # type: ignore[arg-type]


class TestNgramsAndFlows:
    def test_ngram_iterator_shorter_than_n(self):
        ngi = NgramIterator(L4NetworkMessage(b"ab"), n=4)
        assert list(ngi) == []
        assert ngi.exhausted is True
        assert ngi.lookahead is False

    def test_ngram_iterator_reiterable(self):
        ngi = NgramIterator(L4NetworkMessage(b"abcd"), n=2)
        assert list(ngi) == [b"ab", b"bc", b"cd"]
        assert list(ngi) == [b"ab", b"bc", b"cd"]

    def test_flows_directions_and_qr_matching(self):
        msgs = [
            L4NetworkMessage(
                b"Q1",
                date=1.0,
                source="10.0.0.1",
                destination="10.0.0.2",
                source_port=1000,
                destination_port=80,
                protocol_stack={"l4": {"proto": "TCP"}},
            ),
            L4NetworkMessage(
                b"Q2",
                date=2.0,
                source="10.0.0.1",
                destination="10.0.0.2",
                source_port=1000,
                destination_port=80,
                protocol_stack={"l4": {"proto": "TCP"}},
            ),
            L4NetworkMessage(
                b"R2",
                date=3.0,
                source="10.0.0.2",
                destination="10.0.0.1",
                source_port=80,
                destination_port=1000,
                protocol_stack={"l4": {"proto": "TCP"}},
            ),
            # Unidirectional flow should be excluded from conversations
            L4NetworkMessage(
                b"ONEWAY",
                date=4.0,
                source="10.0.0.9",
                destination="10.0.0.2",
                source_port=9999,
                destination_port=80,
                protocol_stack={"l4": {"proto": "TCP"}},
            ),
        ]
        flows = Flows(msgs)
        assert len(flows.flows) == 3
        assert len(flows.conversations()) == 1
        c2s, s2c = flows.split_directions()
        assert [m.data for m in c2s] == [b"Q1", b"Q2"]
        assert [m.data for m in s2c] == [b"R2"]
        # Q1's response went missing because R2 is also closest after Q2
        mqr = flows.match_query_response()
        assert len(mqr) == 1
        assert list(mqr.keys())[0].data == b"Q2"
        assert list(mqr.values())[0].data == b"R2"

    def test_entropy_and_qr_correlation_offset_tracking(self):
        msgs = [L4NetworkMessage(b"AABB"), L4NetworkMessage(b"ABBA"), L4NetworkMessage(b"AABB")]
        assert ngram_entropy(msgs, 1) == pytest.approx(pyit_ngram_entropy(msgs, 1))
        assert math.isnan(mutual_information_normalized(ints_from_ngrams([b"A", b"A"]), ints_from_ngrams([b"B", b"B"])))

        # Verify trailing shorter pairs do not overwrite earlier offsets
        matched = {
            L4NetworkMessage(b"AA12345"): L4NetworkMessage(b"BB12345"),
            L4NetworkMessage(b"AA67890"): L4NetworkMessage(b"BB67890"),
            L4NetworkMessage(b"AA12"): L4NetworkMessage(b"BB12"),
        }
        qr = qr_association_correlation(matched)
        assert set(qr.keys()) == {0, 1, 2, 3, 4, 5, 6}
        assert qr[2] == pytest.approx(1.0)
        assert qr[6] == pytest.approx(1.0)

        # Filtered offsets should match the corresponding subset of the unfiltered result
        qr_filtered = qr_association_correlation(matched, offsets=[6, 2, 2, 99, -1])
        assert set(qr_filtered.keys()) == {2, 6}
        assert qr_filtered[2] == pytest.approx(qr[2])
        assert qr_filtered[6] == pytest.approx(qr[6])
        assert qr_association_correlation(matched, offsets=[]) == {}
        assert qr_association_correlation({}) == {}

    def test_ints_from_ngrams_big_and_little_endian(self):
        ngrams = [b"\x01\x00", b"\x00\x02", b"\x34\x12"]
        assert ints_from_ngrams(ngrams, "big") == [0x0100, 0x0002, 0x3412]
        assert ints_from_ngrams(ngrams, "little") == [0x0001, 0x0200, 0x1234]

    def test_ranges_and_overlaps(self):
        assert list_to_ranges([0, 1, 2, 5, 6, 10]) == [(0, 3), (5, 2), (10, 1)]
        assert ngram_is_overlapping(0, 4, 3, 2) is True
        assert ngram_is_overlapping(0, 4, 4, 2) is False
