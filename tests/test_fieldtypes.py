"""Unit tests for FieldHunter literal and relaxed field-type inference."""
from __future__ import annotations

import struct

from nemere.core.message import L4NetworkMessage

from fieldhunter.inference import fieldtypes, fieldtypesRelaxed
from fieldhunter.inference.common import run_fieldhunter_inference, segmented_messages_and_symbols
from fieldhunter.utils.base import Flows


def _make_l4(
    data: bytes,
    date: float,
    src: str,
    dst: str,
    sport: int,
    dport: int,
    proto: str = "UDP",
) -> L4NetworkMessage:
    return L4NetworkMessage(
        data=data,
        date=date,
        source=src,
        destination=dst,
        source_port=sport,
        destination_port=dport,
        protocol_stack={"l4": {"proto": proto, "sport": sport, "dport": dport}},
    )


class TestFieldTypeInference:
    def test_msgtype_handles_insufficient_qr_pairs(self):
        msgs = [_make_l4(b"\x01\x02\x03\x04", 1.0, "10.0.0.1", "10.0.0.2", 1111, 53)]
        flows = Flows(msgs)
        mt = fieldtypes.MSGtype(flows)
        assert mt.offsets == []
        assert mt.ranges == []
        assert mt.segments == []

    def test_msgtype_detects_correlated_type_byte(self):
        # Byte 0 is message type (0x01 query -> 0x11 resp, 0x02 query -> 0x12 resp)
        # Bytes 1..4 are constant
        msgs = []
        t = 1.0
        for idx in range(6):
            q_type = 0x01 if idx % 2 == 0 else 0x02
            r_type = 0x11 if idx % 2 == 0 else 0x12
            msgs.append(_make_l4(bytes([q_type, 0, 0, 0, 0]), t, "10.0.0.1", "10.0.0.2", 1000 + idx, 53))
            msgs.append(_make_l4(bytes([r_type, 0, 0, 0, 0]), t + 0.1, "10.0.0.2", "10.0.0.1", 53, 1000 + idx))
            t += 1.0
        flows = Flows(msgs)
        mt = fieldtypes.MSGtype(flows)
        assert 0 in mt.offsets
        assert (0, 1) in mt.ranges
        assert any(len(segs) > 0 for segs in mt.segments)

    def test_msglen_relaxed_detects_length_field(self):
        # 2-byte big-endian payload length at offset 0 (total len = val + 2)
        msgs = []
        t = 1.0
        for payload_len in (4, 8, 12, 16, 20, 24):
            for rep in range(2):
                body = bytes([0xAA] * payload_len)
                q_data = struct.pack(">H", payload_len) + body
                r_data = struct.pack(">H", payload_len) + body
                msgs.append(_make_l4(q_data, t, "10.0.0.1", "10.0.0.2", 2000 + rep, 445, "TCP"))
                msgs.append(_make_l4(r_data, t + 0.1, "10.0.0.2", "10.0.0.1", 445, 2000 + rep, "TCP"))
                t += 1.0
        flows = Flows(msgs)
        ml_relaxed = fieldtypesRelaxed.MSGlen(flows)
        assert any(0 in cand for cand in ml_relaxed.accepted_candidates_per_dir)

    def test_hostid_and_sessionid_relaxed(self):
        # 4-byte sender IP embedded at offset 2..6
        hosts = ["10.1.1.1", "10.1.1.2", "10.1.1.3", "10.1.1.4"]
        msgs = []
        t = 1.0
        for host in hosts:
            ip_bytes = bytes(map(int, host.split(".")))
            for idx in range(3):
                payload = b"\x00\x01" + ip_bytes + bytes([idx, idx + 1, idx + 2, idx + 3])
                msgs.append(_make_l4(payload, t, host, "10.1.1.254", 3000 + idx, 67))
                t += 0.5
        host_id = fieldtypesRelaxed.HostID(msgs)
        assert any(len(segs) > 0 for segs in host_id.segments)
        assert all(seg.offset == 2 and seg.length == 4 for segs in host_id.segments for seg in segs)

    def test_run_fieldhunter_inference_both_modes(self):
        msgs = []
        t = 1.0
        for idx in range(6):
            q_type = 0x01 if idx % 2 == 0 else 0x02
            r_type = 0x11 if idx % 2 == 0 else 0x12
            msgs.append(_make_l4(bytes([q_type, 0x00, 0x00, 0x04, 0xAA, 0xBB]), t, "10.0.0.1", "10.0.0.2", 4000 + idx, 123))
            msgs.append(_make_l4(bytes([r_type, 0x00, 0x00, 0x04, 0xCC, 0xDD]), t + 0.1, "10.0.0.2", "10.0.0.1", 123, 4000 + idx))
            t += 1.0
        flows = Flows(msgs)

        res_lit = run_fieldhunter_inference(msgs, flows, relaxed=False)
        res_rel = run_fieldhunter_inference(msgs, flows, relaxed=True)

        assert len(res_lit.sorted_inferred_types) == 6
        assert len(res_rel.sorted_inferred_types) == 6
        assert len(res_lit.symbols) == len(msgs)
        assert len(res_rel.symbols) == len(msgs)
        assert res_lit.inference_duration >= 0.0
        assert res_rel.inference_duration >= 0.0

    def test_msglen_little_endian_subclass_detects_length_field(self):
        class LittleEndianMSGlen(fieldtypesRelaxed.MSGlen):
            class Direction(fieldtypesRelaxed.MSGlen.Direction):
                endianness = "little"

        # 2-byte little-endian payload length at offset 0 (total len = val + 2)
        msgs = []
        t = 1.0
        for payload_len in (4, 8, 12, 16, 20, 24):
            for rep in range(2):
                body = bytes([0xAA] * payload_len)
                q_data = struct.pack("<H", payload_len) + body
                r_data = struct.pack("<H", payload_len) + body
                msgs.append(_make_l4(q_data, t, "10.0.0.1", "10.0.0.2", 2100 + rep, 445, "TCP"))
                msgs.append(_make_l4(r_data, t + 0.1, "10.0.0.2", "10.0.0.1", 445, 2100 + rep, "TCP"))
                t += 1.0
        flows = Flows(msgs)
        ml_le = LittleEndianMSGlen(flows)
        assert any(cand.get(0) == 2 for cand in ml_le.accepted_candidates_per_dir)

    def test_accumulator_little_endian_subclass_detects_counter(self):
        class LittleEndianAccumulator(fieldtypes.Accumulator):
            endianness = "little"

        # Two conversations, each with 2 c2s messages whose 2-byte little-endian counter
        # at offset 0 crosses a byte boundary (0x00ff -> 0x0109, delta = +10 in LE, negative in BE).
        # Trailing byte decreases so 3- and 4-byte n-grams at offset 0 have negative deltas.
        msgs = [
            _make_l4(struct.pack("<H", 0x00FF) + b"\x10\x00", 1.0, "10.0.0.1", "10.0.0.2", 5000, 123),
            _make_l4(b"\x00\x00\x00\x00", 1.1, "10.0.0.2", "10.0.0.1", 123, 5000),
            _make_l4(struct.pack("<H", 0x0109) + b"\x05\x00", 1.2, "10.0.0.1", "10.0.0.2", 5000, 123),
            _make_l4(struct.pack("<H", 0x01FF) + b"\x10\x00", 2.0, "10.0.0.1", "10.0.0.2", 5001, 123),
            _make_l4(b"\x00\x00\x00\x00", 2.1, "10.0.0.2", "10.0.0.1", 123, 5001),
            _make_l4(struct.pack("<H", 0x0209) + b"\x05\x00", 2.2, "10.0.0.1", "10.0.0.2", 5001, 123),
        ]
        flows = Flows(msgs)
        acc_le = LittleEndianAccumulator(flows)
        assert acc_le._c2s_deltas[2][0] == [10, 10]
        assert any(seg.offset == 0 and seg.length == 2 for segs in acc_le.segments for seg in segs)

        acc_be = fieldtypes.Accumulator(flows)
        assert all(d < 0 for d in acc_be._c2s_deltas[2][0])
        assert all(seg.offset != 0 for segs in acc_be.segments for seg in segs)

    def test_segmented_messages_and_symbols_empty_inferences(self):
        msgs = [_make_l4(b"hello world", 1.0, "10.0.0.1", "10.0.0.2", 1000, 80)]
        empty_ft = fieldtypes.FieldType()
        sm, syms = segmented_messages_and_symbols([empty_ft], msgs)
        assert len(sm) == 1
        assert len(syms) == 1
        assert len(syms[0].fields) == 1
