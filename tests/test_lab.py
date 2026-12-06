import struct
import uuid

import pytest

from twin import lab

_ID = "9269b1bb-8cbd-4895-98c5-aaecbbacbf65"
_PORT = 5500
_PAYLOAD = 100
_CLOCK = {
    "platform": "linux",
    "boot_id": "42b58fd9-78a8-4ac9-987a-8fa90ac8dbb0",
    "time_namespace": "time:[4026531834]",
    "time_namespace_offsets": {"monotonic": [0, 0], "boottime": [0, 0]},
    "monotonic_implementation": "clock_gettime(CLOCK_MONOTONIC)",
}


class _Socket:
    def __enter__(self):
        return self

    def __exit__(self, *_args):
        pass

    def bind(self, address):
        self.local = address

    def setblocking(self, value):
        self.blocking = value

    def settimeout(self, timeout):
        self.timeout = timeout


def test_five_streams_stagger_one_window_and_keep_wire_identity(monkeypatch):
    now = 100
    observed = []

    class Sender(_Socket):
        def sendto(self, payload, _destination):
            _, token, sequence, stamp = struct.unpack_from("!4s16sIQ", payload)
            assert token == uuid.UUID(_ID).bytes and stamp == now
            observed.append((sequence, self.local[1], stamp))
            return len(payload)

    def wait(deadline):
        nonlocal now
        now = max(now, deadline)

    monkeypatch.setattr(lab.socket, "socket", lambda *_args: Sender())
    monkeypatch.setattr(lab.time, "monotonic_ns", lambda: now)
    monkeypatch.setattr(lab.time, "time_ns", lambda: now + 10_000_000_000)
    monkeypatch.setattr(lab, "_wait_until", wait)
    period, packets = lab.stream_plan(88, 704, 5, 2, 10)
    assert (period, packets) == (1_000_000_000, 60)
    report = lab.send_streams(
        destination="192.0.2.10",
        source="192.0.2.11",
        port=_PORT,
        run_id=_ID,
        packets=packets,
        payload_bytes=88,
        payload_bps=704,
        streams=5,
        source_port_base=40000,
        warmup=2,
        measurement=10,
    )
    assert observed == [(i, 40000 + i % 5, 100 + 200_000_000 * i) for i in range(60)]
    assert report["config"]["window"] == {
        "epoch_ns": 100,
        "measurement_start_ns": 2_000_000_100,
        "measurement_end_ns": 12_000_000_100,
    }
    assert [r["stream_id"] for r in report["records"][:10]] == [1, 2, 3, 4, 5] * 2
    assert now == 12_000_000_100


@pytest.fixture
def sender(monkeypatch):
    now = 10_000_000
    attempted = []
    slot = 0

    class SenderSocket(_Socket):
        def sendto(self, payload, destination):
            nonlocal now
            assert destination == ("192.0.2.10", _PORT)
            magic, token, sequence, stamp = struct.unpack_from("!4s16sIQ", payload)
            assert magic == b"TWN1" and token == uuid.UUID(_ID).bytes and stamp == now
            attempted.append(sequence)
            now += 10
            if sequence == 4:
                raise BlockingIOError("fixture local send error")
            return len(payload)

    def wait(deadline):
        nonlocal now, slot
        now = max(now, deadline)
        if slot == 1:
            now += 2_200_000
        slot += 1

    udp = SenderSocket()
    monkeypatch.setattr(lab.socket, "socket", lambda *_args: udp)
    monkeypatch.setattr(lab.time, "monotonic_ns", lambda: now)
    monkeypatch.setattr(lab, "_wait_until", wait)
    monkeypatch.setattr(lab, "clock_identity", lambda: dict(_CLOCK))
    result = lab.send_trial(
        destination="192.0.2.10",
        source="192.0.2.11",
        port=_PORT,
        run_id=_ID,
        packets=6,
        payload_bytes=_PAYLOAD,
        payload_bps=800_000,
    )
    assert attempted == [0, 3, 4, 5]
    assert not udp.blocking and udp.local == ("192.0.2.11", 0)
    return result


def test_sender_separates_late_slots_and_local_failures(sender):
    assert sender["status"] == "send_error"
    assert sender["missed_slots"] == [1, 2]
    assert [record["sequence"] for record in sender["send_failures"]] == [4]
    assert [record["sequence"] for record in sender["records"]] == [0, 3, 5]
    assert [record["send_ns"] for record in sender["records"]] == [10_000_000, 13_200_000, 15_000_000]
    assert sender["config"]["slot_period_ns"] == 1_000_000


def test_sender_ordinary_wakeup_jitter_does_not_accumulate(monkeypatch):
    now = 0
    stamps = []
    period = 1_000_000

    class SenderSocket(_Socket):
        def sendto(self, payload, _destination):
            stamps.append(struct.unpack_from("!4s16sIQ", payload)[3])
            return len(payload)

    def wait(deadline):
        nonlocal now
        now = max(now, deadline) + period // 10

    monkeypatch.setattr(lab.socket, "socket", lambda *_args: SenderSocket())
    monkeypatch.setattr(lab.time, "monotonic_ns", lambda: now)
    monkeypatch.setattr(lab, "_wait_until", wait)
    result = lab.send_trial(
        destination="192.0.2.10",
        port=_PORT,
        run_id=_ID,
        packets=100,
        payload_bytes=_PAYLOAD,
        payload_bps=800_000,
    )
    assert result["missed_slots"] == []
    assert stamps == [slot * period + period // 10 for slot in range(100)]
    assert result["config"]["minimum_attempt_gap_ns"] == 800_000


def _datagram(sequence: int, send_ns: int, run_id: str = _ID) -> bytes:
    header = struct.pack("!4s16sIQ", b"TWN1", uuid.UUID(run_id).bytes, sequence, send_ns)
    return header + bytes(_PAYLOAD - len(header))


def test_receiver_keeps_first_arrivals_and_reports_duplicates(monkeypatch):
    now = 1_000
    datagrams = iter(
        [
            b"odd length",
            _datagram(1, 135, "2870d225-8671-4c97-aa61-711783032c42"),
            _datagram(6, 136),
            _datagram(2, 140),
            _datagram(2, 140),
            _datagram(0, 100),
        ]
    )

    class ReceiverSocket(_Socket):
        def recvfrom(self, buffer_size):
            nonlocal now
            assert buffer_size == _PAYLOAD + 1
            payload = next(datagrams, None)
            if payload is None:
                raise TimeoutError
            now += 10
            return payload, ("192.0.2.11", 61500)

    udp = ReceiverSocket()
    monkeypatch.setattr(lab.socket, "socket", lambda *_args: udp)
    monkeypatch.setattr(lab.time, "monotonic_ns", lambda: now)
    readiness = []
    receiver = lab.receive_trial(
        bind="192.0.2.10",
        port=_PORT,
        run_id=_ID,
        packets=3,
        payload_bytes=_PAYLOAD,
        timeout=2,
        on_ready=lambda ip, port: readiness.append((ip, port)),
    )
    assert readiness == [("192.0.2.10", _PORT)]
    assert receiver["status"] == "timeout"
    assert [record["sequence"] for record in receiver["records"]] == [2, 0]
    assert [record["receive_ns"] for record in receiver["records"]] == [1040, 1060]
    assert receiver["ignored_datagrams"] == {
        "unexpected_size": 1,
        "other_run_or_protocol": 1,
        "unexpected_sequence": 1,
        "duplicate_sequence": 1,
    }


def test_receiver_excludes_reads_past_deadline(monkeypatch):
    now = 1000

    class ReceiverSocket(_Socket):
        def recvfrom(self, _buffer_size):
            nonlocal now
            now += 2_000_000_001
            return _datagram(0, 100), ("192.0.2.11", 61500)

    monkeypatch.setattr(lab.socket, "socket", lambda *_args: ReceiverSocket())
    monkeypatch.setattr(lab.time, "monotonic_ns", lambda: now)
    receiver = lab.receive_trial(
        bind="192.0.2.10", port=_PORT, run_id=_ID, packets=1, payload_bytes=_PAYLOAD, timeout=2
    )
    assert receiver["status"] == "timeout"
    assert receiver["records"] == []
    assert receiver["ignored_datagrams"] == {"late_arrival": 1}


def test_same_linux_clock_accepts_distinct_namespaces_with_equal_offsets():
    other = {**_CLOCK, "time_namespace": "time:[4026531835]"}
    assert lab._same_linux_clock(_CLOCK, other)


def test_same_linux_clock_rejects_different_offsets():
    other = {**_CLOCK, "time_namespace_offsets": {"monotonic": [1, 0], "boottime": [0, 0]}}
    assert not lab._same_linux_clock(_CLOCK, other)


def test_summary_reconciles_delay_rates_and_submission_based_loss(sender):
    sent = sender["records"]
    receiver = {
        "schema_version": lab.SCHEMA_VERSION,
        "role": "receiver",
        "config": {"run_id": _ID, "port": _PORT, "packets": 6, "payload_bytes": _PAYLOAD},
        "clock": dict(_CLOCK),
        "records": [
            {"sequence": sent[0]["sequence"], "send_ns": sent[0]["send_ns"], "receive_ns": 10_000_300},
            {"sequence": sent[2]["sequence"], "send_ns": sent[2]["send_ns"], "receive_ns": 15_000_700},
            {"sequence": 4, "send_ns": 14_200_000, "receive_ns": 14_200_100},
        ],
        "status": "timeout",
        "ignored_datagrams": {"duplicate_sequence": 1},
    }
    summary = lab.summarize_trial(sender, receiver)
    assert summary["clock_compatibility"] == "verified_linux_boot_and_time_namespace"
    assert summary["one_way_delay_ns"] == {
        "count": 2,
        "min": 300,
        "mean": 500,
        "p50": 300,
        "p95": 700,
        "p99": 700,
        "max": 700,
    }
    assert summary["traffic"]["send_to_receive_loss_fraction"] == pytest.approx(1 / 3)
    assert summary["traffic"]["sent_not_received"] == 1
    assert summary["traffic"]["unmatched_receive_packets"] == 1
    assert summary["traffic"]["duplicate_receive_packets"] == 1
    assert summary["sender"]["spacing_ns"]["min"] == 1_800_000
    assert summary["sender"]["udp_payload_bps"] == pytest.approx(1600 / 0.005)
    assert summary["receiver"]["estimated_ipv4_bps"] == pytest.approx(1024 / 0.0050004)

    receiver["records"][0]["receive_ns"] = 9_999_999
    invalid_timing = lab.summarize_trial(sender, receiver)
    assert invalid_timing["clock_compatibility"] == "invalid_event_order"
    assert invalid_timing["one_way_delay_ns"] is None
    assert invalid_timing["traffic"]["negative_delay_records"] == 1

    receiver["records"][0]["receive_ns"] = 10_000_300
    receiver["clock"]["time_namespace_offsets"] = None
    unverified = lab.summarize_trial(sender, receiver)
    assert unverified["one_way_delay_ns"] is None
    assert unverified["clock_compatibility"] == "unverified"
    assert unverified["traffic"]["send_to_receive_loss_fraction"] == pytest.approx(1 / 3)
    receiver["config"]["port"] += 1
    with pytest.raises(ValueError, match="different trials"):
        lab.summarize_trial(sender, receiver)
