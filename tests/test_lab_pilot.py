import importlib.util
import json
import struct
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from uuid import UUID

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_lab_pilot.py"
_SPEC = importlib.util.spec_from_file_location("run_lab_pilot", _SCRIPT)
pilot = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = pilot
_SPEC.loader.exec_module(pilot)


def test_clock_verification_accepts_offset_dictionaries_and_rejects_missing_or_different_values():
    clock = {"boot_id": "boot-fixture", "time_namespace_offsets": {"monotonic": [0, 0], "boottime": [0, 0]}}
    clocks = {role: deepcopy(clock) for role in pilot.NODES}
    pilot._verify_clocks(clocks)
    for value in (None, {}, "", {"monotonic": [1, 0], "boottime": [0, 0]}):
        clocks["receiver"]["time_namespace_offsets"] = value
        with pytest.raises(RuntimeError, match="time_namespace_offsets"):
            pilot._verify_clocks(clocks)
    with pytest.raises(RuntimeError, match="boot_id"):
        pilot._verify_clocks({})


def test_preflight_reports_socket_failure_without_deployment(monkeypatch, tmp_path):
    calls = []

    def docker(*args, **_kwargs):
        calls.append(args)
        if args[0] == "context":
            return subprocess.CompletedProcess(args, 0, stdout="unix:///fixture.sock\n")
        raise RuntimeError("permission denied at fixture.sock")

    monkeypatch.delenv("DOCKER_HOST", raising=False)
    monkeypatch.setattr(pilot, "_docker", docker)
    monkeypatch.setattr("sys.argv", ["run_lab_pilot.py", "--preflight", "--output", str(tmp_path)])
    assert pilot.main() == 2
    report = json.loads((tmp_path / "preflight.json").read_text())
    assert report["status"] == "blocked" and report["measurements"] is False
    assert "permission denied" in report["reason"]
    assert [call[0] for call in calls] == ["context", "info"]


def test_capture_uses_original_frame_sizes_and_rejects_truncation(tmp_path):
    path = tmp_path / "upstream.pcap"
    header = struct.pack("<IHHIIII", 0xA1B2C3D4, 2, 4, 0, 0, 128, 1)
    frames = b"".join(
        struct.pack("<IIII", 1, usec, 64, pilot.PAYLOAD_BYTES + 42) + bytes(64) for usec in (0, 1000, 3000)
    )
    path.write_bytes(header + frames)
    result = pilot.summarize_capture(path)
    assert result["frames"] == 3
    assert result["original_ethernet_frame_sizes_bytes"] == [1042]
    assert result["spacing_ns"] == {"p50": 1_500_000, "p95": 2_000_000}
    assert result["ethernet_capture_bps"] == pytest.approx(2 * 1042 * 8 / 0.003)
    path.write_bytes(header + frames[:-1])
    with pytest.raises(ValueError, match="frame lengths"):
        pilot.summarize_capture(path)


def test_trial_quality_rejects_unusable_measurements_but_allows_path_loss():
    application = {
        "sender_status": "complete",
        "receiver_status": "timeout",
        "one_way_delay_ns": {"count": 8},
        "traffic": {
            "send_failed_packets": 0,
            "matched_packets": 8,
            "negative_delay_records": 0,
            "sent_packets": 10,
        },
    }
    capture = {"spacing_ns": {"p50": 1000}, "frames": 10, "original_ethernet_frame_sizes_bytes": [1042]}
    assert pilot._trial_issues(application, capture, [{}]) == []
    for key, value in (("sender_status", "send_error"), ("one_way_delay_ns", None)):
        invalid = deepcopy(application)
        invalid[key] = value
        assert pilot._trial_issues(invalid, capture, [{}])
    invalid = deepcopy(application)
    invalid["traffic"]["matched_packets"] = 0
    assert pilot._trial_issues(invalid, capture, [{}])
    invalid = dict(capture, frames=0)
    assert pilot._trial_issues(application, invalid, [{}])
    assert pilot._trial_issues(application, capture, [])


def test_failed_setup_preserves_evidence_and_cleans_only_owned_lab(monkeypatch, tmp_path):
    actions = []

    def clab(self, action, *options):
        actions.append((self.name, action, options))

    def setup(_self, _image_id):
        raise RuntimeError("fixture cannot verify clocks")

    monkeypatch.setattr(pilot.PilotLab, "clab", clab)
    monkeypatch.setattr(pilot.PilotLab, "setup", setup)
    report = {"images": {pilot.NODE_IMAGE: "sha256:fixture"}}
    with pytest.raises(RuntimeError, match="verify clocks"):
        pilot.run_pilot(tmp_path, report)
    manifests = list(tmp_path.glob("twin-pilot-*/manifest.json"))
    assert len(manifests) == 1
    manifest = json.loads(manifests[0].read_text())
    assert manifest["status"] == "failed"
    assert manifest["cleanup"] == "completed" and manifest["trials"] == []
    assert actions == [(manifest["lab"], "deploy", ()), (manifest["lab"], "destroy", ("--cleanup",))]
    topology = json.loads((manifests[0].parent / "pilot.clab.yml").read_text())
    assert topology["name"] == manifest["lab"]
    assert topology["topology"]["defaults"]["labels"]["org.twin.pilot"] == manifest["lab"]


def test_invalid_trial_prevents_completed_manifest(monkeypatch, tmp_path):
    monkeypatch.setattr(pilot.PilotLab, "clab", lambda *_args: None)
    monkeypatch.setattr(pilot.PilotLab, "setup", lambda *_args: {})
    monkeypatch.setattr(pilot, "_trial", lambda _lab, label, *_args: {"case": label, "status": "invalid"})
    path = pilot.run_pilot(tmp_path, {"images": {pilot.NODE_IMAGE: "sha256:fixture"}})
    manifest = json.loads(path.read_text())
    assert manifest["status"] == "invalid" and manifest["cleanup"] == "completed"
    assert manifest["time_conversion"] == "pending_calibration"


def test_serialization_profile_has_explicit_fixed_packet_limit_and_rate_command(tmp_path, monkeypatch):
    profile = pilot.SERIALIZATION
    assert profile.frame_bytes == 130
    assert profile.packet_limit == 30
    assert profile.serialization_ns == 5_200_000
    lab = pilot.PilotLab(tmp_path)
    lab.profile = profile
    commands = []
    monkeypatch.setattr(lab, "execute", lambda *args: commands.append(args))
    lab.shape()
    assert commands == [
        (
            "router",
            "tc",
            "qdisc",
            "replace",
            "dev",
            "eth2",
            "root",
            "handle",
            "10:",
            "netem",
            "limit",
            "30",
            "rate",
            "200000bit",
            "0",
        )
    ]


def test_single_packet_gate_rejects_tbf_speed_delivery():
    profile = pilot.SERIALIZATION
    sender = {"records": [{"sequence": 0, "send_ns": 10}]}
    receiver = deepcopy(sender)
    application = {
        "sender_status": "complete",
        "receiver_status": "complete",
        "traffic": {
            "send_failed_packets": 0,
            "matched_packets": 1,
            "negative_delay_records": 0,
            "sent_packets": 1,
        },
        "one_way_delay_ns": {"min": 5_200_000},
    }
    upstream = {
        "frames": 1,
        "spacing_ns": None,
        "original_ethernet_frame_sizes_bytes": [130],
        "ethernet_capture_bps": None,
        "probes": {0: (10, 100)},
        "kernel_drops": 0,
        "unrecognized_frames": 0,
        "duplicate_probe_frames": 0,
    }
    downstream = deepcopy(upstream)
    downstream["probes"] = {0: (10, 5_200_100)}
    issues, evidence = pilot._serialization_checks(
        "single_packet", 13438, profile, application, upstream, downstream, sender, receiver, []
    )
    assert issues == [] and evidence["matched_probe_delay_ns"]["min"] == 5_200_000
    downstream["probes"] = {0: (10, 100_100)}
    issues, _ = pilot._serialization_checks(
        "single_packet", 13438, profile, application, upstream, downstream, sender, receiver, []
    )
    assert any("serialization lower bound" in issue for issue in issues)
    downstream["probes"] = {0: (10, 50_000_100)}
    issues, _ = pilot._serialization_checks(
        "single_packet", 13438, profile, application, upstream, downstream, sender, receiver, []
    )
    assert any("upper bound" in issue for issue in issues)


def test_service_train_uses_median_backlogged_spacing_with_per_packet_delay_gate():
    count = 16
    sender_records = [{"sequence": seq, "send_ns": seq * 1_000_000} for seq in range(count)]
    receiver_records = deepcopy(sender_records)
    application = {
        "sender_status": "complete",
        "receiver_status": "complete",
        "traffic": {
            "send_failed_packets": 0,
            "matched_packets": count,
            "negative_delay_records": 0,
            "sent_packets": count,
        },
        "one_way_delay_ns": {"min": 5_300_000},
    }
    upstream_probes = {seq: (seq * 1_000_000, seq * 1_000_000 + 100) for seq in range(count)}
    egress_times = [5_300_000]
    egress_times.extend(egress_times[-1] + gap for gap in [4_358_000, *([5_200_000] * (count - 2))])
    downstream_probes = {seq: (seq * 1_000_000, egress_times[seq]) for seq in range(count)}
    capture = {
        "frames": count,
        "spacing_ns": {"p50": 5_200_000},
        "original_ethernet_frame_sizes_bytes": [pilot.SERIALIZATION.frame_bytes],
        "ethernet_capture_bps": 744_799,
        "probes": upstream_probes,
        "kernel_drops": 0,
        "unrecognized_frames": 0,
        "duplicate_probe_frames": 0,
    }
    downstream = deepcopy(capture)
    downstream["probes"] = downstream_probes
    issues, evidence = pilot._serialization_checks(
        "service_train",
        500_000,
        pilot.SERIALIZATION,
        application,
        capture,
        downstream,
        {"records": sender_records},
        {"records": receiver_records},
        [],
    )
    assert issues == []
    assert evidence["minimum_backlogged_egress_spacing_ns"] == 4_358_000
    assert evidence["median_backlogged_egress_spacing_ns"] == 5_200_000


def test_capture_matches_probe_identity_inside_ethernet_ipv4_udp(tmp_path):
    run = UUID("9269b1bb-8cbd-4895-98c5-aaecbbacbf65")
    frame = bytearray(128)
    frame[12:15] = bytes.fromhex("080045")
    frame[23] = 17
    struct.pack_into("!4s16sIQ", frame, 42, b"TWN1", run.bytes, 7, 12345)
    path = tmp_path / "probe.pcap"
    path.write_bytes(
        struct.pack("<IHHIIII", 0xA1B2C3D4, 2, 4, 0, 0, 128, 1)
        + struct.pack("<IIII", 1, 2000, len(frame), len(frame))
        + frame
    )
    capture = pilot.summarize_capture(path, probe_run=run)
    assert capture["probes"] == {7: (12345, 1_002_000_000)}
    assert capture["unrecognized_frames"] == capture["duplicate_probe_frames"] == 0


def test_common_ingress_cohort_retains_late_delivery_and_stage_losses():
    streams = [{"id": i + 1, "source_port": 40000 + i, "phase_ns": i * 200_000_000} for i in range(5)]
    times = {seq: seq * 200_000_000 for seq in range(16)}
    sender = {
        "config": {
            "streams": streams,
            "slot_period_ns": 10**9,
            "payload_bytes": 88,
            "per_stream_payload_bps": 704,
            "window": {"measurement_start_ns": 10**9, "measurement_end_ns": 3 * 10**9},
        },
        "clock_anchors": [{"monotonic_ns": 0, "realtime_ns": 10**10, "read_span_ns": 10}] * 2,
        "records": [
            {
                "sequence": seq,
                "send_ns": stamp,
                "scheduled_ns": stamp,
                "stream_id": seq % 5 + 1,
                "source_port": 40000 + seq % 5,
            }
            for seq, stamp in times.items()
        ],
    }
    upstream = {
        "probes": {seq: (stamp, stamp + 10**10) for seq, stamp in times.items()},
        "probe_ports": {seq: 40000 + seq % 5 for seq in times},
    }
    downstream = deepcopy(upstream)
    downstream["probes"] = {
        seq: (stamp, stamp + 10**10 + 300_000_000) for seq, stamp in times.items() if seq != 6
    }
    receiver = {
        "records": [
            {**record, "receive_ns": record["send_ns"] + 310_000_000}
            for record in sender["records"]
            if record["sequence"] not in (6, 8)
        ]
    }
    issues, result = pilot._cohort_checks(sender, receiver, upstream, downstream, 130)
    assert issues == []
    assert result["aggregate"]["ingress_packets"] == 10
    assert result["aggregate"]["missing_from_router_egress"] == 1
    assert result["aggregate"]["missing_after_router_egress"] == 1
    assert result["streams"]["5"]["delivered_packets"] == 2  # Includes delivery after window end.


def test_counter_gate_counts_non_probe_frames_and_rejects_nonempty_drain():
    before = {
        "router_realtime_start_ns": 0,
        "router_realtime_end_ns": 1,
        "qdisc": [{"handle": "10:", "packets": 5, "bytes": 650, "drops": 0}],
    }
    after = {
        "router_realtime_start_ns": 10,
        "router_realtime_end_ns": 11,
        "qdisc": [{"handle": "10:", "packets": 8, "bytes": 974, "drops": 1, "backlog": 0, "qlen": 0}],
    }
    observed = {"frames": 2, "background": [(3, 64), (12, 72)]}
    issues, report = pilot._counter_checks(before, after, observed, 130)
    assert issues == []
    assert report["non_probe_packets_in_counter_window"] == 1
    assert report["delta"] == {"packets": 3, "bytes": 324, "drops": 1}
    after["qdisc"][0]["backlog"] = 130
    assert pilot._counter_checks(before, after, observed, 130)[0]


def test_queue_fill_reconciles_expected_drops_and_reports_distinct_peaks():
    profile = pilot.SERIALIZATION
    upstream = {
        "probes": {seq: (seq, seq * 100_000) for seq in range(36)},
        "ethernet_capture_bps": 10_400_000,
        "background": [],
    }
    downstream = {
        "probes": {seq: (seq, (seq + 1) * 5_200_000) for seq in range(30)},
        "background": [],
    }
    before = {"qdisc": [{"handle": "10:", "backlog": 0, "qlen": 0}]}
    during = [{"qdisc": [{"handle": "10:", "qlen": 20}]}]
    counters = {"delta": {"drops": 6}}
    args = (profile, upstream, downstream, before, counters, during)
    issues, evidence = pilot._queue_fill_checks(*args)
    assert issues == []
    assert evidence["netem_drop_delta"] == 6
    assert evidence["raw_ingress_minus_egress_peak"] == {
        "lower_packets": 36,
        "upper_packets": 36,
        "final_packets": 6,
    }
    assert evidence["admitted_probe_in_system_peak_estimate"] == {
        "lower_packets": 30,
        "upper_packets": 30,
        "final_packets": 0,
    }
    assert evidence["sampled_max_qdisc_qlen"] == 20
    assert evidence["waiting_vs_in_service"] == "unresolved"
    counters["delta"]["drops"] = 0
    assert any("positive netem drops" in issue for issue in pilot._queue_fill_checks(*args)[0])


def test_equal_pcap_timestamps_bound_in_system_peak():
    assert pilot._outstanding_peak([0, 1000], [1000, 2000]) == {
        "lower_packets": 1,
        "upper_packets": 2,
        "final_packets": 0,
    }


def test_multistream_router_evidence_survives_downstream_loss():
    sender = {
        "config": {"streams": [{"id": 1, "source_port": 40000}]},
        "records": [{"sequence": seq, "send_ns": seq * 10_000_000} for seq in range(2)],
    }
    upstream = {
        "frames": 2,
        "spacing_ns": {"p50": 10_000_000},
        "original_ethernet_frame_sizes_bytes": [130],
        "ethernet_capture_bps": 104_000,
        "kernel_drops": 0,
        "unrecognized_frames": 0,
        "duplicate_probe_frames": 0,
        "probes": {0: (0, 100), 1: (10_000_000, 10_000_100)},
        "probe_ports": {0: 40000, 1: 40000},
    }
    downstream = {**upstream, "probes": {0: (0, 5_200_100), 1: (10_000_000, 15_200_100)}}
    receiver = {"records": [{"sequence": 0, "send_ns": 0, "source_port": 40000}]}
    application = {
        "sender_status": "complete",
        "receiver_status": "timeout",
        "one_way_delay_ns": {"min": 5_200_000},
        "traffic": {
            "send_failed_packets": 0,
            "matched_packets": 1,
            "negative_delay_records": 0,
            "sent_packets": 2,
        },
    }
    args = ("low", 13540, pilot.SERIALIZATION, application, upstream, downstream, sender, receiver, [{}])
    issues, evidence = pilot._serialization_checks(*args)
    assert issues == [] and evidence["matched_probe_delay_ns"]["count"] == 2
    receiver["records"][0]["source_port"] = 40001
    assert any("identities did not reconcile" in issue for issue in pilot._serialization_checks(*args)[0])
    receiver["records"] = []
    application["traffic"]["matched_packets"] = 0
    application["one_way_delay_ns"] = {"min": None, "count": 0}
    assert pilot._serialization_checks(*args)[0] == []
