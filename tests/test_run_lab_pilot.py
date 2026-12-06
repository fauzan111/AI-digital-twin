import struct
import subprocess

from scripts import run_lab_pilot


def test_capture_spacing_uses_original_ethernet_frame_sizes(tmp_path):
    capture = tmp_path / "upstream.pcap"
    global_header = struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 128, 1)
    records = (
        struct.pack("<IIII", 1, offset, 128, 1042) + bytes(128)
        for offset in (0, 1000, 3000)
    )
    capture.write_bytes(global_header + b"".join(records))

    assert run_lab_pilot.summarize_capture(capture) == {
        "frames": 3,
        "original_ethernet_frame_sizes_bytes": [1042],
        "spacing_ns": {"p50": 1_500_000, "p95": 2_000_000},
        "ethernet_capture_bps": 2 * 1042 * 8e9 / 3_000_000,
    }


def test_preflight_reports_docker_blocker_without_checking_images(monkeypatch):
    calls = []
    monkeypatch.setenv("DOCKER_HOST", "unix:///var/run/docker.sock")
    monkeypatch.delenv("DOCKER_CONTEXT", raising=False)

    def deny_socket(*args, **kwargs):
        calls.append(args[0][1])
        return subprocess.CompletedProcess(args[0], 1, stdout="", stderr="permission denied")

    monkeypatch.setattr(run_lab_pilot.subprocess, "run", deny_socket)
    result = run_lab_pilot.preflight()
    assert result["status"] == "blocked"
    assert result["measurements"] is False
    assert "permission denied" in result["reason"]
    assert calls == ["info"]


def test_trial_gate_allows_loss_but_flags_missing_measurements():
    application = {
        "sender_status": "complete",
        "receiver_status": "timeout",
        "one_way_delay_ns": {"count": 1},
        "traffic": {
            "send_failed_packets": 0, "matched_packets": 1, "negative_delay_records": 0, "sent_packets": 2,
        },
    }
    capture = {"spacing_ns": {"p50": 500}, "frames": 2, "original_ethernet_frame_sizes_bytes": [1042]}
    assert not run_lab_pilot._trial_issues(application, capture, [{}])

    application["sender_status"] = "send_error"
    application["one_way_delay_ns"] = None
    capture["spacing_ns"] = None
    assert len(run_lab_pilot._trial_issues(application, capture, [])) == 4
