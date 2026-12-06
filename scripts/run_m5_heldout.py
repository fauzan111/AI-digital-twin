"""Prepare the preregistered M5 schedule or collect its five held-out blocks."""

import argparse
import copy
import fcntl
import hashlib
import json
import platform
import subprocess
from pathlib import Path

import torch
from run_lab_pilot import SERIALIZATION, _save, preflight, run_pilot

from twin.train import load_checkpoint
from twin.whatif import ConstantTraffic, DirectedLink, Flow, QueueConfig, Scenario, scenario_to_tensors

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "checkpoints" / "m3-full.pt"
CHECKPOINT_SHA256 = "29eacd5a27b6308fd81cb5de65445875854d6a9093c1547423f06373b4e025df"
SCHEDULE_SEED = 20261206
SCENARIO_ID = "bottleneck_fifo_5flow_v1"
LOAD_BITS_PER_NATIVE = {"low": 400, "mid": 2_000, "near": 3_600}
_PROTOCOL = "m5-heldout-v1"
_LOAD_ORDERS = (
    ("near", "low", "mid"),
    ("low", "mid", "near"),
    ("mid", "low", "near"),
    ("mid", "near", "low"),
    ("low", "near", "mid"),
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _scenario(load: str, rates: list[float] | None = None) -> Scenario:
    bit_rates = rates if rates is not None else [LOAD_BITS_PER_NATIVE[load]] * 5
    if len(bit_rates) != 5 or any(not 0 < rate < float("inf") for rate in bit_rates):
        raise ValueError("A held-out scenario requires five finite positive stream rates")
    link = DirectedLink(
        src="router",
        dst="receiver",
        capacity_bits_per_time_unit=20_000,
        scheduling_policy="FIFO",
        queues=(QueueConfig(buffer_bits=31_200, tos=(0,)),),
    )
    flows = tuple(
        Flow(
            id=f"stream-{stream}",
            src="router",
            dst="receiver",
            route=("router", "receiver"),
            traffic=ConstantTraffic(bit_rate=rate, packet_size_bits=1_040),
            tos=0,
        )
        for stream, rate in enumerate(bit_rates, start=1)
    )
    return Scenario(
        units="native",
        routing_policy="shortest_path",
        nodes=("router", "receiver"),
        links=(link,),
        flows=flows,
    )


def _target_predictions() -> dict:
    model, _ = load_checkpoint(CHECKPOINT, device="cpu")
    model.eval()
    predictions = {}
    with torch.inference_mode():
        for load in LOAD_BITS_PER_NATIVE:
            sample = scenario_to_tensors(_scenario(load)).sample
            native = model(sample).tolist()
            predictions[load] = {
                "per_stream_seconds": [float(delay) * 0.1 for delay in native],
                "mean_seconds": float(sum(native) / len(native)) * 0.1,
            }
    return predictions


def _schedule() -> list[dict]:
    return [
        {
            "block_id": f"block-{index:02d}",
            "load_order": list(order),
            "manifest": None,
            "attempts": [],
        }
        for index, order in enumerate(_LOAD_ORDERS, start=1)
    ]


def _code_provenance() -> dict[str, object]:
    paths = {
        "heldout_runner_sha256": Path(__file__).resolve(),
        "pilot_runner_sha256": ROOT / "scripts" / "run_lab_pilot.py",
        "scorer_sha256": ROOT / "scripts" / "score_m5_heldout.py",
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Held-out scripts must be present before plan freeze: {missing}")
    implementations = {
        relative: ROOT / relative
        for relative in (
            "src/twin/model.py",
            "src/twin/whatif.py",
            "src/twin/train.py",
            "src/twin/data.py",
        )
    }
    missing.extend(str(path) for path in implementations.values() if not path.is_file())
    if missing:
        raise FileNotFoundError(f"Held-out implementation files must be present before plan freeze: {missing}")
    return {
        **{key: _sha256(path) for key, path in paths.items()},
        "implementation_sha256": {relative: _sha256(path) for relative, path in implementations.items()},
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
    }


def _frozen_plan_sha256(plan: dict) -> str:
    frozen = copy.deepcopy(plan)
    frozen.pop("frozen_plan_sha256", None)
    for block in frozen["schedule"]["blocks"]:
        for key in ("manifest", "lab_id", "status", "attempts", "error"):
            block.pop(key, None)
    encoded = json.dumps(frozen, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def prepare_plan(path: Path) -> dict:
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(f"Missing frozen checkpoint: {CHECKPOINT}")
    actual_sha = _sha256(CHECKPOINT)
    if actual_sha != CHECKPOINT_SHA256:
        raise RuntimeError(f"Frozen checkpoint SHA-256 mismatch: {actual_sha}")
    plan = {
        "schema_version": 1,
        "experiment": "m5_heldout",
        "protocol_version": _PROTOCOL,
        "scenario_id": SCENARIO_ID,
        "plan_path": str(path.resolve()),
        "code": _code_provenance(),
        "checkpoint": {
            "path": str(CHECKPOINT.relative_to(ROOT)),
            "sha256": actual_sha,
        },
        "scenario": {
            "model_topology": "router-to-receiver bottleneck link only",
            "nodes": ["router", "receiver"],
            "directed_link": {
                "src": "router",
                "dst": "receiver",
                "capacity_bits_per_native_time_unit": 20_000,
                "policy": "FIFO",
                "queue_count": 1,
                "queue_buffer_bits_nominal": 31_200,
                "tos": 0,
                "buffer_mapping_limitation": (
                    "30 admitted netem slots; capture taps cannot separate waiting from in-service occupancy"
                ),
            },
            "flows": 5,
            "traffic": "constant-rate, deterministic 1,040-bit packets, one shared route",
            "per_flow_target_bits_per_native_time_unit": LOAD_BITS_PER_NATIVE,
            "seconds_per_native_time_unit": 0.1,
            "primary_observation": "per-stream router ingress-to-egress pcap mean delay",
            "secondary_observation": "per-stream sender-to-receiver application mean delay",
            "pcap_boundary_limitation": (
                "includes router forwarding and qdisc-path effects; not a pure queue-residence timestamp"
            ),
        },
        "target_input_predictions_seconds": _target_predictions(),
        "acceptance": {
            "rate_relative_error_max": 0.05,
            "aggregate_pacing_p95_relative_error_max": 0.20,
            "clock_alignment_uncertainty_ms_max": 1.0,
            "warmup_seconds": 2,
            "measurement_seconds": 10,
            "minimum_drain_seconds": 0.5,
            "loss_or_capture_drop_allowed": False,
            "invalid_attempts": "retain with reason; do not silently replace or exclude",
        },
        "schedule": {"seed": SCHEDULE_SEED, "blocks": _schedule()},
        "scoring": {
            "primary_model": "frozen RouteNet-Fermi GNN only",
            "per_flow_prediction_input": "observed ingress packets per stream over common 10-second cohort",
            "conversion": "measured Ethernet bits/s * 0.1 seconds/native unit",
            "packet_size_bits": 1_040,
            "prediction_seconds": "model native delay * 0.1",
            "run_unit": "one independently deployed invocation; loads within block are paired",
            "aggregation": "equal flow weight within run, then equal invocation weight within load",
            "uncertainty": "95% percentile bootstrap over independent held-out blocks within load",
        },
    }
    plan["frozen_plan_sha256"] = _frozen_plan_sha256(plan)
    return plan


def collect(path: Path, *, preflight_only: bool = False) -> dict:
    lock_path = path.with_suffix(path.suffix + ".lock")
    with lock_path.open("a+") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another held-out collector is active for {path}") from error
        return _collect_locked(path, preflight_only=preflight_only)


def _collect_locked(path: Path, *, preflight_only: bool = False) -> dict:
    plan = json.loads(path.read_text(encoding="utf-8"))
    if plan.get("experiment") != "m5_heldout" or plan.get("protocol_version") != _PROTOCOL:
        raise ValueError("The plan does not match this held-out protocol")
    if plan.get("frozen_plan_sha256") != _frozen_plan_sha256(plan):
        raise ValueError("The frozen plan content changed after registration")
    if plan.get("code") != _code_provenance():
        raise RuntimeError("A held-out runner or scorer changed after plan preparation")
    if _sha256(CHECKPOINT) != plan["checkpoint"]["sha256"]:
        raise RuntimeError("The checkpoint changed after held-out plan preparation")
    report = preflight()
    _save(path.parent / "preflight.json", report)
    if report["status"] != "ready" or preflight_only:
        return report

    known_manifests = []
    for manifest_path in path.parent.glob("twin-pilot-*/manifest.json"):
        try:
            candidate = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        experiment = candidate.get("experiment", {})
        if experiment.get("purpose") == "heldout" and experiment.get("protocol_version") == _PROTOCOL:
            known_manifests.append((manifest_path, candidate))

    for block in plan["schedule"]["blocks"]:
        if block["manifest"] is not None:
            continue
        orphaned = sorted([
            (manifest_path, candidate)
            for manifest_path, candidate in known_manifests
            if candidate.get("experiment", {}).get("block_id") == block["block_id"]
        ], key=lambda item: item[0].as_posix())
        if orphaned:
            manifest_path, candidate = orphaned[0]
            relative = manifest_path.relative_to(path.parent.resolve()).as_posix()
            block["manifest"] = relative
            block["lab_id"] = candidate.get("lab")
            for attempt_path, attempt in orphaned:
                attempt_relative = attempt_path.relative_to(path.parent.resolve()).as_posix()
                block["attempts"].append(
                    {"manifest": attempt_relative, "status": attempt.get("status", "unknown")}
                )
            block["status"] = (
                candidate.get("status", "unknown") if len(orphaned) == 1 else "ambiguous_attempts"
            )
            if len(orphaned) > 1:
                block["error"] = "Multiple orphan manifests exist for one preregistered block"
            _save(path, plan)
            continue
        metadata = {
            "purpose": "heldout",
            "protocol_version": _PROTOCOL,
            "block_id": block["block_id"],
            "load_order": block["load_order"],
            "schedule_seed": plan["schedule"]["seed"],
            "checkpoint_sha256": plan["checkpoint"]["sha256"],
            "scenario_id": SCENARIO_ID,
            "frozen_plan_sha256": plan["frozen_plan_sha256"],
        }
        try:
            manifest_path = run_pilot(
                path.parent,
                report,
                profile=SERIALIZATION,
                trial_order=tuple(block["load_order"]),
                include_diagnostics=False,
                run_metadata=metadata,
            )
        except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as error:
            new_manifests = []
            for candidate_path in path.parent.glob("twin-pilot-*/manifest.json"):
                if any(candidate_path == prior_path for prior_path, _ in known_manifests):
                    continue
                try:
                    candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                if candidate.get("experiment", {}).get("block_id") == block["block_id"]:
                    new_manifests.append((candidate_path, candidate))
            block["error"] = str(error)
            if new_manifests:
                manifest_path, candidate = new_manifests[-1]
                relative = manifest_path.relative_to(path.parent.resolve()).as_posix()
                block["manifest"] = relative
                block["lab_id"] = candidate.get("lab")
                block["status"] = candidate.get("status", "failed")
                block["attempts"].append({"manifest": relative, "status": block["status"]})
            _save(path, plan)
            continue
        candidate = json.loads(manifest_path.read_text(encoding="utf-8"))
        relative = manifest_path.relative_to(path.parent.resolve()).as_posix()
        block["manifest"] = relative
        block["lab_id"] = candidate["lab"]
        block["status"] = candidate["status"]
        block["attempts"].append({"manifest": relative, "status": candidate["status"]})
        _save(path, plan)
    return plan


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true", help="Create and save the frozen held-out plan")
    mode.add_argument("--live", action="store_true", help="Execute remaining pre-registered held-out blocks")
    mode.add_argument("--preflight", action="store_true", help="Check Docker without running measurements")
    parser.add_argument("--plan", type=Path, default=Path("runs/m5-heldout/plan.json"))
    args = parser.parse_args()
    path = args.plan.resolve()
    if args.prepare or not (args.live or args.preflight):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite an existing frozen plan: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        _save(path, prepare_plan(path))
        print(path)
        return 0
    result = collect(path, preflight_only=args.preflight or not args.live)
    print(json.dumps(result, indent=2, allow_nan=False))
    if args.preflight or not args.live:
        return int(result.get("status") != "ready")
    return int(any(block.get("status") != "completed" for block in result["schedule"]["blocks"]))


if __name__ == "__main__":
    raise SystemExit(main())
