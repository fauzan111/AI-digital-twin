"""Prepare or execute one preregistered M5 low-load completion attempt."""

import argparse
import fcntl
import hashlib
import json
import platform
import subprocess
from dataclasses import replace
from pathlib import Path

import torch
from run_lab_pilot import SERIALIZATION, _save, preflight, run_pilot

ROOT = Path(__file__).resolve().parents[1]
PARENT_PLAN = ROOT / "runs" / "m5-heldout" / "plan.json"
PARENT_RESULTS = ROOT / "runs" / "m5-heldout" / "results.json"
CHECKPOINT = ROOT / "checkpoints" / "m3-full.pt"
CHECKPOINT_SHA256 = "29eacd5a27b6308fd81cb5de65445875854d6a9093c1547423f06373b4e025df"
SCENARIO_ID = "bottleneck_fifo_5flow_v1"
PROTOCOL = "m5-heldout-low-supp-v1"
ATTEMPT_ID = "low-supplement-01"
MINIMUM_ROUTER_DELAY_NS = 4_680_000


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parent_plan() -> tuple[dict, str]:
    plan = json.loads(PARENT_PLAN.read_text(encoding="utf-8"))
    if plan.get("experiment") != "m5_heldout" or plan.get("scenario_id") != SCENARIO_ID:
        raise ValueError("The parent held-out plan is not the expected M5 experiment")
    if _sha256(CHECKPOINT) != CHECKPOINT_SHA256 or plan["checkpoint"].get("sha256") != CHECKPOINT_SHA256:
        raise ValueError("The frozen M3 checkpoint hash does not match the parent plan")
    from run_m5_heldout import _frozen_plan_sha256

    if plan.get("frozen_plan_sha256") != _frozen_plan_sha256(plan):
        raise ValueError("The parent plan changed after held-out collection")
    return plan, _sha256(PARENT_PLAN)


def _code_provenance() -> dict:
    paths = {
        "supplement_runner_sha256": Path(__file__).resolve(),
        "supplement_scorer_sha256": ROOT / "scripts" / "score_m5_low_supplement.py",
        "pilot_runner_sha256": ROOT / "scripts" / "run_lab_pilot.py",
    }
    implementations = {
        relative: ROOT / relative
        for relative in (
            "scripts/run_m5_heldout.py",
            "scripts/score_m5_heldout.py",
            "src/twin/model.py",
            "src/twin/whatif.py",
            "src/twin/train.py",
            "src/twin/data.py",
        )
    }
    missing = [str(path) for path in (*paths.values(), *implementations.values()) if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Supplement code files must exist before plan freeze: {missing}")
    return {
        **{key: _sha256(path) for key, path in paths.items()},
        "implementation_sha256": {
            relative: _sha256(path) for relative, path in implementations.items()
        },
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
    }


def _frozen_plan_sha256(plan: dict) -> str:
    frozen = dict(plan)
    frozen.pop("frozen_plan_sha256", None)
    attempt = dict(frozen["attempt"])
    attempt.pop("manifest", None)
    attempt.pop("status", None)
    attempt.pop("lab_id", None)
    attempt.pop("attempts", None)
    attempt.pop("error", None)
    frozen["attempt"] = attempt
    payload = json.dumps(frozen, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()


def prepare_plan(path: Path) -> dict:
    parent, parent_file_hash = _parent_plan()
    if not PARENT_RESULTS.is_file():
        raise FileNotFoundError(f"Missing original held-out result report: {PARENT_RESULTS}")
    parent_results = json.loads(PARENT_RESULTS.read_text(encoding="utf-8"))
    if (
        Path(parent_results.get("plan", "")).resolve() != PARENT_PLAN.resolve()
        or parent_results.get("checkpoint", {}).get("sha256") != CHECKPOINT_SHA256
        or parent_results.get("loads", {}).get("low", {}).get("scored_invocations") != 4
    ):
        raise ValueError("Original held-out results do not match the reviewed four-run low-load cohort")
    low_rate = next(rate for label, rate, _ in SERIALIZATION.trials if label == "low")
    return {
        "schema_version": 1,
        "experiment": "m5_low_supplement",
        "protocol_version": PROTOCOL,
        "scenario_id": SCENARIO_ID,
        "plan_path": str(path.resolve()),
        "parent_plan": str(PARENT_PLAN.relative_to(ROOT)),
        "parent_plan_sha256": parent["frozen_plan_sha256"],
        "parent_plan_file_sha256": parent_file_hash,
        "parent_results_sha256": _sha256(PARENT_RESULTS),
        "checkpoint": {
            "path": str(CHECKPOINT.relative_to(ROOT)),
            "sha256": CHECKPOINT_SHA256,
        },
        "code": _code_provenance(),
        "scenario": {
            "load": "low",
            "aggregate_utilization_target": 0.1,
            "flows": 5,
            "per_flow_target_bits_per_native_time_unit": 400,
            "per_stream_udp_payload_bps": low_rate,
            "capacity_bits_per_native_time_unit": 20_000,
            "packet_size_bits": 1_040,
            "seconds_per_native_time_unit": 0.1,
            "queue_buffer_bits_nominal": 31_200,
            "queue_semantics_limitation": "30 admitted slots; waiting-versus-service occupancy unresolved",
            "primary_observation": "per-stream router ingress-to-egress pcap mean delay",
            "secondary_observation": "per-stream sender-to-receiver application mean delay",
        },
        "acceptance": {
            "rate_relative_error_max": 0.05,
            "pacing_p95_relative_error_max": 0.20,
            "clock_alignment_uncertainty_ms_max": 1.0,
            "serialization_minimum_fraction": 0.9,
            "minimum_router_ingress_to_egress_delay_ns": MINIMUM_ROUTER_DELAY_NS,
            "minimum_delay_basis": "90% of expected 5.200 ms serialization; explicit for this supplement",
            "zero_losses_required": True,
            "complete_capture_and_cleanup_required": True,
            "attempts": 1,
            "if_invalid": "retain evidence and stop; no silent replacement or threshold change",
            "windows": {"warmup_seconds": 2, "measurement_seconds": 10, "drain_seconds": 0.5},
        },
        "scoring": {
            "use_actual_per_stream_ingress_rate": True,
            "primary_model": "frozen RouteNet-Fermi GNN only",
            "packet_size_bits": 1_040,
            "bootstrap_unit": "independent invocation",
            "combine_with_original": "only if this supplement is valid; original plan/results remain unchanged",
        },
        "attempt": {
            "attempt_id": ATTEMPT_ID,
            "manifest": None,
            "status": "not_run",
            "attempts": [],
        },
    }


def _save_attempt(plan_path: Path, plan: dict, manifest_path: Path, manifest: dict) -> None:
    relative = manifest_path.relative_to(plan_path.parent.resolve()).as_posix()
    plan["attempt"]["manifest"] = relative
    plan["attempt"]["lab_id"] = manifest.get("lab")
    plan["attempt"]["status"] = manifest.get("status", "unknown")
    plan["attempt"]["attempts"].append({"manifest": relative, "status": plan["attempt"]["status"]})
    _save(plan_path, plan)


def collect(plan_path: Path, *, preflight_only: bool = False) -> dict:
    lock_path = plan_path.with_suffix(plan_path.suffix + ".lock")
    with lock_path.open("a+") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another low-load supplement process is active for {plan_path}") from error
        return _collect_locked(plan_path, preflight_only=preflight_only)


def _collect_locked(plan_path: Path, *, preflight_only: bool = False) -> dict:
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if plan.get("experiment") != "m5_low_supplement" or plan.get("protocol_version") != PROTOCOL:
        raise ValueError("This is not the preregistered low-load supplement plan")
    if plan.get("frozen_plan_sha256") != _frozen_plan_sha256(plan):
        raise ValueError("The supplement plan changed after registration")
    if plan.get("code") != _code_provenance():
        raise RuntimeError("Supplement runner, scorer, model, or runtime changed after plan preparation")
    parent, parent_file_hash = _parent_plan()
    if parent_file_hash != plan.get("parent_plan_file_sha256"):
        raise RuntimeError("The original held-out plan differs from the frozen supplement parent")
    if parent["frozen_plan_sha256"] != plan.get("parent_plan_sha256"):
        raise RuntimeError("The original held-out frozen plan content differs from the supplement parent")
    if _sha256(PARENT_RESULTS) != plan.get("parent_results_sha256"):
        raise RuntimeError("The original held-out results changed after the supplement was registered")
    if plan["attempt"].get("manifest") is not None:
        raise RuntimeError("The single preregistered supplement attempt is already recorded; no automatic retry")

    report = preflight()
    _save(plan_path.parent / "low-supplement-preflight.json", report)
    if report["status"] != "ready" or preflight_only:
        return report

    orphans = []
    for candidate_path in sorted(plan_path.parent.glob("twin-pilot-*/manifest.json")):
        try:
            candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        experiment = candidate.get("experiment", {})
        if experiment.get("attempt_id") == ATTEMPT_ID and experiment.get("purpose") == "heldout_low_supplement":
            orphans.append((candidate_path, candidate))
    if orphans:
        if len(orphans) != 1:
            raise RuntimeError("Multiple orphan manifests exist; preserve them and reconcile manually")
        _save_attempt(plan_path, plan, *orphans[0])
        return plan

    low_trial = next(trial for trial in SERIALIZATION.trials if trial[0] == "low")
    profile = replace(SERIALIZATION, trials=(low_trial,))
    metadata = {
        "purpose": "heldout_low_supplement",
        "protocol_version": PROTOCOL,
        "attempt_id": ATTEMPT_ID,
        "parent_plan_sha256": plan["parent_plan_sha256"],
        "parent_plan_file_sha256": plan["parent_plan_file_sha256"],
        "parent_results_sha256": plan["parent_results_sha256"],
        "checkpoint_sha256": plan["checkpoint"]["sha256"],
        "scenario_id": SCENARIO_ID,
        "frozen_plan_sha256": plan["frozen_plan_sha256"],
    }
    try:
        manifest_path = run_pilot(
            plan_path.parent,
            report,
            profile=profile,
            include_diagnostics=False,
            run_metadata=metadata,
        )
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as error:
        matches = []
        for candidate_path in sorted(plan_path.parent.glob("twin-pilot-*/manifest.json")):
            try:
                candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if candidate.get("experiment", {}).get("attempt_id") == ATTEMPT_ID:
                matches.append((candidate_path, candidate))
        if matches:
            _save_attempt(plan_path, plan, *matches[0])
        plan["attempt"]["error"] = str(error)
        _save(plan_path, plan)
        return plan
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    _save_attempt(plan_path, plan, manifest_path, manifest)
    return plan


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true", help="Freeze a one-attempt supplement plan")
    mode.add_argument("--live", action="store_true", help="Run the one preregistered low-load attempt")
    mode.add_argument("--preflight", action="store_true", help="Check Docker without measuring")
    parser.add_argument("--plan", type=Path, default=Path("runs/m5-heldout/low-supplement-plan.json"))
    args = parser.parse_args()
    path = args.plan.resolve()
    if args.prepare or not (args.live or args.preflight):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite an existing supplement plan: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        plan = prepare_plan(path)
        plan["frozen_plan_sha256"] = _frozen_plan_sha256(plan)
        _save(path, plan)
        print(path)
        return 0
    try:
        result = collect(path, preflight_only=args.preflight or not args.live)
    except (FileNotFoundError, OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as error:
        parser.exit(2, f"Low-load supplement stopped: {error}\n")
    print(json.dumps(result, indent=2, allow_nan=False))
    if args.preflight:
        return int(result.get("status") != "ready")
    return int(result.get("attempt", {}).get("status") != "completed")


if __name__ == "__main__":
    raise SystemExit(main())
