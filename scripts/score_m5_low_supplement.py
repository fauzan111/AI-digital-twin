"""Validate and score one preregistered M5 low-load supplement.

This command never edits the original M5 held-out plan or results. It writes a
separate low-supplement report and combines the new observation with the four
previously scored low-load blocks only when every supplement gate passes.

    .venv/bin/python scripts/score_m5_low_supplement.py \
        --plan runs/m5-heldout/low-supplement-plan.json \
        --output runs/m5-heldout/low-supplement-results.json
"""

import argparse
import copy
import hashlib
import json
import math
import platform
import random
import statistics
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
PARENT_PLAN = ROOT / "runs" / "m5-heldout" / "plan.json"
CHECKPOINT_SHA256 = "29eacd5a27b6308fd81cb5de65445875854d6a9093c1547423f06373b4e025df"
SCENARIO_ID = "bottleneck_fifo_5flow_v1"
PROTOCOL_VERSION = "m5-heldout-low-supp-v1"
SUPPLEMENT_ATTEMPT_ID = "low-supplement-01"
LOAD = "low"
STREAM_IDS = (1, 2, 3, 4, 5)
SECONDS_PER_NATIVE = 0.1
CAPACITY_BITS_PER_NATIVE = 20_000
PACKET_BITS = 1_040
BUFFER_BITS = 31_200
EXPECTED_RATE_RELATIVE_ERROR = 0.05
EXPECTED_PACING_P95_RELATIVE_ERROR = 0.20
EXPECTED_CLOCK_UNCERTAINTY_MS = 1.0
EXPECTED_SERIALIZATION_MINIMUM_FRACTION = 0.90
BOOTSTRAP_SEED = 20261206
BOOTSTRAP_DRAWS = 20_000


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot read JSON from {path}: {error}") from error
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object in {path}")
    return value


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _number(value: Any, description: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{description} must be a number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{description} must be finite")
    return result


def _parent_state() -> tuple[dict[str, Any], dict[str, Any], str, str]:
    if not PARENT_PLAN.is_file():
        raise FileNotFoundError(f"Missing frozen parent plan: {PARENT_PLAN}")
    plan = _read_json(PARENT_PLAN)
    if plan.get("schema_version") != 1 or plan.get("experiment") != "m5_heldout":
        raise ValueError("Parent plan is not the frozen m5_heldout schema")
    parent_frozen_hash = plan.get("frozen_plan_sha256")
    if not isinstance(parent_frozen_hash, str) or parent_frozen_hash != _frozen_plan_sha256(plan):
        raise ValueError("The parent held-out plan fingerprint does not match its frozen contents")
    parent_file_hash = _sha256(PARENT_PLAN)
    checkpoint = plan.get("checkpoint")
    code = plan.get("code")
    if not isinstance(checkpoint, dict) or not isinstance(code, dict):
        raise TypeError("Frozen parent plan must contain checkpoint and code objects")
    if plan.get("scenario_id") != SCENARIO_ID or checkpoint.get("sha256") != CHECKPOINT_SHA256:
        raise ValueError("Frozen parent scenario or checkpoint hash changed")
    return plan, checkpoint, parent_frozen_hash, parent_file_hash


def _frozen_plan_sha256(plan: dict[str, Any]) -> str:
    frozen = copy.deepcopy(plan)
    frozen.pop("frozen_plan_sha256", None)
    for block in frozen["schedule"]["blocks"]:
        for key in ("manifest", "lab_id", "status", "attempts", "error"):
            block.pop(key, None)
    encoded = json.dumps(frozen, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _frozen_supplement_sha256(plan: dict[str, Any]) -> str:
    frozen = copy.deepcopy(plan)
    frozen.pop("frozen_plan_sha256", None)
    attempt = dict(frozen["attempt"])
    for key in ("manifest", "status", "lab_id", "attempts", "error"):
        attempt.pop(key, None)
    frozen["attempt"] = attempt
    encoded = json.dumps(frozen, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _current_code_provenance() -> dict[str, Any]:
    files = {
        "supplement_runner_sha256": ROOT / "scripts" / "run_m5_low_supplement.py",
        "supplement_scorer_sha256": Path(__file__).resolve(),
        "pilot_runner_sha256": ROOT / "scripts" / "run_lab_pilot.py",
    }
    implementation = (
        "scripts/run_m5_heldout.py",
        "scripts/score_m5_heldout.py",
        "src/twin/model.py",
        "src/twin/whatif.py",
        "src/twin/train.py",
        "src/twin/data.py",
    )
    actual = {name: _sha256(path) for name, path in files.items()}
    actual["implementation_sha256"] = {
        relative: _sha256(ROOT / relative) for relative in implementation
    }
    actual["python_version"] = platform.python_version()
    actual["torch_version"] = torch.__version__
    return actual


def _check_supplement_plan(
    supplement_plan: dict[str, Any],
    parent_plan: dict[str, Any],
    checkpoint_sha: str,
    parent_hash: str,
    parent_file_hash: str,
    results_hash: str,
) -> tuple[dict[str, Any], str]:
    if (
        supplement_plan.get("schema_version") != 1
        or supplement_plan.get("experiment") != "m5_low_supplement"
        or supplement_plan.get("protocol_version") != PROTOCOL_VERSION
    ):
        raise ValueError("Unsupported low-supplement plan schema or protocol version")
    if supplement_plan.get("scenario_id") != SCENARIO_ID:
        raise ValueError("Supplement scenario does not match the frozen parent scenario")
    scenario = supplement_plan.get("scenario")
    if not isinstance(scenario, dict):
        raise TypeError("Supplement plan must include a scenario object")
    expected_scenario = {
        "load": "low",
        "aggregate_utilization_target": 0.1,
        "flows": 5,
        "per_flow_target_bits_per_native_time_unit": 400,
        "capacity_bits_per_native_time_unit": CAPACITY_BITS_PER_NATIVE,
        "packet_size_bits": PACKET_BITS,
        "seconds_per_native_time_unit": SECONDS_PER_NATIVE,
        "queue_buffer_bits_nominal": BUFFER_BITS,
        "primary_observation": "per-stream router ingress-to-egress pcap mean delay",
        "secondary_observation": "per-stream sender-to-receiver application mean delay",
    }
    if any(scenario.get(key) != expected for key, expected in expected_scenario.items()):
        raise ValueError("Supplement scenario differs from the frozen single-low-load fixture")
    if supplement_plan.get("parent_plan_sha256") != parent_hash:
        raise ValueError("Supplement parent_plan_sha256 differs from the canonical frozen parent fingerprint")
    if supplement_plan.get("parent_plan_file_sha256") != parent_file_hash:
        raise ValueError("Supplement parent_plan_file_sha256 differs from raw parent plan bytes")
    if supplement_plan.get("parent_results_sha256") != results_hash:
        raise ValueError("Original held-out results.json changed after supplement plan freeze")
    if supplement_plan.get("frozen_plan_sha256") != _frozen_supplement_sha256(supplement_plan):
        raise ValueError("Supplement plan fingerprint does not match its frozen contents")
    code = supplement_plan.get("code")
    if not isinstance(code, dict) or code != _current_code_provenance():
        raise ValueError("Supplement runner, scorer, implementation, or runtime hashes changed after plan freeze")
    parent_code = parent_plan.get("code")
    parent_implementation = parent_code.get("implementation_sha256", {}) if isinstance(parent_code, dict) else {}
    supplement_implementation = code.get("implementation_sha256", {})
    inherited_hashes_match = (
        code.get("pilot_runner_sha256") == parent_code.get("pilot_runner_sha256")
        and supplement_implementation.get("scripts/run_m5_heldout.py") == parent_code.get("heldout_runner_sha256")
        and supplement_implementation.get("scripts/score_m5_heldout.py") == parent_code.get("scorer_sha256")
        and code.get("python_version") == parent_code.get("python_version")
        and code.get("torch_version") == parent_code.get("torch_version")
        and all(supplement_implementation.get(path) == digest for path, digest in parent_implementation.items())
    )
    if not inherited_hashes_match:
        raise ValueError("Supplement code provenance differs from the frozen parent implementation/runtime")
    checkpoint = supplement_plan.get("checkpoint")
    if not isinstance(checkpoint, dict):
        raise TypeError("Supplement plan must include a checkpoint object")
    if checkpoint.get("sha256") != checkpoint_sha or checkpoint.get("path") != parent_plan["checkpoint"].get("path"):
        raise ValueError("Supplement checkpoint does not match the frozen parent model")
    scoring = supplement_plan.get("scoring")
    if not isinstance(scoring, dict) or scoring.get("packet_size_bits") != PACKET_BITS:
        raise ValueError("Supplement scoring packet size differs from the frozen 1,040-bit packets")
    acceptance = supplement_plan.get("acceptance")
    if not isinstance(acceptance, dict):
        raise TypeError("Supplement plan must include an acceptance object")
    expected_acceptance = {
        "rate_relative_error_max": EXPECTED_RATE_RELATIVE_ERROR,
        "pacing_p95_relative_error_max": EXPECTED_PACING_P95_RELATIVE_ERROR,
        "clock_alignment_uncertainty_ms_max": EXPECTED_CLOCK_UNCERTAINTY_MS,
        "serialization_minimum_fraction": EXPECTED_SERIALIZATION_MINIMUM_FRACTION,
        "zero_losses_required": True,
        "minimum_router_ingress_to_egress_delay_ns": 4_680_000,
    }
    for key, expected in expected_acceptance.items():
        if acceptance.get(key) != expected:
            raise ValueError(f"Supplement acceptance field {key!r} must be {expected!r}")
    attempt = supplement_plan.get("attempt")
    if not isinstance(attempt, dict) or attempt.get("attempt_id") != SUPPLEMENT_ATTEMPT_ID:
        raise ValueError("Supplement plan must identify low-supplement-01")
    manifest_rel = attempt.get("manifest")
    if not isinstance(manifest_rel, str) or not manifest_rel:
        raise ValueError("Supplement attempt has no linked manifest path")
    return attempt, manifest_rel


def _safe_linked_path(base: Path, relative: str, description: str) -> Path:
    path = (base / relative).resolve()
    try:
        path.relative_to(base.resolve())
    except ValueError as error:
        raise ValueError(f"{description} path escapes its plan directory") from error
    return path


def _load_frozen_model(checkpoint_plan: dict[str, Any]):
    checkpoint_path = Path(checkpoint_plan["path"])
    if not checkpoint_path.is_absolute():
        checkpoint_path = ROOT / checkpoint_path
    checkpoint_path = checkpoint_path.resolve()
    if not checkpoint_path.is_file() or _sha256(checkpoint_path) != CHECKPOINT_SHA256:
        raise ValueError("Frozen checkpoint file is missing or its SHA-256 changed")
    from twin.train import load_checkpoint

    torch.set_num_threads(2)
    model, metadata = load_checkpoint(checkpoint_path, device="cpu")
    if metadata.get("model_name") != "route_net_fermi":
        raise ValueError("Frozen checkpoint is not the expected RouteNet-Fermi GNN")
    return model, checkpoint_path


def _predict(model, rates_bits_per_native: list[float]) -> list[float]:
    from twin.whatif import ConstantTraffic, DirectedLink, Flow, QueueConfig, Scenario, scenario_to_tensors

    link = DirectedLink(
        src="router",
        dst="receiver",
        capacity_bits_per_time_unit=CAPACITY_BITS_PER_NATIVE,
        scheduling_policy="FIFO",
        queues=(QueueConfig(buffer_bits=BUFFER_BITS, tos=(0,)),),
    )
    flows = tuple(
        Flow(
            id=f"stream-{stream_id}",
            src="router",
            dst="receiver",
            route=("router", "receiver"),
            traffic=ConstantTraffic(bit_rate=rate, packet_size_bits=PACKET_BITS),
            tos=0,
        )
        for stream_id, rate in zip(STREAM_IDS, rates_bits_per_native, strict=True)
    )
    scenario = Scenario(
        units="native",
        routing_policy="shortest_path",
        nodes=("router", "receiver"),
        links=(link,),
        flows=flows,
    )
    with torch.inference_mode():
        values = model(scenario_to_tensors(scenario).sample).detach().cpu().tolist()
    predictions = [float(value) * SECONDS_PER_NATIVE for value in values]
    if len(predictions) != len(STREAM_IDS) or any(not math.isfinite(value) or value <= 0 for value in predictions):
        raise ValueError("Frozen GNN returned invalid delay predictions")
    return predictions


def _validate_trial(
    manifest_path: Path,
    attempt: dict[str, Any],
    hashes: dict[str, str],
    results_hash: str,
    model,
    checkpoint_path: Path,
) -> dict[str, Any]:
    manifest = _read_json(manifest_path)
    metadata = manifest.get("experiment")
    expected_metadata = {
        "purpose": "heldout_low_supplement",
        "protocol_version": PROTOCOL_VERSION,
        "parent_plan_sha256": hashes["parent_plan_sha256"],
        "parent_plan_file_sha256": hashes["parent_plan_file_sha256"],
        "parent_results_sha256": results_hash,
        "checkpoint_sha256": hashes["checkpoint_sha256"],
        "scenario_id": SCENARIO_ID,
        "attempt_id": SUPPLEMENT_ATTEMPT_ID,
        "frozen_plan_sha256": hashes["frozen_plan_sha256"],
    }
    if not isinstance(metadata, dict) or any(metadata.get(key) != value for key, value in expected_metadata.items()):
        raise ValueError("Supplement manifest experiment metadata does not match frozen plan hashes")
    if manifest.get("status") != "completed":
        raise ValueError(f"Supplement manifest status is {manifest.get('status')!r}, expected completed")
    if manifest.get("cleanup") != "completed":
        raise ValueError(f"Supplement cleanup status is {manifest.get('cleanup')!r}")
    trial_list = manifest.get("trials")
    if not isinstance(trial_list, list) or len(trial_list) != 1:
        raise ValueError("Supplement must contain exactly one held-out load trial")
    trial = trial_list[0]
    if not isinstance(trial, dict) or trial.get("case") != LOAD or trial.get("status") != "measured":
        raise ValueError("Supplement trial must be one measured low-load case")
    relative_summary = trial.get("summary")
    if not isinstance(relative_summary, str):
        raise TypeError("Supplement trial summary reference is missing")
    summary_path = _safe_linked_path(manifest_path.parent, relative_summary, "Trial summary")
    summary = _read_json(summary_path)
    if summary.get("status") != "measured" or summary.get("issues"):
        raise ValueError(f"Supplement trial summary is invalid: {summary.get('issues')}")

    cohort = summary.get("cohort")
    if not isinstance(cohort, dict) or cohort.get("warmup_seconds") != 2 or cohort.get("measurement_seconds") != 10.0:
        raise ValueError("Supplement cohort does not match the frozen 2s warmup / 10s window")
    uncertainty_ms = _number(cohort.get("clock_alignment_uncertainty_ns"), "clock uncertainty") / 1e6
    if uncertainty_ms > EXPECTED_CLOCK_UNCERTAINTY_MS:
        raise ValueError(f"Clock alignment uncertainty {uncertainty_ms:.6g} ms exceeds 1 ms")

    captures = (summary.get("upstream_capture"), summary.get("downstream_capture"))
    if any(not isinstance(capture, dict) for capture in captures):
        raise ValueError("Supplement capture records are incomplete")
    if any(capture.get("kernel_drops") != 0 or capture.get("unrecognized_frames") != 0 or capture.get("duplicate_probe_frames") != 0 for capture in captures):
        raise ValueError("Supplement capture reported kernel drops, unknown frames, or duplicates")

    aggregate = cohort.get("aggregate")
    stream_map = cohort.get("streams")
    if not isinstance(aggregate, dict) or not isinstance(stream_map, dict):
        raise TypeError("Supplement cohort aggregate/stream summaries are missing")
    if _number(aggregate.get("ingress_rate_relative_error"), "aggregate rate error") > EXPECTED_RATE_RELATIVE_ERROR:
        raise ValueError("Supplement aggregate ingress rate exceeds the 5% tolerance")
    aggregate_pacing = aggregate.get("ingress_spacing_relative_error")
    if not isinstance(aggregate_pacing, dict) or _number(aggregate_pacing.get("p95"), "aggregate p95 pacing") > EXPECTED_PACING_P95_RELATIVE_ERROR:
        raise ValueError("Supplement aggregate ingress p95 pacing exceeds 20%")

    serialization = summary.get("serialization")
    if not isinstance(serialization, dict):
        raise TypeError("Supplement has no router serialization check")
    expected_ns = _number(serialization.get("expected_serialization_ns"), "expected serialization")
    minimum_fraction = serialization.get("minimum_accepted_serialization_ns")
    if minimum_fraction is None or abs(_number(minimum_fraction, "minimum accepted serialization") / expected_ns - EXPECTED_SERIALIZATION_MINIMUM_FRACTION) > 1e-6:
        raise ValueError("Supplement serialization floor differs from the frozen 90% gate")

    stream_rows = []
    model_rates = []
    for stream_id in STREAM_IDS:
        stream = stream_map.get(str(stream_id))
        if not isinstance(stream, dict) or stream.get("id") != stream_id:
            raise ValueError(f"Supplement is missing stream {stream_id}")
        if _number(stream.get("ingress_rate_relative_error"), f"stream {stream_id} rate error") > EXPECTED_RATE_RELATIVE_ERROR:
            raise ValueError(f"Stream {stream_id} ingress rate exceeds the 5% tolerance")
        pacing = stream.get("ingress_spacing_relative_error")
        if not isinstance(pacing, dict) or _number(pacing.get("p95"), f"stream {stream_id} p95 pacing") > EXPECTED_PACING_P95_RELATIVE_ERROR:
            raise ValueError(f"Stream {stream_id} ingress p95 pacing exceeds 20%")
        ingress = int(stream.get("ingress_packets", -1))
        egress = int(stream.get("egress_packets", -1))
        received = int(stream.get("delivered_packets", -1))
        if ingress <= 0 or ingress != egress or egress != received:
            raise ValueError(f"Stream {stream_id} had packet loss between sender, router, or receiver")
        delay = stream.get("router_delay_ns")
        if not isinstance(delay, dict) or int(delay.get("count", 0)) <= 0:
            raise ValueError(f"Stream {stream_id} has no router delay observations")
        min_delay_ns = _number(delay.get("min"), f"stream {stream_id} minimum router delay")
        if min_delay_ns < expected_ns * EXPECTED_SERIALIZATION_MINIMUM_FRACTION:
            raise ValueError(
                f"Stream {stream_id} minimum router delay {min_delay_ns / 1e6:.4f} ms "
                "is below the frozen 4.68 ms service floor"
            )
        rate_bps = _number(stream.get("ingress_ethernet_bps"), f"stream {stream_id} ingress Ethernet rate")
        target_bps = _number(stream.get("target_ingress_ethernet_bps"), f"stream {stream_id} target Ethernet rate")
        if target_bps <= 0 or abs(rate_bps / target_bps - 1) > EXPECTED_RATE_RELATIVE_ERROR:
            raise ValueError(f"Stream {stream_id} actual Ethernet rate fails the 5% tolerance")
        model_rates.append(rate_bps * SECONDS_PER_NATIVE)
        app_delay = stream.get("application_delay_ns")
        if not isinstance(app_delay, dict) or int(app_delay.get("count", 0)) <= 0:
            raise ValueError(f"Stream {stream_id} has no application delay observations")
        stream_rows.append(stream)

    netem = summary.get("netem_counters")
    delta = netem.get("delta") if isinstance(netem, dict) else None
    if not isinstance(delta, dict) or int(delta.get("drops", -1)) != 0:
        raise ValueError("Supplement netem counter reported drops or is unavailable")
    if int(aggregate.get("ingress_packets", -1)) != int(aggregate.get("egress_packets", -2)) or int(aggregate.get("egress_packets", -1)) != int(aggregate.get("delivered_packets", -2)):
        raise ValueError("Supplement aggregate packet counts show loss")

    predictions = _predict(model, model_rates)
    per_flow = []
    primary_signed = []
    primary_abs = []
    app_signed = []
    app_abs = []
    ingress_packets = router_packets = received_packets = 0
    for stream_id, stream, prediction in zip(STREAM_IDS, stream_rows, predictions, strict=True):
        router = stream["router_delay_ns"]
        app = stream["application_delay_ns"]
        router_seconds = _number(router["mean"], f"stream {stream_id} router mean") / 1e9
        app_seconds = _number(app["mean"], f"stream {stream_id} application mean") / 1e9
        router_gap = prediction - router_seconds
        app_gap = prediction - app_seconds
        primary_signed.append(router_gap)
        primary_abs.append(abs(router_gap))
        app_signed.append(app_gap)
        app_abs.append(abs(app_gap))
        ingress_packets += int(stream["ingress_packets"])
        router_packets += int(stream["egress_packets"])
        received_packets += int(stream["delivered_packets"])
        per_flow.append(
            {
                "stream_id": stream_id,
                "actual_ingress_ethernet_bps": float(stream["ingress_ethernet_bps"]),
                "model_input_bits_per_native_time_unit": model_rates[stream_id - 1],
                "predicted_delay_seconds": prediction,
                "router_observed_mean_delay_seconds": router_seconds,
                "router_signed_gap_seconds": router_gap,
                "router_absolute_gap_seconds": abs(router_gap),
                "application_observed_mean_delay_seconds": app_seconds,
                "application_signed_gap_seconds": app_gap,
                "application_absolute_gap_seconds": abs(app_gap),
                "ingress_packets": int(stream["ingress_packets"]),
                "router_egress_packets": int(stream["egress_packets"]),
                "received_packets": int(stream["delivered_packets"]),
            }
        )
    return {
        "manifest": str(manifest_path),
        "lab_id": manifest.get("lab"),
        "attempt_id": attempt.get("attempt_id"),
        "checkpoint_path": str(checkpoint_path),
        "flow_results": per_flow,
        "run_metrics": {
            "primary_mean_signed_gap_seconds": statistics.mean(primary_signed),
            "primary_mean_absolute_gap_seconds": statistics.mean(primary_abs),
            "primary_scored_flows": len(primary_signed),
            "application_mean_signed_gap_seconds": statistics.mean(app_signed),
            "application_mean_absolute_gap_seconds": statistics.mean(app_abs),
            "application_scored_flows": len(app_signed),
            "ingress_packets": ingress_packets,
            "router_egress_packets": router_packets,
            "received_packets": received_packets,
            "loss_before_router_egress_packets": ingress_packets - router_packets,
            "loss_after_router_egress_packets": router_packets - received_packets,
        },
    }


def _bootstrap(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"n_invocations": 0, "mean": None, "ci95_low": None, "ci95_high": None}
    mean = statistics.mean(values)
    if len(values) == 1:
        return {"n_invocations": 1, "mean": mean, "ci95_low": None, "ci95_high": None}
    rng = random.Random(BOOTSTRAP_SEED)
    draws = sorted(
        statistics.mean(values[rng.randrange(len(values))] for _ in values) for _ in range(BOOTSTRAP_DRAWS)
    )
    return {
        "n_invocations": len(values),
        "mean": mean,
        "ci95_low": draws[int(0.025 * (BOOTSTRAP_DRAWS - 1))],
        "ci95_high": draws[int(0.975 * (BOOTSTRAP_DRAWS - 1))],
    }


def _base_low_runs(results: dict[str, Any], parent_plan_path: Path) -> list[dict[str, Any]]:
    if Path(results.get("plan", "")).resolve() != parent_plan_path.resolve():
        raise ValueError("Original results.json is not linked to the frozen parent plan")
    checkpoint = results.get("checkpoint")
    if not isinstance(checkpoint, dict) or checkpoint.get("sha256") != CHECKPOINT_SHA256:
        raise ValueError("Original result checkpoint differs from the frozen checkpoint")
    load = results.get("loads", {}).get(LOAD, {})
    if load.get("scored_invocations") != 4:
        raise ValueError("Original result must contain exactly four scored low-load invocations")
    blocks = results.get("blocks")
    if not isinstance(blocks, list):
        raise TypeError("Original results have no block detail")
    runs = []
    for block in blocks:
        if not isinstance(block, dict):
            continue
        low = block.get("loads", {}).get(LOAD, {})
        if low.get("status") != "scored":
            continue
        metrics = low.get("run_metrics")
        if not isinstance(metrics, dict) or metrics.get("primary_scored_flows") != 5:
            raise ValueError(f"Original low block {block.get('block_id')} lacks five primary scored flows")
        if metrics.get("application_scored_flows") != 5:
            raise ValueError(f"Original low block {block.get('block_id')} lacks five application scored flows")
        if any(metrics.get(key) != 0 for key in ("loss_before_router_egress_packets", "loss_after_router_egress_packets")):
            raise ValueError(f"Original low block {block.get('block_id')} contains packet loss")
        runs.append({"block_id": block.get("block_id"), **metrics})
    if len(runs) != 4:
        raise ValueError(f"Expected four scored original low blocks, found {len(runs)}")
    return runs


def score_supplement(plan_path: Path, output_path: Path, results_path: Path) -> dict[str, Any]:
    plan_path = plan_path.resolve()
    parent_plan, checkpoint_plan, parent_hash, parent_file_hash = _parent_state()
    supplement_plan = _read_json(plan_path)
    results_path = results_path.resolve()
    results_hash = _sha256(results_path)
    attempt, manifest_rel = _check_supplement_plan(
        supplement_plan,
        parent_plan,
        checkpoint_plan["sha256"],
        parent_hash,
        parent_file_hash,
        results_hash,
    )
    result: dict[str, Any] = {
        "schema_version": 1,
        "experiment": "m5_low_supplement_score",
        "protocol_version": PROTOCOL_VERSION,
        "status": "invalid",
        "supplement_plan": str(plan_path),
        "parent_plan": str(PARENT_PLAN.resolve()),
        "parent_plan_sha256": parent_hash,
        "parent_plan_file_sha256": parent_file_hash,
        "parent_results_sha256": results_hash,
        "checkpoint": checkpoint_plan,
        "attempt_history": attempt.get("attempts", []),
        "supplement": None,
        "combined_low": None,
        "invalid_reason": None,
    }
    try:
        results = _read_json(results_path)
        base_runs = _base_low_runs(results, PARENT_PLAN)
        manifest_path = _safe_linked_path(plan_path.parent, manifest_rel, "Supplement manifest")
        hashes = {
            "parent_plan_sha256": parent_hash,
            "parent_plan_file_sha256": parent_file_hash,
            "checkpoint_sha256": checkpoint_plan["sha256"],
            "frozen_plan_sha256": supplement_plan["frozen_plan_sha256"],
        }
        model, checkpoint_path = _load_frozen_model(checkpoint_plan)
        supplement_run = _validate_trial(
            manifest_path,
            attempt,
            hashes,
            results_hash,
            model,
            checkpoint_path,
        )
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as error:
        result["invalid_reason"] = str(error)
        output_path = output_path.resolve()
        _write_json(output_path, result)
        return result

    result["status"] = "valid"
    result["supplement"] = supplement_run
    combined = [*base_runs, {"block_id": SUPPLEMENT_ATTEMPT_ID, **supplement_run["run_metrics"]}]
    ingress_packets = sum(run["ingress_packets"] for run in combined)
    router_packets = sum(run["router_egress_packets"] for run in combined)
    received_packets = sum(run["received_packets"] for run in combined)
    result["combined_low"] = {
        "scheduled_invocations": 5,
        "scored_invocations": len(combined),
        "source_blocks": [run["block_id"] for run in combined],
        "flow_coverage": {"scored_flows": 25, "expected_flows": 25, "fraction": 1.0},
        "packet_delivery": {
            "ingress_packets": ingress_packets,
            "router_egress_packets": router_packets,
            "received_packets": received_packets,
            "loss_before_router_egress_packets": sum(run["loss_before_router_egress_packets"] for run in combined),
            "loss_after_router_egress_packets": sum(run["loss_after_router_egress_packets"] for run in combined),
            "before_router_egress_loss_fraction": (ingress_packets - router_packets) / ingress_packets
            if ingress_packets
            else None,
            "after_router_egress_loss_fraction": (router_packets - received_packets) / router_packets
            if router_packets
            else None,
            "end_to_end_loss_fraction": (ingress_packets - received_packets) / ingress_packets
            if ingress_packets
            else None,
        },
        "primary_router_gap_seconds": {
            "mean_signed": _bootstrap([run["primary_mean_signed_gap_seconds"] for run in combined]),
            "mean_absolute": _bootstrap([run["primary_mean_absolute_gap_seconds"] for run in combined]),
        },
        "secondary_application_gap_seconds": {
            "mean_signed": _bootstrap([run["application_mean_signed_gap_seconds"] for run in combined]),
            "mean_absolute": _bootstrap([run["application_mean_absolute_gap_seconds"] for run in combined]),
        },
    }
    output_path = output_path.resolve()
    _write_json(output_path, result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=Path("runs/m5-heldout/low-supplement-plan.json"))
    parser.add_argument("--results", type=Path, default=Path("runs/m5-heldout/results.json"))
    parser.add_argument("--output", type=Path, default=Path("runs/m5-heldout/low-supplement-results.json"))
    args = parser.parse_args()
    try:
        report = score_supplement(args.plan, args.output, args.results)
    except (OSError, ValueError, TypeError, RuntimeError) as error:
        print(f"M5 low-supplement scoring failed: {error}", file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                "status": report["status"],
                "output": str(args.output),
                "invalid_reason": report["invalid_reason"],
                "combined_low": report["combined_low"],
            },
            indent=2,
            allow_nan=False,
        ),
        flush=True,
    )
    return 0 if report["status"] == "valid" else 1


if __name__ == "__main__":
    raise SystemExit(main())
