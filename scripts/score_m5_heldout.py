"""Score frozen GNN predictions against preregistered M5 lab runs.

Run after collecting the schedule in ``runs/m5-heldout/plan.json``:

    .venv/bin/python scripts/score_m5_heldout.py \
        --plan runs/m5-heldout/plan.json \
        --output runs/m5-heldout/score.json

No model fitting or calibration is performed. The scorer uses measured ingress
rates as scenario inputs and router ingress-to-egress pcap delay as the primary
observed label. Application send-to-receive delay is a secondary diagnostic.
"""

import argparse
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
EXPECTED_CHECKPOINT_SHA256 = "29eacd5a27b6308fd81cb5de65445875854d6a9093c1547423f06373b4e025df"
EXPECTED_LOAD_ORDER = {"low", "mid", "near"}
EXPECTED_BLOCK_ORDERS = (
    ("near", "low", "mid"),
    ("low", "mid", "near"),
    ("mid", "low", "near"),
    ("mid", "near", "low"),
    ("low", "near", "mid"),
)
EXPECTED_STREAMS = (1, 2, 3, 4, 5)
SECONDS_PER_NATIVE_UNIT = 0.1
CAPACITY_BITS_PER_NATIVE = 20_000
PACKET_SIZE_BITS = 1_040
BUFFER_BITS = 31_200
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


def _check_plan(plan: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if plan.get("schema_version") != 1 or plan.get("experiment") != "m5_heldout":
        raise ValueError("Unsupported plan schema or experiment; expected m5_heldout schema_version 1")
    checkpoint = plan.get("checkpoint")
    scenario = plan.get("scenario")
    schedule = plan.get("schedule")
    scoring = plan.get("scoring")
    if (
        not isinstance(checkpoint, dict)
        or not isinstance(scenario, dict)
        or not isinstance(schedule, dict)
        or not isinstance(scoring, dict)
    ):
        raise TypeError("Plan must contain checkpoint, scenario, and schedule objects")
    if plan.get("protocol_version") != "m5-heldout-v1":
        raise ValueError("Plan protocol_version does not match m5-heldout-v1")
    frozen_sha = plan.get("frozen_plan_sha256")
    if not isinstance(frozen_sha, str) or frozen_sha != _frozen_plan_sha256(plan):
        raise ValueError("Frozen plan content does not match its registered SHA-256")
    code = plan.get("code")
    if not isinstance(code, dict):
        raise TypeError("Plan is missing held-out code provenance")
    for key, relative_path in {
        "heldout_runner_sha256": "scripts/run_m5_heldout.py",
        "pilot_runner_sha256": "scripts/run_lab_pilot.py",
        "scorer_sha256": "scripts/score_m5_heldout.py",
    }.items():
        code_path = ROOT / relative_path
        if not code_path.is_file() or code.get(key) != _sha256(code_path):
            raise ValueError(f"Held-out code provenance mismatch for {relative_path}")
    implementations = code.get("implementation_sha256")
    expected_implementations = {
        "src/twin/model.py",
        "src/twin/whatif.py",
        "src/twin/train.py",
        "src/twin/data.py",
    }
    if not isinstance(implementations, dict) or set(implementations) != expected_implementations:
        raise ValueError("Plan prediction implementation fingerprints are incomplete")
    for relative_path, expected_sha in implementations.items():
        code_path = ROOT / relative_path
        if not code_path.is_file() or expected_sha != _sha256(code_path):
            raise ValueError(f"Prediction implementation changed after plan preparation: {relative_path}")
    if code.get("python_version") != platform.python_version() or code.get("torch_version") != torch.__version__:
        raise ValueError("Python or PyTorch version differs from the frozen held-out environment")
    if checkpoint.get("sha256") != EXPECTED_CHECKPOINT_SHA256:
        raise ValueError("Plan checkpoint SHA-256 differs from the frozen M3 GNN checkpoint")
    if plan.get("scenario_id") != "bottleneck_fifo_5flow_v1":
        raise ValueError("Plan scenario_id does not match the preregistered bottleneck fixture")
    link = scenario.get("directed_link")
    expected_scenario = {
        "nodes": ["router", "receiver"],
        "flows": len(EXPECTED_STREAMS),
        "seconds_per_native_time_unit": SECONDS_PER_NATIVE_UNIT,
        "per_flow_target_bits_per_native_time_unit": {"low": 400, "mid": 2_000, "near": 3_600},
        "primary_observation": "per-stream router ingress-to-egress pcap mean delay",
        "secondary_observation": "per-stream sender-to-receiver application mean delay",
    }
    for key, expected in expected_scenario.items():
        if scenario.get(key) != expected:
            raise ValueError(f"Plan scenario field {key!r} must equal {expected!r}")
    if not isinstance(link, dict) or any(
        link.get(key) != expected
        for key, expected in {
            "src": "router",
            "dst": "receiver",
            "capacity_bits_per_native_time_unit": CAPACITY_BITS_PER_NATIVE,
            "policy": "FIFO",
            "queue_count": 1,
            "queue_buffer_bits_nominal": BUFFER_BITS,
            "tos": 0,
        }.items()
    ):
        raise ValueError("Plan directed_link does not match the frozen bottleneck FIFO fixture")
    if scenario.get("traffic") != "constant-rate, deterministic 1,040-bit packets, one shared route":
        raise ValueError("Plan traffic description differs from the frozen CBR fixture")
    if scoring.get("packet_size_bits") != PACKET_SIZE_BITS:
        raise ValueError("Plan scoring packet_size_bits differs from the frozen fixture")
    blocks = schedule.get("blocks")
    if not isinstance(blocks, list) or not blocks:
        raise ValueError("Plan schedule.blocks must be a non-empty list")
    seed = schedule.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("Plan schedule.seed must be an integer")
    ids = set()
    for block in blocks:
        if not isinstance(block, dict):
            raise TypeError("Each schedule block must be an object")
        block_id = block.get("block_id")
        order = block.get("load_order")
        if not isinstance(block_id, str) or not block_id or block_id in ids:
            raise ValueError("Schedule block IDs must be unique non-empty strings")
        ids.add(block_id)
        if not isinstance(order, list) or len(order) != 3 or set(order) != EXPECTED_LOAD_ORDER:
            raise ValueError(f"Block {block_id} must schedule low, mid, and near exactly once")
    if len(blocks) != len(EXPECTED_BLOCK_ORDERS) or tuple(
        tuple(block["load_order"]) for block in blocks
    ) != EXPECTED_BLOCK_ORDERS:
        raise ValueError("Plan load-order blocks differ from the preregistered M5 schedule")
    return checkpoint, blocks


def _frozen_plan_sha256(plan: dict[str, Any]) -> str:
    import copy

    frozen = copy.deepcopy(plan)
    frozen.pop("frozen_plan_sha256", None)
    for block in frozen["schedule"]["blocks"]:
        for key in ("manifest", "lab_id", "status", "attempts", "error"):
            block.pop(key, None)
    encoded = json.dumps(frozen, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _build_scenario(rates_bits_per_native: list[float]):
    from twin.whatif import ConstantTraffic, DirectedLink, Flow, QueueConfig, Scenario

    queue = QueueConfig(buffer_bits=BUFFER_BITS, tos=(0,))
    link = DirectedLink(
        src="router",
        dst="receiver",
        capacity_bits_per_time_unit=CAPACITY_BITS_PER_NATIVE,
        scheduling_policy="FIFO",
        queues=(queue,),
    )
    flows = tuple(
        Flow(
            id=f"stream-{stream_id}",
            src="router",
            dst="receiver",
            route=("router", "receiver"),
            traffic=ConstantTraffic(bit_rate=rate, packet_size_bits=PACKET_SIZE_BITS),
            tos=0,
        )
        for stream_id, rate in zip(EXPECTED_STREAMS, rates_bits_per_native, strict=True)
    )
    return Scenario(
        units="native",
        routing_policy="shortest_path",
        nodes=("router", "receiver"),
        links=(link,),
        flows=flows,
    )


def _predict(model, rates_bits_per_native: list[float]) -> list[float]:
    from twin.whatif import scenario_to_tensors

    scenario = _build_scenario(rates_bits_per_native)
    with torch.inference_mode():
        native_delays = model(scenario_to_tensors(scenario).sample).detach().cpu().tolist()
    seconds = [float(delay) * SECONDS_PER_NATIVE_UNIT for delay in native_delays]
    if len(seconds) != len(EXPECTED_STREAMS) or any(not torch.isfinite(torch.tensor(delay)) or delay <= 0 for delay in seconds):
        raise ValueError("Frozen GNN returned missing, nonfinite, or nonpositive delays")
    return seconds


def _trial_summary(
    manifest_path: Path, label: str
) -> tuple[dict[str, Any] | None, str | None, dict[str, int] | None]:
    manifest = _read_json(manifest_path)
    trials = manifest.get("trials")
    if not isinstance(trials, list):
        return None, "manifest has no trials list", None
    matches = [trial for trial in trials if isinstance(trial, dict) and trial.get("case") == label]
    if len(matches) != 1:
        return None, f"expected exactly one {label!r} trial, found {len(matches)}", None
    trial = matches[0]
    relative_summary = trial.get("summary")
    if not isinstance(relative_summary, str):
        return None, "trial summary path is missing", None
    summary_path = (manifest_path.parent / relative_summary).resolve()
    try:
        summary_path.relative_to(manifest_path.parent.resolve())
    except ValueError:
        return None, "trial summary path escapes its manifest directory", None
    summary = _read_json(summary_path)
    cohort = summary.get("cohort")
    aggregate = cohort.get("aggregate") if isinstance(cohort, dict) else None
    losses = None
    if isinstance(aggregate, dict):
        losses = {
            "ingress_packets": int(aggregate.get("ingress_packets", 0)),
            "router_egress_packets": int(aggregate.get("egress_packets", 0)),
            "received_packets": int(aggregate.get("delivered_packets", 0)),
        }
        streams = cohort.get("streams", {})
        losses["streams_with_zero_delivery"] = sum(
            int(record.get("delivered_packets", 0)) == 0
            for record in streams.values()
            if isinstance(record, dict)
        )
    if trial.get("status") != "measured":
        return summary, f"trial status is {trial.get('status')!r}", losses
    if summary.get("status") != "measured":
        return summary, f"summary status is {summary.get('status')!r}", losses
    if summary.get("issues"):
        return summary, f"summary has validation issues: {summary['issues']}", losses
    return summary, None, losses


def _score_trial(model, summary: dict[str, Any], label: str) -> dict[str, Any]:
    cohort = summary.get("cohort")
    streams = cohort.get("streams") if isinstance(cohort, dict) else None
    if not isinstance(streams, dict):
        raise TypeError("trial summary has no cohort.streams mapping")
    stream_rows = []
    rates = []
    for stream_id in EXPECTED_STREAMS:
        record = streams.get(str(stream_id))
        if not isinstance(record, dict) or record.get("id") != stream_id:
            raise ValueError(f"trial summary is missing stream {stream_id}")
        actual_bps = _number(record.get("ingress_ethernet_bps"), f"stream {stream_id} ingress rate")
        target_bps = _number(record.get("target_ingress_ethernet_bps"), f"stream {stream_id} target rate")
        if target_bps <= 0 or abs(actual_bps / target_bps - 1) > 0.05:
            raise ValueError(f"stream {stream_id} ingress rate is outside the frozen 5% gate")
        rates.append(actual_bps * SECONDS_PER_NATIVE_UNIT)
        stream_rows.append(record)
    aggregate = cohort.get("aggregate")
    if not isinstance(aggregate, dict):
        raise TypeError("trial summary has no cohort.aggregate metrics")
    actual_aggregate = _number(aggregate.get("ingress_ethernet_bps"), "aggregate ingress rate")
    target_aggregate = _number(aggregate.get("target_ingress_ethernet_bps"), "aggregate target rate")
    if target_aggregate <= 0 or abs(actual_aggregate / target_aggregate - 1) > 0.05:
        raise ValueError("aggregate ingress rate is outside the frozen 5% gate")
    clock_uncertainty_ns = _number(
        cohort.get("clock_alignment_uncertainty_ns"), "clock-alignment uncertainty"
    )
    if clock_uncertainty_ns > 1_000_000:
        raise ValueError("clock-alignment uncertainty exceeds the frozen 1 ms gate")
    for row in [aggregate, *stream_rows]:
        pacing = row.get("ingress_spacing_relative_error")
        pacing_p95 = _number(
            pacing.get("p95") if isinstance(pacing, dict) else None,
            "ingress pacing p95 deviation",
        )
        if pacing_p95 > 0.20:
            raise ValueError("ingress pacing exceeds the frozen 20% p95 gate")

    predictions = _predict(model, rates)
    flow_rows = []
    signed_primary = []
    absolute_primary = []
    signed_app = []
    absolute_app = []
    ingress_packets = router_packets = received_packets = 0
    for stream_id, record, prediction in zip(EXPECTED_STREAMS, stream_rows, predictions, strict=True):
        ingress = int(record.get("ingress_packets", 0))
        router_egress = int(record.get("egress_packets", 0))
        delivered = int(record.get("delivered_packets", 0))
        ingress_packets += ingress
        router_packets += router_egress
        received_packets += delivered
        if ingress != router_egress or router_egress != delivered:
            raise ValueError(f"stream {stream_id} has packet loss across a held-out measurement boundary")
        router_stats = record.get("router_delay_ns")
        app_stats = record.get("application_delay_ns")
        router_mean = _optional_mean(router_stats, f"stream {stream_id} router delay")
        app_mean = _optional_mean(app_stats, f"stream {stream_id} application delay")
        router_seconds = router_mean / 1e9 if router_mean is not None else None
        app_seconds = app_mean / 1e9 if app_mean is not None else None
        primary_gap = prediction - router_seconds if router_seconds is not None else None
        app_gap = prediction - app_seconds if app_seconds is not None else None
        if primary_gap is not None:
            signed_primary.append(primary_gap)
            absolute_primary.append(abs(primary_gap))
        if app_gap is not None:
            signed_app.append(app_gap)
            absolute_app.append(abs(app_gap))
        flow_rows.append(
            {
                "stream_id": stream_id,
                "actual_ingress_ethernet_bps": float(record["ingress_ethernet_bps"]),
                "model_input_bits_per_native_time_unit": rates[stream_id - 1],
                "predicted_delay_seconds": prediction,
                "router_observed_mean_delay_seconds": router_seconds,
                "router_signed_gap_seconds": primary_gap,
                "router_absolute_gap_seconds": abs(primary_gap) if primary_gap is not None else None,
                "application_observed_mean_delay_seconds": app_seconds,
                "application_signed_gap_seconds": app_gap,
                "application_absolute_gap_seconds": abs(app_gap) if app_gap is not None else None,
                "ingress_packets": ingress,
                "router_egress_packets": router_egress,
                "received_packets": delivered,
                "scored_primary": primary_gap is not None,
            }
        )
    return {
        "load": label,
        "rates_bits_per_native_time_unit": rates,
        "flow_results": flow_rows,
        "run_metrics": {
            "primary_mean_signed_gap_seconds": statistics.mean(signed_primary) if signed_primary else None,
            "primary_mean_absolute_gap_seconds": statistics.mean(absolute_primary) if absolute_primary else None,
            "primary_scored_flows": len(signed_primary),
            "application_mean_signed_gap_seconds": statistics.mean(signed_app) if signed_app else None,
            "application_mean_absolute_gap_seconds": statistics.mean(absolute_app) if absolute_app else None,
            "application_scored_flows": len(signed_app),
            "ingress_packets": ingress_packets,
            "router_egress_packets": router_packets,
            "received_packets": received_packets,
            "loss_before_router_egress_packets": ingress_packets - router_packets,
            "loss_after_router_egress_packets": router_packets - received_packets,
        },
    }


def _optional_mean(value: Any, description: str) -> float | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise TypeError(f"{description} must be a stats object or null")
    count = int(value.get("count", 0))
    mean = value.get("mean")
    if count <= 0 or mean is None:
        return None
    return _number(mean, f"{description} mean")


def _bootstrap(values: list[float], *, rng: random.Random) -> dict[str, float | int | None]:
    if not values:
        return {"n_invocations": 0, "mean": None, "ci95_low": None, "ci95_high": None}
    point = statistics.mean(values)
    if len(values) == 1:
        return {"n_invocations": 1, "mean": point, "ci95_low": None, "ci95_high": None}
    estimates = sorted(
        statistics.mean(values[rng.randrange(len(values))] for _ in values) for _ in range(BOOTSTRAP_DRAWS)
    )
    lo_index = int(0.025 * (BOOTSTRAP_DRAWS - 1))
    hi_index = int(0.975 * (BOOTSTRAP_DRAWS - 1))
    return {
        "n_invocations": len(values),
        "mean": point,
        "ci95_low": estimates[lo_index],
        "ci95_high": estimates[hi_index],
    }


def score_plan(plan_path: Path, output_path: Path) -> dict[str, Any]:
    plan_path = plan_path.resolve()
    plan = _read_json(plan_path)
    checkpoint_info, blocks = _check_plan(plan)
    checkpoint_path = Path(checkpoint_info.get("path", ""))
    if not checkpoint_path.is_absolute():
        checkpoint_path = ROOT / checkpoint_path
    checkpoint_path = checkpoint_path.resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Frozen checkpoint does not exist: {checkpoint_path}")
    checkpoint_hash = _sha256(checkpoint_path)
    if checkpoint_hash != checkpoint_info.get("sha256") or checkpoint_hash != EXPECTED_CHECKPOINT_SHA256:
        raise ValueError("Checkpoint file hash does not match the preregistered frozen SHA-256")

    from twin.train import load_checkpoint

    torch.set_num_threads(2)
    model, metadata = load_checkpoint(checkpoint_path, device="cpu")
    if metadata.get("model_name") != "route_net_fermi":
        raise ValueError("Checkpoint is not the expected RouteNet-Fermi model")

    report: dict[str, Any] = {
        "schema_version": 1,
        "experiment": "m5_heldout_score",
        "plan": str(plan_path),
        "checkpoint": {"path": str(checkpoint_path), "sha256": checkpoint_hash},
        "primary_target": "router ingress-to-egress pcap mean delay per stream",
        "secondary_target": "application send-to-receive mean delay per stream",
        "prediction_input": "per-stream ingress Ethernet bps multiplied by 0.1 seconds/native unit",
        "aggregation": "equal stream weighting within invocation, then equal invocation weighting within load",
        "bootstrap": {
            "method": "percentile bootstrap over held-out invocation IDs within each load",
            "seed": BOOTSTRAP_SEED,
            "draws": BOOTSTRAP_DRAWS,
            "confidence": 0.95,
        },
        "blocks": [],
        "loads": {},
    }
    scored_by_load: dict[str, list[dict[str, Any]]] = {name: [] for name in sorted(EXPECTED_LOAD_ORDER)}
    reasons_by_load: dict[str, list[dict[str, str]]] = {name: [] for name in sorted(EXPECTED_LOAD_ORDER)}
    attempted_packet_counts: dict[str, list[dict[str, Any]]] = {
        name: [] for name in sorted(EXPECTED_LOAD_ORDER)
    }

    for block in blocks:
        block_id = block["block_id"]
        relative_manifest = block.get("manifest")
        block_result: dict[str, Any] = {
            "block_id": block_id,
            "expected_load_order": block["load_order"],
            "manifest": relative_manifest,
            "attempts": block.get("attempts", []),
            "loads": {},
        }
        if len(block.get("attempts", [])) > 1:
            reason = "multiple recorded attempts make this preregistered block ambiguous"
            block_result.update(status="invalid", reason=reason)
            report["blocks"].append(block_result)
            for label in block["load_order"]:
                reasons_by_load[label].append({"block_id": block_id, "reason": reason})
            continue
        if not isinstance(relative_manifest, str) or not relative_manifest:
            block_result["status"] = "not_collected"
            block_result["reason"] = "plan has no completed manifest path for this block"
            report["blocks"].append(block_result)
            for label in block["load_order"]:
                reasons_by_load[label].append({"block_id": block_id, "reason": block_result["reason"]})
            continue
        manifest_path = (plan_path.parent / relative_manifest).resolve()
        try:
            manifest_path.relative_to(plan_path.parent.resolve())
        except ValueError:
            block_result.update(status="invalid", reason="manifest path escapes the plan directory")
            report["blocks"].append(block_result)
            for label in block["load_order"]:
                reasons_by_load[label].append({"block_id": block_id, "reason": block_result["reason"]})
            continue
        try:
            manifest = _read_json(manifest_path)
        except ValueError as error:
            block_result.update(status="invalid", reason=str(error))
            report["blocks"].append(block_result)
            for label in block["load_order"]:
                reasons_by_load[label].append({"block_id": block_id, "reason": block_result["reason"]})
            continue
        experiment = manifest.get("experiment")
        expected_metadata = {
            "purpose": "heldout",
            "block_id": block_id,
            "load_order": block["load_order"],
            "schedule_seed": plan["schedule"]["seed"],
            "checkpoint_sha256": checkpoint_hash,
            "scenario_id": "bottleneck_fifo_5flow_v1",
            "protocol_version": "m5-heldout-v1",
            "frozen_plan_sha256": plan["frozen_plan_sha256"],
        }
        metadata_errors = [key for key, value in expected_metadata.items() if not isinstance(experiment, dict) or experiment.get(key) != value]
        if metadata_errors:
            reason = "manifest experiment metadata does not match plan: " + ", ".join(metadata_errors)
            block_result.update(status="invalid", reason=reason)
            report["blocks"].append(block_result)
            for label in block["load_order"]:
                reasons_by_load[label].append({"block_id": block_id, "reason": reason})
            continue
        cleanup = manifest.get("cleanup")
        if cleanup != "completed":
            reason = f"lab cleanup status is {cleanup!r}"
            block_result.update(status="invalid", reason=reason)
            report["blocks"].append(block_result)
            for label in block["load_order"]:
                reasons_by_load[label].append({"block_id": block_id, "reason": reason})
            continue
        manifest_trials = manifest.get("trials")
        if not isinstance(manifest_trials, list):
            reason = "manifest has no trials list"
            block_result.update(status="invalid", reason=reason)
            report["blocks"].append(block_result)
            for label in block["load_order"]:
                reasons_by_load[label].append({"block_id": block_id, "reason": reason})
            continue
        observed_order = [trial.get("case") for trial in manifest_trials if isinstance(trial, dict)]
        if observed_order != block["load_order"]:
            reason = f"measured trial order {observed_order!r} differs from preregistered order"
            block_result.update(status="invalid", reason=reason)
            report["blocks"].append(block_result)
            for label in block["load_order"]:
                reasons_by_load[label].append({"block_id": block_id, "reason": reason})
            continue
        block_result["status"] = "completed" if manifest.get("status") == "completed" else "partial"
        for label in block["load_order"]:
            try:
                summary, issue, packet_counts = _trial_summary(manifest_path, label)
                if packet_counts is not None:
                    attempted_packet_counts[label].append({"block_id": block_id, **packet_counts})
                if issue:
                    raise ValueError(issue)
                result = _score_trial(model, summary, label)
            except (OSError, ValueError, TypeError, KeyError) as error:
                reason = str(error)
                block_result["loads"][label] = {"status": "invalid", "reason": reason}
                reasons_by_load[label].append({"block_id": block_id, "reason": reason})
                continue
            result["block_id"] = block_id
            result["status"] = "scored"
            block_result["loads"][label] = result
            scored_by_load[label].append(result)
        report["blocks"].append(block_result)

    rng = random.Random(BOOTSTRAP_SEED)
    for label in sorted(EXPECTED_LOAD_ORDER):
        runs = scored_by_load[label]
        primary_signed = [run["run_metrics"]["primary_mean_signed_gap_seconds"] for run in runs]
        primary_abs = [run["run_metrics"]["primary_mean_absolute_gap_seconds"] for run in runs]
        app_signed = [run["run_metrics"]["application_mean_signed_gap_seconds"] for run in runs]
        app_abs = [run["run_metrics"]["application_mean_absolute_gap_seconds"] for run in runs]
        scheduled_count = len(blocks)
        expected_flow_exposures = scheduled_count * len(EXPECTED_STREAMS)
        scored_primary_flows = sum(run["run_metrics"]["primary_scored_flows"] for run in runs)
        received = sum(run["run_metrics"]["received_packets"] for run in runs)
        router_out = sum(run["run_metrics"]["router_egress_packets"] for run in runs)
        ingress = sum(run["run_metrics"]["ingress_packets"] for run in runs)
        attempted = attempted_packet_counts[label]
        attempted_ingress = sum(item["ingress_packets"] for item in attempted)
        attempted_router = sum(item["router_egress_packets"] for item in attempted)
        attempted_received = sum(item["received_packets"] for item in attempted)
        report["loads"][label] = {
            "scheduled_invocations": scheduled_count,
            "scored_invocations": len(runs),
            "invalid_or_uncollected": reasons_by_load[label],
            "flow_coverage": {
                "scored_flows": scored_primary_flows,
                "expected_flows_across_all_scheduled_invocations": expected_flow_exposures,
                "fraction": scored_primary_flows / expected_flow_exposures if expected_flow_exposures else None,
            },
            "packet_delivery": {
                "ingress_packets": ingress,
                "router_egress_packets": router_out,
                "receiver_packets": received,
                "loss_before_router_egress_fraction": (ingress - router_out) / ingress if ingress else None,
                "loss_after_router_egress_fraction": (router_out - received) / router_out if router_out else None,
                "end_to_end_loss_fraction": (ingress - received) / ingress if ingress else None,
            },
            "all_attempted_packet_delivery_including_invalid_trials": {
                "attempted_trials_with_cohort_counts": len(attempted),
                "ingress_packets": attempted_ingress,
                "router_egress_packets": attempted_router,
                "receiver_packets": attempted_received,
                "loss_before_router_egress_fraction": (
                    (attempted_ingress - attempted_router) / attempted_ingress if attempted_ingress else None
                ),
                "loss_after_router_egress_fraction": (
                    (attempted_router - attempted_received) / attempted_router if attempted_router else None
                ),
                "end_to_end_loss_fraction": (
                    (attempted_ingress - attempted_received) / attempted_ingress if attempted_ingress else None
                ),
                "streams_with_zero_delivery": sum(item["streams_with_zero_delivery"] for item in attempted),
            },
            "primary_router_gap_seconds": {
                "mean_signed": _bootstrap(primary_signed, rng=rng),
                "mean_absolute": _bootstrap(primary_abs, rng=rng),
            },
            "secondary_application_gap_seconds": {
                "mean_signed": _bootstrap(app_signed, rng=rng),
                "mean_absolute": _bootstrap(app_abs, rng=rng),
            },
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=Path("runs/m5-heldout/plan.json"))
    parser.add_argument("--output", type=Path, default=Path("runs/m5-heldout/score.json"))
    args = parser.parse_args()
    try:
        report = score_plan(args.plan, args.output)
    except (FileNotFoundError, OSError, ValueError, TypeError, RuntimeError) as error:
        print(f"M5 scoring failed: {error}", file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                "status": "scored",
                "report": str(args.output),
                "loads": {
                    label: {
                        "scored_invocations": summary["scored_invocations"],
                        "flow_coverage": summary["flow_coverage"]["fraction"],
                        "mean_absolute_gap_seconds": summary["primary_router_gap_seconds"]["mean_absolute"]["mean"],
                    }
                    for label, summary in report["loads"].items()
                },
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
