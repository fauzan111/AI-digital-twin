"""Measure warm local ASGI what-if latency with both fitted predictors."""

import argparse
import asyncio
import json
import platform
from collections import defaultdict
from hashlib import file_digest
from pathlib import Path
from time import perf_counter

import networkx as nx
import numpy as np
import torch

from twin.service import WhatIfRequest, WhatIfService, create_app, load_local_service


def _link(src: str, dst: str) -> dict:
    return {
        "src": src,
        "dst": dst,
        "capacity_bits_per_time_unit": 100_000.0,
        "scheduling_policy": "FIFO",
        "queues": [{"buffer_bits": 16_000, "tos": [0], "weight": 0}],
    }


def _flow(src: str, dst: str, route: list[str], index: int) -> dict:
    return {
        "id": f"flow-{index:05d}",
        "src": src,
        "dst": dst,
        "route": route,
        "tos": 0,
        "traffic": {"kind": "constant", "bit_rate": 500.0 + index % 200, "packet_size_bits": 1000.0},
    }


def _scenario(node_count: int, flows_per_node: int) -> dict:
    nodes = [f"n{index:03d}" for index in range(node_count)]
    graph = nx.DiGraph()
    graph.add_nodes_from(nodes)
    for index, src in enumerate(nodes):
        for offset in (1, -1, max(2, node_count // 7)):
            graph.add_edge(src, nodes[(index + offset) % node_count])
    flows = []
    for index, src in enumerate(nodes):
        routes = nx.single_source_shortest_path(graph, src)
        for offset in range(1, flows_per_node + 1):
            dst = nodes[(index + offset * (node_count - 1)) % node_count]
            flows.append(_flow(src, dst, routes[dst], len(flows)))
    return {
        "units": "native",
        "routing_policy": "shortest_path",
        "nodes": nodes,
        "links": [_link(src, dst) for src, dst in graph.edges],
        "flows": flows,
    }


async def _post(app, body: bytes) -> tuple[int, bytes]:
    status = None
    data = bytearray()
    received = False

    async def receive():
        nonlocal received
        if received:
            return {"type": "http.disconnect"}
        received = True
        return {"type": "http.request", "body": body, "more_body": False}

    async def send(message):
        nonlocal status
        if message["type"] == "http.response.start":
            status = message["status"]
        elif message["type"] == "http.response.body":
            data.extend(message.get("body", b""))

    await app(
        {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.4"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/what-if",
            "root_path": "",
            "query_string": b"",
            "headers": [(b"content-type", b"application/json")],
            "client": ("127.0.0.1", 1),
            "server": ("127.0.0.1", 8000),
        },
        receive,
        send,
    )
    if status is None:
        raise RuntimeError("The app returned no ASGI response")
    return status, bytes(data)


def _request(scenario: dict, operation: dict | None, model: str) -> bytes:
    return json.dumps({"scenario": scenario, "operation": operation, "model": model}).encode()


async def _smoke_operations(app, service: WhatIfService) -> None:
    scenario = {
        "units": "native",
        "routing_policy": "shortest_path",
        "nodes": ["A", "B", "C"],
        "links": [_link("A", "B"), _link("B", "C"), _link("A", "C")],
        "flows": [_flow("A", "C", ["A", "B", "C"], 0), _flow("B", "C", ["B", "C"], 1)],
    }
    operations = (
        None,
        {"kind": "traffic_multiplier", "factor": 1.2},
        {"kind": "capacity_change", "src": "B", "dst": "C", "capacity_bits_per_time_unit": 50_000.0},
        {"kind": "link_removal", "src": "B", "dst": "C"},
    )
    for model in service.predictors:
        baseline = None
        for operation in operations:
            request = _request(scenario, operation, model)
            status, body = await _post(app, request)
            result = json.loads(body)
            if status != 200:
                raise RuntimeError(f"{model}: operation failed with {status}: {result}")
            assert result == service.compare(WhatIfRequest.model_validate_json(request)).model_dump(
                mode="json"
            )
            assert result["model"] == model and result["units"] == "native"
            rows = result["flows"]
            assert [row["flow_id"] for row in rows] == ["flow-00000", "flow-00001"]
            before = [row["before"] for row in rows]
            assert all(state["status"] == "predicted" and state["mean_delay"] > 0 for state in before)
            if operation is None:
                baseline = before
                assert all(row["before"] == row["after"] and row["delta"] == 0 for row in rows)
            else:
                assert before == baseline
            if operation and operation["kind"] == "link_removal":
                assert rows[0]["after"]["route"] == ["A", "C"] and rows[0]["after"]["status"] == "predicted"
                assert rows[1]["after"]["status"] == "disconnected"
                assert rows[1]["delta"] is None
            else:
                assert all(
                    row["after"]["status"] == "predicted" and row["before"]["route"] == row["after"]["route"]
                    for row in rows
                )


def _stats(seconds: list[float]) -> dict:
    return {
        "p50_ms": float(np.percentile(seconds, 50)) * 1000,
        "p95_ms": float(np.percentile(seconds, 95)) * 1000,
    }


async def _benchmark(app, service: WhatIfService, elapsed, warmups: int, repeats: int) -> list[dict]:
    results = []
    async with app.router.lifespan_context(app):
        await _smoke_operations(app, service)
        for nodes, flows_per_node in ((10, 9), (50, 20), (300, 10)):
            scenario = _scenario(nodes, flows_per_node)
            flow_count = len(scenario["flows"])
            for model in service.predictors:
                body = _request(scenario, {"kind": "traffic_multiplier", "factor": 1.2}, model)
                request_times = []
                predictor_times = []
                for iteration in range(warmups + repeats):
                    elapsed[model] = 0.0
                    start = perf_counter()
                    status, response = await _post(app, body)
                    duration = perf_counter() - start
                    if status != 200 or len(json.loads(response)["flows"]) != flow_count:
                        raise RuntimeError(f"{model} on {nodes} nodes returned {status}: {response[:500]}")
                    if iteration >= warmups:
                        request_times.append(duration)
                        predictor_times.append(elapsed[model])
                row = {
                    "nodes": nodes,
                    "links": len(scenario["links"]),
                    "flows": flow_count,
                    "model": model,
                    "asgi_request": _stats(request_times),
                    "predictor_before_and_after": _stats(predictor_times),
                }
                results.append(row)
                print(json.dumps(row), flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("data/raw/all_mixed"))
    parser.add_argument("--gnn-checkpoint", type=Path, default=Path("checkpoints/m3-full.pt"))
    parser.add_argument("--output", type=Path, default=Path("runs/m4-latency.json"))
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--cpu-threads", type=int, default=2)
    args = parser.parse_args()
    if min(args.warmups, args.repeats, args.cpu_threads) < 1:
        parser.error("warmups, repeats and CPU threads must be positive")
    torch.set_num_threads(args.cpu_threads)

    start = perf_counter()
    loaded = load_local_service(args.dataset_root, gnn_checkpoint=args.gnn_checkpoint)
    startup = perf_counter() - start
    elapsed = defaultdict(float)

    def timed(name, predict):
        def call(sample):
            start = perf_counter()
            result = predict(sample)
            elapsed[name] += perf_counter() - start
            return result

        return call

    predictors = {name: timed(name, predict) for name, predict in loaded.predictors.items()}
    service = WhatIfService(predictors)
    app = create_app(lambda: service)
    results = asyncio.run(_benchmark(app, service, elapsed, args.warmups, args.repeats))
    with args.gnn_checkpoint.open("rb") as stream:
        checkpoint_sha256 = file_digest(stream, "sha256").hexdigest()
    report = {
        "platform": f"{platform.system()} {platform.machine()}",
        "torch_version": str(torch.__version__),
        "device": "cpu",
        "cpu_threads": args.cpu_threads,
        "operation": "traffic_multiplier",
        "verified_direct_asgi_parity": ["unchanged", "traffic_multiplier", "capacity_change", "link_removal"],
        "warmups": args.warmups,
        "repeats": args.repeats,
        "model_setup_seconds": startup,
        "gnn_checkpoint_sha256": checkpoint_sha256,
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
