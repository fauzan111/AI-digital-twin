import asyncio
import json
from importlib.util import find_spec

import numpy as np
import pytest
import torch

from twin.service import (
    ModelUnavailableError,
    PredictionUnavailableError,
    WhatIfRequest,
    WhatIfService,
    create_app,
)
from twin.traffic import configured_traffic

needs_fastapi = pytest.mark.skipif(find_spec("fastapi") is None, reason="FastAPI requires the api extra")


async def post_asgi(app, payload: bytes, *, path: str = "/what-if") -> tuple[int, bytes]:
    """Send a JSON POST through FastAPI without opening a socket."""
    messages = []
    requests = iter(({"type": "http.request", "body": payload, "more_body": False},))

    async def receive():
        return next(requests, {"type": "http.disconnect"})

    async def send(message):
        messages.append(message)

    await app(
        {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.4"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": path,
            "root_path": "",
            "query_string": b"",
            "headers": [(b"content-type", b"application/json")],
        },
        receive,
        send,
    )
    return messages[0]["status"], b"".join(message["body"] for message in messages[1:])


def _post(app, payload: dict, *, path: str = "/what-if") -> tuple[int, dict]:
    async def request():
        async with app.router.lifespan_context(app):
            status, body = await post_asgi(app, json.dumps(payload).encode(), path=path)
            return status, json.loads(body)

    return asyncio.run(request())


@pytest.fixture
def scenario_payload() -> dict:
    def link(src: str, dst: str, capacity: float) -> dict:
        return {
            "src": src,
            "dst": dst,
            "capacity_bits_per_time_unit": capacity,
            "scheduling_policy": "FIFO",
            "queues": [{"buffer_bits": 8000, "tos": [0], "weight": 0.0}],
        }

    def flow(flow_id: str, route: list[str], packet_size: int) -> dict:
        return {
            "id": flow_id,
            "src": route[0],
            "dst": route[-1],
            "route": route,
            "tos": 0,
            "traffic": {"kind": "constant", "bit_rate": 40, "packet_size_bits": packet_size},
        }

    return {
        "units": "native",
        "routing_policy": "shortest_path",
        "nodes": ["A", "B", "C", "D"],
        "links": [
            link("A", "B", 1000), link("B", "D", 2000), link("A", "C", 2000),
            link("C", "D", 2000), link("D", "A", 1000),
        ],
        "flows": [
            flow("return", ["D", "A"], 200),
            flow("forward", ["A", "B", "D"], 100),
            flow("terminal", ["A", "B"], 100),
        ],
    }


def _serialization(sample):
    _, packet_bits = configured_traffic(sample)
    capacity = sample.link_capacity_bits_per_time_unit
    hop_time = torch.zeros_like(sample.path_links, dtype=capacity.dtype)
    hop_time[sample.path_mask] = capacity[sample.path_links[sample.path_mask]].reciprocal()
    return (packet_bits * hop_time.sum(axis=1)).numpy()


@needs_fastapi
def test_link_removal_preserves_id_alignment_and_reports_disconnect(scenario_payload):
    service = WhatIfService({"learned": _serialization})
    payload = {
        "scenario": scenario_payload,
        "operation": {"kind": "link_removal", "src": "A", "dst": "B"},
    }
    request = WhatIfRequest.model_validate(payload)
    result = service.compare(request)
    returned, forwarded, terminal = result.flows

    assert [item.flow_id for item in result.flows] == ["return", "forward", "terminal"]
    assert returned.before.mean_delay == pytest.approx(0.2)
    assert returned.delta == 0
    assert forwarded.before.route == ("A", "B", "D")
    assert forwarded.after.route == ("A", "C", "D")
    assert forwarded.before.mean_delay == pytest.approx(0.15)
    assert forwarded.after.mean_delay == pytest.approx(0.1)
    assert forwarded.delta == pytest.approx(-0.05)
    assert terminal.before.status == "predicted"
    assert terminal.after.status == "disconnected"
    assert terminal.after.route is terminal.after.mean_delay is terminal.delta is None
    assert request.scenario.flows[1].route == ("A", "B", "D")

    status, body = _post(create_app(lambda: service), payload)
    assert status == 200
    assert body == result.model_dump(mode="json")


@needs_fastapi
def test_model_selection_scale_and_no_change_model_reuse(scenario_payload):
    calls = []

    def learned(sample):
        calls.append("learned")
        return _serialization(sample)

    def gnn(sample):
        calls.append("gnn")
        rate, _ = configured_traffic(sample)
        return rate / 100

    service = WhatIfService({"learned": learned, "route_net_fermi": gnn})
    request = WhatIfRequest.model_validate({"scenario": scenario_payload})
    unchanged = service.compare(request)
    assert unchanged.model == "learned"
    assert calls == ["learned"]
    assert all(flow.delta == 0 for flow in unchanged.flows)

    status, body = _post(
        create_app(lambda: service),
        {
            "scenario": scenario_payload,
            "model": "route_net_fermi",
            "operation": {"kind": "traffic_multiplier", "factor": 2, "flow_ids": ["forward"]},
        },
    )
    assert status == 200
    assert calls == ["learned", "gnn", "gnn"]
    assert body["model"] == "route_net_fermi"
    assert [flow["delta"] for flow in body["flows"]] == pytest.approx([0, 0.4, 0])


@needs_fastapi
def test_capacity_change_and_unsupported_predictions_are_json_safe(scenario_payload):
    def predict(sample):
        delays = _serialization(sample)
        delays[0] = np.nan
        return delays

    service = WhatIfService({"learned": predict})
    payload = {
        "scenario": scenario_payload,
        "operation": {
            "kind": "capacity_change", "src": "A", "dst": "B",
            "capacity_bits_per_time_unit": 2000,
        },
    }
    status, body = _post(create_app(lambda: service), payload)
    assert status == 200
    assert sum(flow["before"]["status"] == "unsupported" for flow in body["flows"]) == 1
    for flow in body["flows"]:
        assert flow["before"]["route"] == flow["after"]["route"]
        if flow["before"]["status"] == "unsupported":
            assert flow["before"]["mean_delay"] is flow["after"]["mean_delay"] is flow["delta"] is None
    assert any(flow["delta"] == pytest.approx(-0.05) for flow in body["flows"])


@needs_fastapi
def test_api_rejects_bad_inputs_and_unconfigured_model(scenario_payload):
    service = WhatIfService({"learned": _serialization})
    app = create_app(lambda: service)
    missing_link = {"kind": "link_removal", "src": "B", "dst": "A"}
    assert _post(app, {"scenario": scenario_payload, "operation": missing_link})[0] == 422
    assert _post(app, {"scenario": scenario_payload, "model": "unknown"})[0] == 422
    assert _post(app, {"scenario": {**scenario_payload, "units": "ms"}})[0] == 422

    request = {"scenario": scenario_payload, "model": "route_net_fermi"}
    assert _post(app, request)[0] == 503
    with pytest.raises(ModelUnavailableError):
        service.compare(WhatIfRequest.model_validate(request))


@needs_fastapi
def test_nonfinite_input_returns_json_validation_error(scenario_payload):
    scenario_payload["links"][0]["capacity_bits_per_time_unit"] = float("nan")
    service = WhatIfService({"learned": _serialization})
    status, body = _post(create_app(lambda: service), {"scenario": scenario_payload})
    assert status == 422
    assert body["detail"][0]["type"] == "finite_number"
    assert body["detail"][0]["loc"][-1] == "capacity_bits_per_time_unit"


@needs_fastapi
def test_prediction_failure_returns_service_unavailable(scenario_payload):
    def predict(_sample):
        raise RuntimeError("predictor failure")

    service = WhatIfService({"learned": predict})
    payload = {"scenario": scenario_payload}
    status, body = _post(create_app(lambda: service), payload)
    assert status == 503
    assert body["detail"] == "The predictor could not calculate delays"
    with pytest.raises(PredictionUnavailableError):
        service.compare(WhatIfRequest.model_validate(payload))


@needs_fastapi
def test_predict_endpoint_returns_single_scenario_flow_predictions(scenario_payload):
    calls = []

    def gnn(sample):
        calls.append("gnn")
        return _serialization(sample)

    service = WhatIfService({"route_net_fermi": gnn}, {"route_net_fermi": "test-checkpoint-sha"})
    payload = {"scenario": scenario_payload, "model": "route_net_fermi"}
    status, body = _post(create_app(lambda: service), payload, path="/predict")

    assert status == 200
    assert calls == ["gnn"]
    assert body["model"] == "route_net_fermi"
    assert body["units"] == "native"
    assert body["checkpoint_sha256"] == "test-checkpoint-sha"
    assert [item["flow_id"] for item in body["flows"]] == ["return", "forward", "terminal"]
    assert [item["status"] for item in body["flows"]] == ["predicted"] * 3
    assert [item["mean_delay"] for item in body["flows"]] == pytest.approx([0.2, 0.15, 0.1])


@needs_fastapi
def test_predict_endpoint_handles_unavailable_and_unsupported_predictions(scenario_payload):
    unavailable = WhatIfService({"learned": _serialization})
    unavailable_status, unavailable_body = _post(
        create_app(lambda: unavailable),
        {"scenario": scenario_payload, "model": "route_net_fermi"},
        path="/predict",
    )
    assert unavailable_status == 503
    assert unavailable_body["detail"] == "Model 'route_net_fermi' is unavailable"

    def unsupported(sample):
        values = _serialization(sample)
        values[1] = np.nan
        return values

    service = WhatIfService({"route_net_fermi": unsupported})
    status, body = _post(
        create_app(lambda: service),
        {"scenario": scenario_payload, "model": "route_net_fermi"},
        path="/predict",
    )
    assert status == 200
    assert [item["status"] for item in body["flows"]] == ["predicted", "unsupported", "predicted"]
    assert body["flows"][1]["route"] == ["A", "B", "D"]
    assert body["flows"][1]["mean_delay"] is None


@needs_fastapi
def test_app_loads_the_service_once_per_startup(scenario_payload):
    calls = []

    def load():
        calls.append("loaded")
        return WhatIfService({"learned": _serialization})

    async def run():
        app = create_app(load)
        payload = json.dumps({"scenario": scenario_payload}).encode()
        async with app.router.lifespan_context(app):
            first = await post_asgi(app, payload)
            second = await post_asgi(app, payload)
        assert first[0] == second[0] == 200
        assert first[1] == second[1]

    asyncio.run(run())
    assert calls == ["loaded"]


def test_all_disconnected_candidate_skips_empty_inference(scenario_payload):
    calls = []

    def predict(sample):
        calls.append(len(sample.flow_ids))
        return _serialization(sample)

    scenario_payload["flows"] = [scenario_payload["flows"][2]]
    request = WhatIfRequest.model_validate({
        "scenario": scenario_payload,
        "operation": {"kind": "link_removal", "src": "A", "dst": "B"},
    })
    result = WhatIfService({"learned": predict}).compare(request)
    assert calls == [1]
    assert len(result.flows) == 1
    assert result.flows[0].after.status == "disconnected"
