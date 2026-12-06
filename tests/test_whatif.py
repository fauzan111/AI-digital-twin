from itertools import pairwise

import pytest
import torch
from pydantic import TypeAdapter, ValidationError
from third_party.datanetAPI import TimeDist

from twin.model import RouteNetFermi
from twin.whatif import (
    CapacityChange,
    LinkRemoval,
    Operation,
    Scenario,
    TrafficMultiplier,
    apply_change,
    scenario_to_tensors,
)


def _link(src, dst, tos=(0,), *, capacity=10000):
    return {
        "src": src,
        "dst": dst,
        "capacity_bits_per_time_unit": capacity,
        "scheduling_policy": "FIFO",
        "queues": [{"buffer_bits": 6400, "tos": tos}],
    }


def _flow(flow_id, route, tos=0, **traffic):
    return {
        "id": flow_id,
        "src": route[0],
        "dst": route[-1],
        "route": route,
        "tos": tos,
        "traffic": {"kind": "constant", "bit_rate": 1200.0, "packet_size_bits": 200.0, **traffic},
    }


@pytest.fixture
def raw_scenario():
    links = [
        _link("a", "c", (0, 1)),
        _link("c", "d", (0, 1)),
        _link("a", "b"),
        _link("b", "d"),
        _link("a", "d", (0, 1, 2)),
        _link("d", "a"),
    ]
    links[0]["scheduling_policy"] = "WFQ"
    links[0]["queues"] = [
        {"buffer_bits": 2000, "tos": [0], "weight": 3},
        {"buffer_bits": 3200, "tos": [1], "weight": 1},
    ]
    return {
        "units": "native",
        "routing_policy": "shortest_path",
        "nodes": ["d", "b", "a", "c"],
        "links": links,
        "flows": [
            _flow("ticket α", ("a", "d")),
            _flow("0", ("a", "d"), 1, kind="on_off", avg_on_time=1.0, avg_off_time=3.0),
            _flow("isolated", ("a", "d"), 2, kind="poisson", truncation_factor=10),
            _flow("unchanged", ("a", "c", "d")),
            _flow("reverse", ("d", "a")),
        ],
    }


def test_directed_removal_reroutes_only_affected_flows_with_stable_ties(raw_scenario):
    baseline = Scenario.model_validate(raw_scenario)
    snapshot = baseline.model_dump()
    action = LinkRemoval(src="a", dst="d")
    candidate = apply_change(baseline, action)

    expected = {
        "ticket α": ("a", "b", "d"),
        "0": ("a", "c", "d"),
        "unchanged": ("a", "c", "d"),
        "reverse": ("d", "a"),
    }
    assert {flow.id: flow.route for flow in candidate.scenario.flows} == expected
    assert candidate.disconnected_flow_ids == ("isolated",)
    assert baseline.model_dump() == snapshot
    edges = {(link.src, link.dst) for link in candidate.scenario.links}
    assert ("a", "d") not in edges and ("d", "a") in edges
    assert all(hop in edges for route in expected.values() for hop in pairwise(route))

    raw_scenario["links"].reverse()
    reversed_input = apply_change(Scenario.model_validate(raw_scenario), action)
    assert {flow.id: flow.route for flow in reversed_input.scenario.flows} == expected


def test_traffic_and_capacity_are_functional_and_directed(raw_scenario):
    baseline = Scenario.model_validate(raw_scenario)
    assert apply_change(baseline, None).scenario is baseline
    multiplier = TypeAdapter(Operation).validate_python(
        {"kind": "traffic_multiplier", "factor": 2, "flow_ids": ["0"]}
    )
    doubled = apply_change(baseline, multiplier).scenario
    assert doubled.flows[1].traffic.bit_rate == 2400
    assert baseline.flows[1].traffic.bit_rate == 1200
    assert doubled.flows[0] == baseline.flows[0]
    doubled_tensors = scenario_to_tensors(doubled)
    assert doubled_tensors.sample.distributions[1].time_parameters == {
        "EqLambda": 2400.0,
        "AvgTOn": 1.0,
        "AvgTOff": 3.0,
        "PktsLambdaOn": 48.0,
    }

    reduced = apply_change(
        baseline, CapacityChange(src="a", dst="d", capacity_bits_per_time_unit=5000)
    ).scenario
    capacities = {(link.src, link.dst): link.capacity_bits_per_time_unit for link in reduced.links}
    assert capacities["a", "d"] == 5000 and capacities["d", "a"] == 10000
    assert reduced.flows == baseline.flows
    with pytest.raises(ValueError, match="Unknown directed link"):
        apply_change(baseline, CapacityChange(src="d", dst="c", capacity_bits_per_time_unit=5000))
    with pytest.raises(ValueError, match="Unknown flow IDs"):
        apply_change(baseline, TrafficMultiplier(factor=2, flow_ids=("unknown",)))


def test_model_adapter_preserves_external_ids_and_elects_correct_queues(raw_scenario):
    baseline = Scenario.model_validate(raw_scenario)
    selected = apply_change(baseline, LinkRemoval(src="a", dst="d")).scenario
    converted = scenario_to_tensors(selected)
    sample = converted.sample

    assert converted.flow_ids == ("ticket α", "0", "unchanged", "reverse")
    assert sample.flow_ids == ((0, 3, 0), (0, 3, 1), (0, 3, 2), (3, 0, 0))
    assert sample.link_ids == ((0, 1), (0, 2), (1, 3), (2, 3), (3, 0))
    assert sample.path_links.tolist() == [[0, 2], [1, 3], [1, 3], [4, -1]]
    assert sample.path_queues.tolist() == [[0, 3], [2, 4], [1, 4], [5, -1]]
    assert sample.queue_weight.tolist() == [0, 3, 1, 0, 0, 0]
    assert sample.path_mask.tolist() == [[True, True], [True, True], [True, True], [True, False]]
    assert sample.mean_delay.tolist() == [0, 0, 0, 0]
    assert not sample.delay_mask.any()
    assert tuple(
        distribution.time_code for distribution in scenario_to_tensors(baseline).sample.distributions
    ) == (
        TimeDist.DETERMINISTIC_T,
        TimeDist.ONOFF_T,
        TimeDist.EXPONENTIAL_T,
        TimeDist.DETERMINISTIC_T,
        TimeDist.DETERMINISTIC_T,
    )
    with torch.inference_mode():
        predicted = RouteNetFermi(hidden_dim=4, rounds=2)(sample)
    assert predicted.shape == (4,)
    assert torch.all(torch.isfinite(predicted) & (predicted > 0))


def test_removing_final_link_produces_explicit_disconnection():
    scenario = Scenario.model_validate(
        {
            "units": "native",
            "routing_policy": "shortest_path",
            "nodes": ["a", "b"],
            "links": [_link("a", "b")],
            "flows": [_flow("demand", ("a", "b"))],
        }
    )
    candidate = apply_change(scenario, LinkRemoval(src="a", dst="b"))
    assert candidate.disconnected_flow_ids == ("demand",)
    result = scenario_to_tensors(candidate.scenario)
    assert not result.flow_ids and not result.sample.link_ids
    assert result.sample.path_links.shape == (0, 0)


@pytest.mark.parametrize(
    ("patch", "message"),
    [
        (lambda x: x.update(units="ms"), "native"),
        (lambda x: x["nodes"].append("a"), "Node IDs must be unique"),
        (lambda x: x["links"].append(x["links"][0]), "Duplicate directed link"),
        (lambda x: x["flows"].append(x["flows"][0]), "Flow IDs must be unique"),
        (lambda x: x["flows"][0].update(route=["a", "d", "a", "d"]), "route repeats a node"),
        (lambda x: x["flows"][0].update(tos=3), "has no ToS 3 queue"),
        (lambda x: x["flows"][0].update(route=["a", "x", "d"]), "uses a missing directed link"),
        (lambda x: x["links"][0].update(capacity_bits_per_time_unit=0), "greater than or equal"),
        (lambda x: x["flows"][0]["traffic"].update(bit_rate=float("nan")), "finite"),
    ],
)
def test_schema_rejects_invalid_topologies_routes_and_units(raw_scenario, patch, message):
    patch(raw_scenario)
    with pytest.raises(ValidationError, match=message):
        Scenario.model_validate(raw_scenario)
