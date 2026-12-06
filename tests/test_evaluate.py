import numpy as np
import pytest
import torch

from twin.data import SampleProvenance, SampleTensors, TrafficDistribution
from twin.evaluate import Evaluator


def _sample(delays: list[float], masks: list[bool], index: int = 0) -> SampleTensors:
    count = len(delays)
    routes = [[0, -1], [0, 1], [1, -1]]
    paths = torch.tensor([routes[row % len(routes)] for row in range(count)], dtype=torch.long).reshape(-1, 2)
    distributions = (
        TrafficDistribution(1, {}, 0, {}),
        TrafficDistribution(7, {"Distribution": "AR1-0"}, 0, {}),
        TrafficDistribution(7, {"Distribution": "AR1-1"}, 0, {}),
    )
    return SampleTensors(
        provenance=SampleProvenance("validation", "fixture.tar.gz", index),
        flow_ids=tuple((0, 1, row) for row in range(count)),
        link_ids=((0, 1), (1, 2)),
        queue_ids=((0, 1, 0), (1, 2, 0)),
        distributions=tuple(distributions[row % len(distributions)] for row in range(count)),
        flow_tos=torch.zeros(count, dtype=torch.long),
        generated_bits_per_time_unit=torch.ones(count),
        generated_packets_per_time_unit=torch.ones(count),
        link_capacity_bits_per_time_unit=torch.ones(2),
        link_scheduling_policy=("FIFO", "WFQ"),
        queue_buffer_bits=torch.ones(2, dtype=torch.long),
        queue_weight=torch.ones(2),
        queue_links=torch.tensor([0, 1]),
        path_links=paths,
        path_queues=paths.clone(),
        path_mask=paths >= 0,
        mean_delay=torch.tensor(delays, dtype=torch.float64),
        delay_mask=torch.tensor(masks, dtype=torch.bool),
    )


def test_scores_use_masked_targets_and_match_prediction_rows():
    evaluator = Evaluator(("a", "b"), min_delay=0.01)
    sample = _sample([1, 2, 4, 8, 0.01, 0, np.nan], [True, True, True, False, True, True, True])
    evaluator.update(
        sample,
        {
            "a": torch.tensor([1, 3, np.nan, 1, 1, 1, 1]),
            "b": np.array([2, 2, 6, 1, 1, 1, 1]),
        },
    )
    evaluator.update(
        _sample([10, 11], [True, True], index=1),
        {"a": np.array([14, np.inf]), "b": torch.tensor([10, np.nan])},
    )
    report = evaluator.summary()
    overall = report["overall"]

    assert report["min_delay_exclusive"] == 0.01
    assert overall["graphs"] == overall["eligible_graphs"] == 2
    assert overall["active_flows"] == 9
    assert overall["invalid_labels"] == 3
    assert overall["near_zero_labels"] == 1
    assert overall["eligible_flows"] == 5
    assert overall["shared_predicted_flows"] == 3
    assert overall["shared_coverage"] == pytest.approx(0.6)

    a = overall["models"]["a"]
    b = overall["models"]["b"]
    assert a["own"] == a["shared"]
    assert a["own"]["coverage"] == pytest.approx(0.6)
    assert b["own"]["coverage"] == pytest.approx(0.8)
    assert b["shared"]["coverage"] == pytest.approx(0.6)
    assert a["own"]["per_flow"] == pytest.approx({"mae": 5 / 3, "mape_percent": 30, "r2": 1 - 17 / (146 / 3)})
    assert a["own"]["graph_macro"] == pytest.approx(
        {"graphs": 2, "r2_graphs": 1, "mae": 2.25, "mape_percent": 32.5, "r2": -1}
    )
    assert b["own"]["per_flow"]["mae"] == pytest.approx(0.75)
    assert b["shared"]["per_flow"]["mae"] == pytest.approx(1 / 3)
    assert b["shared"]["per_flow"]["mape_percent"] == pytest.approx(100 / 3)

    groups = report["groups"]
    assert groups["topology_size"]["3"] == overall
    assert groups["scheduling"]["FIFO+WFQ"]["eligible_flows"] == 2
    assert groups["scheduling"]["FIFO+WFQ"]["shared_predicted_flows"] == 1
    assert groups["scheduling"]["WFQ"]["eligible_flows"] == 1
    assert groups["scheduling"]["WFQ"]["shared_predicted_flows"] == 0
    assert groups["traffic_model"]["EXTERNAL_PY_T/AR1-0"]["eligible_flows"] == 2
    assert groups["traffic_model"]["EXTERNAL_PY_T/AR1-1"]["eligible_flows"] == 1


def test_merge_preserves_grouped_moments_and_macro_denominators():
    single = Evaluator(("model",))
    separate = [Evaluator(("model",)), Evaluator(("model",))]
    pairs = (
        (_sample([2, 2], [True, True]), np.array([1, 3])),
        (_sample([3, 5], [True, True], index=1), np.array([4, 5])),
    )
    for batch, (sample, predictions) in zip(separate, pairs, strict=True):
        single.update(sample, {"model": predictions})
        batch.update(sample, {"model": predictions})
    separate[0].merge(separate[1])

    assert separate[0].summary() == single.summary()
    summary = single.summary()["overall"]["models"]["model"]["own"]
    assert summary["per_flow"]["r2"] == pytest.approx(1 - 3 / 6)
    assert summary["graph_macro"]["r2"] == pytest.approx(0.5)
    assert summary["graph_macro"]["r2_graphs"] == 1
    with pytest.raises(ValueError, match="matching models"):
        single.merge(Evaluator(("different",)))


def test_unsupported_empty_and_misaligned_predictions():
    sample = _sample([1], [True])
    evaluator = Evaluator(("a", "b"))
    with pytest.raises(ValueError, match="registered models"):
        evaluator.update(sample, {"a": np.ones(1)})
    with pytest.raises(ValueError, match="must have shape"):
        evaluator.update(sample, {"a": np.ones((1, 1)), "b": np.ones(1)})
    assert evaluator.summary()["overall"]["graphs"] == 0

    evaluator.update(sample, {"a": np.array([np.nan]), "b": np.array([np.inf])})
    empty = _sample([], [], index=1)
    evaluator.update(empty, {"a": np.empty(0), "b": np.empty(0)})
    summary = evaluator.summary()["overall"]
    assert summary["graphs"] == 2
    assert summary["eligible_graphs"] == 1
    assert summary["shared_coverage"] == 0
    assert summary["models"]["a"]["own"]["per_flow"] == {"mae": None, "mape_percent": None, "r2": None}
    assert summary["models"]["b"]["shared"]["graph_macro"]["graphs"] == 0


def test_constant_float64_targets_do_not_produce_roundoff_r_squared():
    evaluator = Evaluator(("model",))
    for index, count in enumerate((3, 7)):
        evaluator.update(
            _sample([0.1] * count, [True] * count, index=index),
            {"model": np.full(count, 0.2)},
        )
    summary = evaluator.summary()["overall"]["models"]["model"]["own"]
    assert summary["per_flow"]["r2"] is None
    assert summary["graph_macro"]["r2"] is None
    assert summary["graph_macro"]["r2_graphs"] == 0
