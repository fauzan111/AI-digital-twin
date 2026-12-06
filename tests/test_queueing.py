from dataclasses import replace

import pytest
import torch
from third_party.datanetAPI import SizeDist

from twin.data import SampleProvenance, SampleTensors, TrafficDistribution
from twin.queueing import queueing_delays
from twin.traffic import configured_traffic


@pytest.fixture
def sample() -> SampleTensors:
    return SampleTensors(
        provenance=SampleProvenance("train", "fixture.tar.gz", 0),
        flow_ids=((0, 2, 0), (1, 2, 0), (2, 3, 0)),
        link_ids=((0, 1), (1, 2), (2, 3)),
        queue_ids=((0, 1, 0), (1, 2, 0), (2, 3, 0)),
        distributions=(
            TrafficDistribution(0, {"EqLambda": 100.0}, 0, {"AvgPktSize": 100.0}),
            TrafficDistribution(0, {"EqLambda": 300.0}, 0, {"AvgPktSize": 150.0}),
            TrafficDistribution(0, {"EqLambda": 100.0}, 0, {"AvgPktSize": 100.0}),
        ),
        flow_tos=torch.zeros(3, dtype=torch.long),
        generated_bits_per_time_unit=torch.tensor([100.0, 300.0, 100.0]),
        generated_packets_per_time_unit=torch.tensor([1.0, 2.0, 1.0]),
        link_capacity_bits_per_time_unit=torch.tensor([1000.0, 800.0, 1000.0]),
        link_scheduling_policy=("FIFO",) * 3,
        queue_buffer_bits=torch.full((3,), 6400, dtype=torch.long),
        queue_weight=torch.zeros(3),
        queue_links=torch.arange(3),
        path_links=torch.tensor([[0, 1], [1, -1], [2, -1]]),
        path_queues=torch.tensor([[0, 1], [1, -1], [2, -1]]),
        path_mask=torch.tensor([[True, True], [True, False], [True, False]]),
        mean_delay=torch.tensor([0.3, 0.4, 0.12]),
        delay_mask=torch.tensor([True, True, True]),
    )


def test_queueing_uses_shared_hop_service_time_and_per_flow_transmission(sample):
    predictions = queueing_delays(sample)

    # A 100-bit packet takes 0.225 time units across two links.
    # At the shared 800-bit link the mean service is 400 / 3 / 800 = 1/6
    # and the offered utilization is 0.5, so the M/M/1 wait is also 1/6.
    transmission = torch.tensor([0.225, 0.1875, 0.1])
    wait = torch.tensor([0.1 / 9 + 1 / 6, 1 / 6, 0.1 / 9])
    torch.testing.assert_close(predictions["mm1"], transmission + wait)
    torch.testing.assert_close(predictions["md1"], transmission + 0.5 * wait)


@pytest.mark.parametrize("shared_capacity", [400.0, 200.0])
def test_queueing_marks_only_paths_touching_nonstationary_link(sample, shared_capacity):
    modified = replace(sample, link_capacity_bits_per_time_unit=torch.tensor([1000.0, shared_capacity, 1000.0]))
    predictions = queueing_delays(modified)

    for delays in predictions.values():
        assert torch.isnan(delays[:2]).all()
        assert torch.isfinite(delays).tolist() == [False, False, True]


def test_queueing_predictions_are_independent_of_simulation_results(sample):
    modified = replace(
        sample,
        generated_bits_per_time_unit=torch.full((3,), 100_000.0),
        generated_packets_per_time_unit=torch.full((3,), 0.1),
        mean_delay=torch.full((3,), torch.nan),
        delay_mask=torch.zeros(3, dtype=torch.bool),
    )
    torch.testing.assert_close(queueing_delays(sample), queueing_delays(modified))


@pytest.mark.parametrize(
    ("distribution", "error"),
    [
        (TrafficDistribution(0, {}, 0, {"AvgPktSize": 100.0}), "requires a configured"),
        (TrafficDistribution(0, {"EqLambda": 100.0}, 0, {"AvgPktSize": 0.0}), "requires finite positive"),
        (
            TrafficDistribution(0, {"EqLambda": 100.0}, SizeDist.TRACE_S, {"AvgPktSize": 100.0}),
            "has no configured mean packet size",
        ),
    ],
)
def test_configured_traffic_requires_inputs_available_before_simulation(sample, distribution, error):
    modified = replace(sample, distributions=(distribution, *sample.distributions[1:]))
    with pytest.raises(ValueError, match=error):
        configured_traffic(modified)
