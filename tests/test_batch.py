from dataclasses import replace

import torch

from twin.batch import collate_samples
from twin.data import SampleProvenance, SampleTensors, TrafficDistribution


def _sample() -> SampleTensors:
    distribution = TrafficDistribution(0, {}, 0, {"AvgPktSize": 100.0})
    return SampleTensors(
        provenance=SampleProvenance("train", "example.tar.gz", 0),
        flow_ids=((0, 2, 0), (1, 2, 0)),
        link_ids=((0, 1), (1, 2)),
        queue_ids=((0, 1, 0), (1, 2, 0), (1, 2, 1)),
        distributions=(distribution, distribution),
        flow_tos=torch.tensor([0, 1]),
        generated_bits_per_time_unit=torch.tensor([100.0, 200.0]),
        generated_packets_per_time_unit=torch.tensor([1.0, 2.0]),
        link_capacity_bits_per_time_unit=torch.tensor([500.0, 1000.0]),
        link_scheduling_policy=("FIFO", "WFQ"),
        queue_buffer_bits=torch.tensor([1600, 3200, 6400]),
        queue_weight=torch.tensor([0.0, 80.0, 20.0]),
        queue_links=torch.tensor([0, 1, 1]),
        path_links=torch.tensor([[0, 1], [1, -1]]),
        path_queues=torch.tensor([[0, 1], [2, -1]]),
        path_mask=torch.tensor([[True, True], [True, False]]),
        mean_delay=torch.tensor([0.5, 0.0]),
        delay_mask=torch.tensor([True, False]),
    )


def _one_hop_sample() -> SampleTensors:
    first = _sample()
    return SampleTensors(
        provenance=replace(first.provenance, sample_index=1),
        flow_ids=((0, 1, 0),),
        link_ids=first.link_ids[:1],
        queue_ids=first.queue_ids[:1],
        distributions=first.distributions[:1],
        flow_tos=first.flow_tos[:1],
        generated_bits_per_time_unit=torch.tensor([400.0]),
        generated_packets_per_time_unit=torch.tensor([4.0]),
        link_capacity_bits_per_time_unit=torch.tensor([2000.0]),
        link_scheduling_policy=first.link_scheduling_policy[:1],
        queue_buffer_bits=first.queue_buffer_bits[:1],
        queue_weight=first.queue_weight[:1],
        queue_links=torch.tensor([0]),
        path_links=torch.tensor([[0]]),
        path_queues=torch.tensor([[0]]),
        path_mask=torch.tensor([[True]]),
        mean_delay=torch.tensor([0.25]),
        delay_mask=torch.tensor([True]),
    )


def test_collate_preserves_graph_local_ids_and_aligns_global_indices():
    short, long = _one_hop_sample(), _sample()
    batch = collate_samples([short, long])

    assert batch.provenance == (short.provenance, long.provenance)
    assert batch.flow_ids == short.flow_ids + long.flow_ids
    assert batch.link_ids == short.link_ids + long.link_ids
    assert batch.queue_ids == short.queue_ids + long.queue_ids
    assert batch.distributions == short.distributions + long.distributions
    assert batch.link_scheduling_policy == ("FIFO", "FIFO", "WFQ")
    assert batch.flow_graph.tolist() == [0, 1, 1]
    assert batch.link_graph.tolist() == [0, 1, 1]
    assert batch.queue_graph.tolist() == [0, 1, 1, 1]
    assert batch.queue_links.tolist() == [0, 1, 2, 2]
    assert batch.path_links.tolist() == [[0, -1], [1, 2], [2, -1]]
    assert batch.path_queues.tolist() == [[0, -1], [1, 2], [3, -1]]
    assert batch.path_mask.tolist() == [[True, False], [True, True], [True, False]]
    assert batch.flow_tos.tolist() == [0, 0, 1]
    assert batch.queue_buffer_bits.tolist() == [1600, 1600, 3200, 6400]
    assert batch.queue_weight.tolist() == [0.0, 0.0, 80.0, 20.0]
    assert batch.mean_delay.tolist() == [0.25, 0.5, 0.0]
    assert batch.delay_mask.tolist() == [True, True, False]
    assert short.path_links.tolist() == [[0]]
    assert long.path_queues.tolist() == [[0, 1], [2, -1]]

    active_links = batch.path_links[batch.path_mask]
    active_queues = batch.path_queues[batch.path_mask]
    flow_graphs = batch.flow_graph[:, None].expand_as(batch.path_mask)[batch.path_mask]
    assert torch.equal(batch.queue_links[active_queues], active_links)
    assert torch.equal(batch.link_graph[active_links], flow_graphs)
    assert torch.equal(batch.queue_graph[active_queues], flow_graphs)

    torch.testing.assert_close(
        batch.link_utilization(), torch.cat([short.link_utilization(), long.link_utilization()])
    )
    torch.testing.assert_close(
        batch.transmission_delay(), torch.cat([short.transmission_delay(), long.transmission_delay()])
    )


def test_collate_tracks_graph_with_links_but_no_flows():
    sample = _one_hop_sample()
    idle = replace(
        sample,
        provenance=replace(sample.provenance, sample_index=2),
        flow_ids=(),
        distributions=(),
        flow_tos=sample.flow_tos[:0],
        generated_bits_per_time_unit=sample.generated_bits_per_time_unit[:0],
        generated_packets_per_time_unit=sample.generated_packets_per_time_unit[:0],
        path_links=sample.path_links[:0, :0],
        path_queues=sample.path_queues[:0, :0],
        path_mask=sample.path_mask[:0, :0],
        mean_delay=sample.mean_delay[:0],
        delay_mask=sample.delay_mask[:0],
    )
    batch = collate_samples([idle, sample, idle])

    assert batch.provenance == (idle.provenance, sample.provenance, idle.provenance)
    assert batch.flow_graph.tolist() == [1]
    assert batch.link_graph.tolist() == batch.queue_graph.tolist() == [0, 1, 2]
    assert batch.path_links.tolist() == batch.path_queues.tolist() == [[1]]
    torch.testing.assert_close(batch.link_utilization(), torch.tensor([0.0, 0.2, 0.0]))


def test_collate_empty_batch():
    batch = collate_samples([])

    assert batch.provenance == batch.flow_ids == batch.link_ids == batch.queue_ids == ()
    assert batch.path_links.shape == batch.path_queues.shape == batch.path_mask.shape == (0, 0)
    assert batch.flow_graph.shape == batch.link_graph.shape == batch.queue_graph.shape == (0,)
    assert batch.path_mask.dtype == batch.delay_mask.dtype == torch.bool
    assert batch.path_links.dtype == batch.path_queues.dtype == batch.queue_links.dtype == torch.long
    assert batch.link_utilization().shape == batch.transmission_delay().shape == (0,)
