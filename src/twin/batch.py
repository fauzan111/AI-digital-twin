"""Collate several network samples into a disjoint batch."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import chain

import torch
from torch import Tensor

from twin.data import (
    SampleProvenance,
    SampleTensors,
    TrafficDistribution,
    _link_utilization,
    _transmission_delay,
)


@dataclass(frozen=True)
class BatchedSamples:
    """Rows are contiguous by input graph and follow the order within that graph.

    Each graph's provenance is listed in input order, including graphs with no
    rows. IDs keep their graph-local meaning. The corresponding membership
    tensor identifies the graph for each row. Paths and queue-to-link indices
    refer to rows in the concatenated tensors, with -1 for padded hops.
    """

    provenance: tuple[SampleProvenance, ...]
    flow_ids: tuple[tuple[int, int, int], ...]
    link_ids: tuple[tuple[int, int], ...]
    queue_ids: tuple[tuple[int, int, int], ...]
    distributions: tuple[TrafficDistribution, ...]
    flow_graph: Tensor
    link_graph: Tensor
    queue_graph: Tensor
    flow_tos: Tensor
    generated_bits_per_time_unit: Tensor
    generated_packets_per_time_unit: Tensor
    link_capacity_bits_per_time_unit: Tensor
    link_scheduling_policy: tuple[str, ...]
    queue_buffer_bits: Tensor
    queue_weight: Tensor
    queue_links: Tensor
    path_links: Tensor
    path_queues: Tensor
    path_mask: Tensor
    mean_delay: Tensor
    delay_mask: Tensor

    def link_utilization(self) -> Tensor:
        """Offered load divided by capacity for each link in the batch."""
        return _link_utilization(
            self.link_capacity_bits_per_time_unit,
            self.generated_bits_per_time_unit,
            self.path_links,
            self.path_mask,
        )

    def transmission_delay(self) -> Tensor:
        """Sum the mean generated packet's serialization time for each flow."""
        return _transmission_delay(
            self.link_capacity_bits_per_time_unit,
            self.generated_bits_per_time_unit,
            self.generated_packets_per_time_unit,
            self.path_links,
            self.path_mask,
        )


def _concatenate(tensors: Iterable[Tensor], dtype: torch.dtype = torch.float32) -> Tensor:
    tensors = tuple(tensors)
    return torch.cat(tensors) if tensors else torch.empty(0, dtype=dtype)


def collate_samples(samples: Sequence[SampleTensors]) -> BatchedSamples:
    """Concatenate graph entities and pad paths to the longest path in the batch.

    All samples must use the same device. An empty sequence produces an empty
    CPU batch. The function does not modify the samples.
    """
    device = samples[0].path_links.device if samples else torch.device("cpu")
    shape = sum(len(sample.flow_ids) for sample in samples), max(
        (sample.path_links.shape[1] for sample in samples), default=0
    )
    path_links = torch.full(shape, -1, dtype=torch.long, device=device)
    path_queues = torch.full_like(path_links, -1)
    path_mask = torch.zeros(shape, dtype=torch.bool, device=device)
    flow_graph = torch.empty(shape[0], dtype=torch.long, device=device)
    link_graph = torch.empty(sum(len(sample.link_ids) for sample in samples), dtype=torch.long, device=device)
    queue_graph = torch.empty(sum(len(sample.queue_ids) for sample in samples), dtype=torch.long, device=device)
    queue_links = torch.empty_like(queue_graph)
    flow_offset = link_offset = queue_offset = 0
    for graph, sample in enumerate(samples):
        flow_end = flow_offset + len(sample.flow_ids)
        link_end = link_offset + len(sample.link_ids)
        queue_end = queue_offset + len(sample.queue_ids)
        flow_rows = slice(flow_offset, flow_end)
        link_rows = slice(link_offset, link_end)
        queue_rows = slice(queue_offset, queue_end)
        hops = slice(sample.path_links.shape[1])
        valid = sample.path_mask
        path_links[flow_rows, hops] = (sample.path_links + link_offset).masked_fill(~valid, -1)
        path_queues[flow_rows, hops] = (sample.path_queues + queue_offset).masked_fill(~valid, -1)
        path_mask[flow_rows, hops] = valid
        flow_graph[flow_rows] = graph
        link_graph[link_rows] = graph
        queue_graph[queue_rows] = graph
        queue_links[queue_rows] = sample.queue_links + link_offset
        flow_offset, link_offset, queue_offset = flow_end, link_end, queue_end

    return BatchedSamples(
        provenance=tuple(sample.provenance for sample in samples),
        flow_ids=tuple(chain.from_iterable(sample.flow_ids for sample in samples)),
        link_ids=tuple(chain.from_iterable(sample.link_ids for sample in samples)),
        queue_ids=tuple(chain.from_iterable(sample.queue_ids for sample in samples)),
        distributions=tuple(chain.from_iterable(sample.distributions for sample in samples)),
        flow_graph=flow_graph,
        link_graph=link_graph,
        queue_graph=queue_graph,
        flow_tos=_concatenate((sample.flow_tos for sample in samples), torch.long),
        generated_bits_per_time_unit=_concatenate(sample.generated_bits_per_time_unit for sample in samples),
        generated_packets_per_time_unit=_concatenate(
            sample.generated_packets_per_time_unit for sample in samples
        ),
        link_capacity_bits_per_time_unit=_concatenate(
            sample.link_capacity_bits_per_time_unit for sample in samples
        ),
        link_scheduling_policy=tuple(chain.from_iterable(sample.link_scheduling_policy for sample in samples)),
        queue_buffer_bits=_concatenate((sample.queue_buffer_bits for sample in samples), torch.long),
        queue_weight=_concatenate(sample.queue_weight for sample in samples),
        queue_links=queue_links,
        path_links=path_links,
        path_queues=path_queues,
        path_mask=path_mask,
        mean_delay=_concatenate(sample.mean_delay for sample in samples),
        delay_mask=_concatenate((sample.delay_mask for sample in samples), torch.bool),
    )
