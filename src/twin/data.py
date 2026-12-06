"""Convert one RouteNet-Fermi All Mixed sample to its model inputs and delay labels."""

from collections.abc import Iterable, Iterator
from contextlib import closing
from dataclasses import dataclass, field
from itertools import pairwise
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from third_party.datanetAPI import DatanetAPI, DatanetIssue
from torch import Tensor

if TYPE_CHECKING:
    from third_party.datanetAPI import Sample


@dataclass(frozen=True)
class SampleProvenance:
    """Identify an archive relative to its split and its zero-based on-disk record.

    The caller supplies the raw record index. Filtering unstable records or skipping
    parser failures leaves subsequent record indices unchanged.
    """

    split: str
    archive: str
    sample_index: int

    @property
    def sample_id(self) -> tuple[str, str, int]:
        return self.split, self.archive, self.sample_index


@dataclass(frozen=True)
class SplitReadIssue:
    """A skipped record, unreadable archive, or optional-stream advisory."""

    archive: str
    record_index: int | None
    kind: str
    message: str


@dataclass
class SplitReadReport:
    """Coverage for one split iteration, updated as the iterator advances."""

    selected_archives: tuple[str, ...] = ()
    yielded_samples: int = 0
    issues: list[SplitReadIssue] = field(default_factory=list)
    exhausted: bool = False


@dataclass(frozen=True)
class TrafficDistribution:
    """Reader distribution codes and configured parameters in the original units."""

    time_code: int
    time_parameters: dict[str, float | str]
    size_code: int
    size_parameters: dict[str, float]


@dataclass(frozen=True)
class SampleTensors:
    """Rows follow their corresponding ID tuples. Path indices use -1 for padding."""

    provenance: SampleProvenance
    flow_ids: tuple[tuple[int, int, int], ...]
    link_ids: tuple[tuple[int, int], ...]
    queue_ids: tuple[tuple[int, int, int], ...]
    distributions: tuple[TrafficDistribution, ...]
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
        """Offered load divided by capacity, computed from generated traffic and routing."""
        return _link_utilization(
            self.link_capacity_bits_per_time_unit,
            self.generated_bits_per_time_unit,
            self.path_links,
            self.path_mask,
        )

    def transmission_delay(self) -> Tensor:
        """Sum the mean generated packet's serialization time along each flow's path."""
        return _transmission_delay(
            self.link_capacity_bits_per_time_unit,
            self.generated_bits_per_time_unit,
            self.generated_packets_per_time_unit,
            self.path_links,
            self.path_mask,
        )


def _link_utilization(capacity: Tensor, bit_rate: Tensor, path_links: Tensor, path_mask: Tensor) -> Tensor:
    hop_rates = bit_rate[:, None].expand_as(path_links)
    load = torch.zeros_like(capacity)
    load.index_add_(0, path_links[path_mask], hop_rates[path_mask])
    return load / capacity


def _transmission_delay(
    capacity: Tensor,
    bit_rate: Tensor,
    packet_rate: Tensor,
    path_links: Tensor,
    path_mask: Tensor,
) -> Tensor:
    inverse_capacity = capacity.reciprocal()
    hop_times = inverse_capacity.new_zeros(path_links.shape)
    hop_times[path_mask] = inverse_capacity[path_links[path_mask]]
    packet_bits = bit_rate / packet_rate
    return packet_bits * hop_times.sum(dim=1)


@dataclass(frozen=True)
class _QueueConfig:
    policy: str
    buffers: tuple[int, ...]
    weights: tuple[float, ...]
    tos_to_queue: dict[int, int]


def _read_queues(properties: dict) -> _QueueConfig:
    levels = int(properties["levelsQoS"])
    policy = properties["schedulingPolicy"]
    buffers = tuple(int(value) for value in str(properties["bufferSizes"]).split(","))
    weights_field = properties["schedulingWeights"]
    weights = (0.0,) * levels if weights_field == "-" else tuple(map(float, str(weights_field).split(",")))
    mapping = str(properties.get("tosToQoSqueue", "0;1;2")).split(";")
    if levels < 1 or len(buffers) != levels or len(weights) != levels or len(mapping) != levels:
        raise ValueError(f"Inconsistent queue configuration: {properties}")
    tos_to_queue = {}
    for index, values in enumerate(mapping):
        for value in values.split(","):
            tos = int(value)
            if tos in tos_to_queue:
                raise ValueError(f"ToS {tos} maps to multiple queues")
            tos_to_queue[tos] = index
    return _QueueConfig(policy, buffers, weights, tos_to_queue)


def _mean_delay(result: dict | None, packet_rate: float) -> float | None:
    if not result or result.get("AvgDelay") is None:
        return None
    delay = float(result["AvgDelay"])
    drops = result.get("PktsDrop")
    if not isfinite(delay) or delay <= 0 or (drops is not None and float(drops) >= packet_rate):
        return None
    return delay


def tensorize_sample(sample: "Sample", *, provenance: SampleProvenance) -> SampleTensors:
    """Snapshot a reader sample before advancing its iterator.

    The reader's matrices use consecutive integer node IDs and describe routes by
    node sequence, so a hop must identify exactly one directed link. Generated rates
    come from the dataset's result rows. Traffic distribution settings come from its
    configuration. Missing, non-positive, non-finite and undelivered delay labels
    have a false delay mask and a zero placeholder.
    """
    graph = sample.get_topology_object()
    nodes = range(graph.number_of_nodes())
    if not graph.is_directed() or set(graph.nodes) != set(nodes):
        raise ValueError("Expected a directed graph with consecutive integer node IDs starting at zero")
    link_ids = tuple(sorted(graph.edges()))
    if len(set(link_ids)) != len(link_ids):
        raise ValueError("Node-sequence routes cannot identify parallel directed links")

    queue_configs = {src: _read_queues(graph.nodes[src]) for src in {src for src, _ in link_ids}}
    link_indices = {link_id: index for index, link_id in enumerate(link_ids)}
    link_capacities = []
    link_policies = []
    queue_ids = []
    queue_buffers = []
    queue_weights = []
    queue_links = []
    for src, dst in link_ids:
        edge = graph[src][dst]
        if graph.is_multigraph():
            edge = next(iter(edge.values()))
        capacity = float(edge["bandwidth"])
        if not isfinite(capacity) or capacity <= 0:
            raise ValueError(f"Link {(src, dst)} must have a finite positive capacity")
        link_capacities.append(capacity)
        config = queue_configs[src]
        link_policies.append(config.policy)
        for queue, (buffer_size, weight) in enumerate(zip(config.buffers, config.weights)):
            queue_ids.append((src, dst, queue))
            queue_buffers.append(buffer_size)
            queue_weights.append(weight)
            queue_links.append(link_indices[src, dst])
    queue_indices = {queue_id: index for index, queue_id in enumerate(queue_ids)}

    flow_ids = []
    distributions = []
    flow_tos = []
    bit_rates = []
    packet_rates = []
    flow_paths = []
    flow_queues = []
    delays = []
    label_mask = []
    performance = sample.get_performance_matrix()
    for src in nodes:
        for dst in nodes:
            if src == dst:
                continue
            traffic = sample.get_srcdst_traffic(src, dst)["Flows"]
            if not traffic:
                continue
            result = performance[src, dst] if performance is not None else None
            labels = result.get("Flows") if result is not None else None
            if labels is not None and len(labels) != len(traffic):
                raise ValueError(f"Mismatched traffic and performance flow counts for {(src, dst)}")
            route = sample.get_srcdst_routing(src, dst)
            hops = list(pairwise(route)) if route is not None else []
            for index, flow in enumerate(traffic):
                flow_id = (src, dst, index)
                bit_rate = float(flow["AvgBw"])
                packet_rate = float(flow["PktsGen"])
                if not isfinite(bit_rate) or not isfinite(packet_rate) or min(bit_rate, packet_rate) < 0:
                    raise ValueError(f"Invalid generated traffic rates for flow {flow_id}")
                if bit_rate == 0 or packet_rate == 0:
                    continue
                if not hops or route[0] != src or route[-1] != dst:
                    raise ValueError(f"Invalid route for flow {flow_id}")
                tos = int(flow["ToS"])
                try:
                    path_links = [link_indices[hop] for hop in hops]
                    path_queues = [queue_indices[u, v, queue_configs[u].tos_to_queue[tos]] for u, v in hops]
                except KeyError as error:
                    raise ValueError(f"Unknown link or queue on route for flow {flow_id}: {error}") from error
                flow_ids.append(flow_id)
                distributions.append(
                    TrafficDistribution(
                        int(flow["TimeDist"]),
                        dict(flow["TimeDistParams"]),
                        int(flow["SizeDist"]),
                        dict(flow["SizeDistParams"]),
                    )
                )
                flow_tos.append(tos)
                bit_rates.append(bit_rate)
                packet_rates.append(packet_rate)
                flow_paths.append(path_links)
                flow_queues.append(path_queues)
                delay = _mean_delay(labels[index] if labels is not None else None, packet_rate)
                delays.append(delay if delay is not None else 0.0)
                label_mask.append(delay is not None)

    max_hops = max(map(len, flow_paths), default=0)
    path_links = _padded_indices(flow_paths, max_hops)
    return SampleTensors(
        provenance=provenance,
        flow_ids=tuple(flow_ids),
        link_ids=link_ids,
        queue_ids=tuple(queue_ids),
        distributions=tuple(distributions),
        flow_tos=torch.tensor(flow_tos, dtype=torch.long),
        generated_bits_per_time_unit=torch.tensor(bit_rates, dtype=torch.float32),
        generated_packets_per_time_unit=torch.tensor(packet_rates, dtype=torch.float32),
        link_capacity_bits_per_time_unit=torch.tensor(link_capacities, dtype=torch.float32),
        link_scheduling_policy=tuple(link_policies),
        queue_buffer_bits=torch.tensor(queue_buffers, dtype=torch.long),
        queue_weight=torch.tensor(queue_weights, dtype=torch.float32),
        queue_links=torch.tensor(queue_links, dtype=torch.long),
        path_links=path_links,
        path_queues=_padded_indices(flow_queues, max_hops),
        path_mask=path_links >= 0,
        mean_delay=torch.tensor(delays, dtype=torch.float32),
        delay_mask=torch.tensor(label_mask, dtype=torch.bool),
    )


def _padded_indices(rows: list[list[int]], width: int) -> Tensor:
    padded = [row + [-1] * (width - len(row)) for row in rows]
    return torch.tensor(padded, dtype=torch.long).reshape(len(rows), width)


def iter_split(
    dataset_root: str | Path,
    split: str,
    *,
    report: SplitReadReport,
    archives: Iterable[str] | None = None,
) -> Iterator[SampleTensors]:
    """Stream an official split in sorted archive order with raw record provenance.

    Omit archives to scan the entire split. Provide split-relative archive paths
    for a subset, or an empty iterable to scan zero archives. The report is reset
    when iteration starts. Exhaustion includes skipped records listed in issues.
    """
    if split not in {"train", "validation", "test"}:
        raise ValueError(f"Unknown dataset split: {split}")
    split_root = Path(dataset_root) / split
    if not split_root.is_dir():
        raise FileNotFoundError(f"Dataset split directory does not exist: {split_root}")

    def record_issue(issue: DatanetIssue) -> None:
        archive = Path(issue.archive).relative_to(split_root).as_posix()
        report.issues.append(SplitReadIssue(archive, issue.record_index, issue.kind, issue.message))

    reader = DatanetAPI(str(split_root), on_issue=record_issue)
    available = {
        Path(directory, file).relative_to(split_root).as_posix(): (directory, file)
        for directory, file in reader.get_available_files()
    }
    if archives is None and not available:
        raise FileNotFoundError(f"No dataset archives found under {split_root}")
    selected = tuple(sorted(available if archives is None else set(archives)))
    unknown = set(selected) - available.keys()
    if unknown:
        raise ValueError(f"Unknown split-relative archive paths: {', '.join(sorted(unknown))}")

    report.selected_archives = selected
    report.yielded_samples = 0
    report.issues.clear()
    report.exhausted = False
    if selected:
        reader.set_files_to_process([available[archive] for archive in selected])
        with closing(iter(reader)) as records:
            for sample in records:
                archive = Path(sample.data_set_file).relative_to(split_root).as_posix()
                provenance = SampleProvenance(split, archive, sample.record_index)
                try:
                    tensors = tensorize_sample(sample, provenance=provenance)
                except (IndexError, KeyError, OverflowError, TypeError, ValueError) as error:
                    report.issues.append(
                        SplitReadIssue(archive, sample.record_index, "tensor_error", f"{type(error).__name__}: {error}")
                    )
                    continue
                report.yielded_samples += 1
                yield tensors
    report.exhausted = True
