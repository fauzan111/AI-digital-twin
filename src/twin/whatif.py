"""Typed what-if scenarios, deterministic routing changes, and model input conversion."""

from collections import deque
from dataclasses import dataclass
from itertools import pairwise
from typing import Annotated, Literal, Self

import torch
from pydantic import BaseModel, ConfigDict, Field, model_validator
from third_party.datanetAPI import SizeDist, TimeDist

from twin.data import SampleProvenance, SampleTensors, TrafficDistribution, _padded_indices

_FLOAT32 = torch.finfo(torch.float32)
Identifier = Annotated[str, Field(strict=True, min_length=1)]
TrafficClass = Annotated[int, Field(strict=True, ge=0, le=255)]
NativePositive = Annotated[float, Field(strict=True, ge=_FLOAT32.tiny, le=_FLOAT32.max)]
SchedulingPolicy = Literal["FIFO", "SP", "WFQ", "DRR"]


class _Specification(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class QueueConfig(_Specification):
    """One egress queue. Its port-local list position is its priority index."""

    buffer_bits: Annotated[int, Field(strict=True, ge=0, le=torch.iinfo(torch.long).max)]
    tos: tuple[TrafficClass, ...]
    weight: Annotated[float, Field(strict=True, ge=0, le=_FLOAT32.max)] = 0.0


class DirectedLink(_Specification):
    src: Identifier
    dst: Identifier
    capacity_bits_per_time_unit: NativePositive
    scheduling_policy: SchedulingPolicy
    queues: Annotated[tuple[QueueConfig, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def _validate_queues(self) -> Self:
        if self.src == self.dst:
            raise ValueError("A directed link must join distinct nodes")
        classes = tuple(tos for queue in self.queues for tos in queue.tos)
        if len(set(classes)) != len(classes):
            raise ValueError("A traffic class can belong to only one queue on a directed link")
        if self.scheduling_policy == "FIFO" and len(self.queues) != 1:
            raise ValueError("A FIFO link must have one egress queue")
        if self.scheduling_policy in {"WFQ", "DRR"} and any(queue.weight <= 0 for queue in self.queues):
            raise ValueError(f"{self.scheduling_policy} egress queues require positive weights")
        return self


class _Traffic(_Specification):
    bit_rate: NativePositive = Field(description="Mean offered bits per native simulator time unit")
    packet_size_bits: NativePositive

    @model_validator(mode="after")
    def _validate_packet_rate(self) -> Self:
        packet_rate = self.bit_rate / self.packet_size_bits
        if not _FLOAT32.tiny <= packet_rate <= _FLOAT32.max:
            raise ValueError("Configured packet rate is outside the model's numeric range")
        return self


class ConstantTraffic(_Traffic):
    kind: Literal["constant"] = "constant"


class PoissonTraffic(_Traffic):
    kind: Literal["poisson"] = "poisson"
    truncation_factor: NativePositive | None = None


class OnOffTraffic(_Traffic):
    kind: Literal["on_off"] = "on_off"
    avg_on_time: NativePositive
    avg_off_time: NativePositive
    truncation_factor: NativePositive | None = None

    @model_validator(mode="after")
    def _validate_on_rate(self) -> Self:
        on_rate = self.bit_rate / self.packet_size_bits * (1 + self.avg_off_time / self.avg_on_time)
        if on_rate > _FLOAT32.max:
            raise ValueError("Configured ON packet rate is outside the model's numeric range")
        return self


TrafficSpec = Annotated[ConstantTraffic | PoissonTraffic | OnOffTraffic, Field(discriminator="kind")]


class Flow(_Specification):
    id: Identifier
    src: Identifier
    dst: Identifier
    route: Annotated[tuple[Identifier, ...], Field(min_length=2)]
    traffic: TrafficSpec
    tos: TrafficClass = 0

    @model_validator(mode="after")
    def _validate_route(self) -> Self:
        if self.route[0] != self.src or self.route[-1] != self.dst or self.src == self.dst:
            raise ValueError(
                f"Flow {self.id!r} route must start at its source and end at its distinct destination"
            )
        if len(set(self.route)) != len(self.route):
            raise ValueError(f"Flow {self.id!r} route repeats a node")
        return self


class Scenario(_Specification):
    """A directed topology and connected flows with explicit starting routes."""

    units: Literal["native"]
    routing_policy: Literal["shortest_path"]
    nodes: Annotated[tuple[Identifier, ...], Field(min_length=1)]
    links: tuple[DirectedLink, ...]
    flows: tuple[Flow, ...]

    @model_validator(mode="after")
    def _validate_graph(self) -> Self:
        nodes = set(self.nodes)
        if len(nodes) != len(self.nodes):
            raise ValueError("Node IDs must be unique")
        link_classes = {}
        for link in self.links:
            key = (link.src, link.dst)
            if key in link_classes:
                raise ValueError(f"Duplicate directed link {key}")
            if link.src not in nodes or link.dst not in nodes:
                raise ValueError(f"Directed link {key} references an unknown node")
            link_classes[key] = {tos for queue in link.queues for tos in queue.tos}
        if len({flow.id for flow in self.flows}) != len(self.flows):
            raise ValueError("Flow IDs must be unique")
        for flow in self.flows:
            for hop in pairwise(flow.route):
                if hop not in link_classes:
                    raise ValueError(f"Flow {flow.id!r} uses a missing directed link {hop}")
                if flow.tos not in link_classes[hop]:
                    raise ValueError(f"Flow {flow.id!r} has no ToS {flow.tos} queue on directed link {hop}")
        return self


class TrafficMultiplier(_Specification):
    kind: Literal["traffic_multiplier"] = "traffic_multiplier"
    factor: Annotated[float, Field(strict=True, gt=0)]
    flow_ids: Annotated[tuple[Identifier, ...], Field(min_length=1)] | None = None

    @model_validator(mode="after")
    def _validate_ids(self) -> Self:
        if self.flow_ids is not None and len(set(self.flow_ids)) != len(self.flow_ids):
            raise ValueError("Selected flow IDs must be unique")
        return self


class CapacityChange(_Specification):
    kind: Literal["capacity_change"] = "capacity_change"
    src: Identifier
    dst: Identifier
    capacity_bits_per_time_unit: NativePositive


class LinkRemoval(_Specification):
    kind: Literal["link_removal"] = "link_removal"
    src: Identifier
    dst: Identifier


Operation = Annotated[TrafficMultiplier | CapacityChange | LinkRemoval, Field(discriminator="kind")]


@dataclass(frozen=True)
class ScenarioCandidate:
    """The connected candidate graph and IDs with no compatible remaining route."""

    scenario: Scenario
    disconnected_flow_ids: tuple[str, ...] = ()


def _replace_network(
    scenario: Scenario, links: tuple[DirectedLink, ...], flows: tuple[Flow, ...]
) -> Scenario:
    return Scenario(
        units=scenario.units,
        routing_policy=scenario.routing_policy,
        nodes=scenario.nodes,
        links=links,
        flows=flows,
    )


def apply_change(scenario: Scenario, operation: Operation | None) -> ScenarioCandidate:
    """Apply one change without mutating the starting network or its flows."""
    if operation is None:
        return ScenarioCandidate(scenario)
    if isinstance(operation, TrafficMultiplier):
        selected = (
            set(operation.flow_ids)
            if operation.flow_ids is not None
            else {flow.id for flow in scenario.flows}
        )
        unknown = selected - {flow.id for flow in scenario.flows}
        if unknown:
            raise ValueError(f"Unknown flow IDs: {', '.join(sorted(unknown))}")
        flows = tuple(
            _scale_traffic(flow, operation.factor) if flow.id in selected else flow for flow in scenario.flows
        )
        return ScenarioCandidate(_replace_network(scenario, scenario.links, flows))

    edge = (operation.src, operation.dst)
    if not any((link.src, link.dst) == edge for link in scenario.links):
        raise ValueError(f"Unknown directed link {edge}")
    if isinstance(operation, CapacityChange):
        links = tuple(
            link.model_copy(update={"capacity_bits_per_time_unit": operation.capacity_bits_per_time_unit})
            if (link.src, link.dst) == edge
            else link
            for link in scenario.links
        )
        return ScenarioCandidate(_replace_network(scenario, links, scenario.flows))
    return _remove_link(scenario, edge)


def _scale_traffic(flow: Flow, factor: float) -> Flow:
    traffic = type(flow.traffic).model_validate(
        {**flow.traffic.model_dump(), "bit_rate": flow.traffic.bit_rate * factor}
    )
    return flow.model_copy(update={"traffic": traffic})


def _predecessors(src: str, neighbors: dict[str, list[str]]) -> dict[str, str | None]:
    pending = deque([src])
    parents: dict[str, str | None] = {src: None}
    while pending:
        node = pending.popleft()
        for dst in neighbors.get(node, ()):
            if dst not in parents:
                parents[dst] = node
                pending.append(dst)
    return parents


def _remove_link(scenario: Scenario, edge: tuple[str, str]) -> ScenarioCandidate:
    links = tuple(link for link in scenario.links if (link.src, link.dst) != edge)
    # Sorted outgoing neighbors make breadth-first discovery break shortest-hop ties by node ID.
    adjacency: dict[int, dict[str, list[str]]] = {}
    for link in sorted(links, key=lambda link: (link.src, link.dst)):
        for queue in link.queues:
            for tos in queue.tos:
                adjacency.setdefault(tos, {}).setdefault(link.src, []).append(link.dst)
    trees: dict[tuple[str, int], dict[str, str | None]] = {}
    connected = []
    disconnected = []
    for flow in scenario.flows:
        if edge not in pairwise(flow.route):
            connected.append(flow)
            continue
        key = (flow.src, flow.tos)
        if key not in trees:
            trees[key] = _predecessors(flow.src, adjacency.get(flow.tos, {}))
        parents = trees[key]
        if flow.dst not in parents:
            disconnected.append(flow.id)
            continue
        reverse_route = []
        node: str | None = flow.dst
        while node is not None:
            reverse_route.append(node)
            node = parents[node]
        connected.append(flow.model_copy(update={"route": tuple(reversed(reverse_route))}))
    return ScenarioCandidate(_replace_network(scenario, links, tuple(connected)), tuple(disconnected))


@dataclass(frozen=True)
class ScenarioTensors:
    """A sample and the original external flow IDs aligned to its tensor rows."""

    sample: SampleTensors
    flow_ids: tuple[str, ...]


def _distribution(traffic: TrafficSpec) -> TrafficDistribution:
    packet_rate = traffic.bit_rate / traffic.packet_size_bits
    parameters: dict[str, float | str] = {"EqLambda": traffic.bit_rate}
    if isinstance(traffic, OnOffTraffic):
        code = TimeDist.ONOFF_T
        parameters["AvgTOn"] = traffic.avg_on_time
        parameters["AvgTOff"] = traffic.avg_off_time
        parameters["PktsLambdaOn"] = packet_rate * (1 + traffic.avg_off_time / traffic.avg_on_time)
    else:
        code = TimeDist.EXPONENTIAL_T if isinstance(traffic, PoissonTraffic) else TimeDist.DETERMINISTIC_T
        parameters["AvgPktsLambda"] = packet_rate
    if isinstance(traffic, (PoissonTraffic, OnOffTraffic)) and traffic.truncation_factor is not None:
        parameters["ExpMaxFactor"] = traffic.truncation_factor
    return TrafficDistribution(
        int(code), parameters, int(SizeDist.DETERMINISTIC_S), {"AvgPktSize": traffic.packet_size_bits}
    )


def scenario_to_tensors(scenario: Scenario) -> ScenarioTensors:
    """Convert configured inputs to the same graph layout as the dataset converter."""
    nodes = {node: index for index, node in enumerate(sorted(scenario.nodes))}
    links = sorted(scenario.links, key=lambda link: (nodes[link.src], nodes[link.dst]))
    link_ids = tuple((nodes[link.src], nodes[link.dst]) for link in links)
    link_indices = {(link.src, link.dst): index for index, link in enumerate(links)}
    queue_ids = []
    queue_buffers = []
    queue_weights = []
    queue_owners = []
    queue_indices = {}
    for owner, link in enumerate(links):
        for priority, queue in enumerate(link.queues):
            for tos in queue.tos:
                queue_indices[(link.src, link.dst, tos)] = len(queue_ids)
            queue_ids.append((*link_ids[owner], priority))
            queue_buffers.append(queue.buffer_bits)
            queue_weights.append(queue.weight)
            queue_owners.append(owner)

    next_flow_ordinal = {}
    flow_ids = []
    link_paths = []
    queue_paths = []
    for flow in scenario.flows:
        pair = (nodes[flow.src], nodes[flow.dst])
        ordinal = next_flow_ordinal.get(pair, 0)
        flow_ids.append((*pair, ordinal))
        next_flow_ordinal[pair] = ordinal + 1
        link_paths.append([link_indices[hop] for hop in pairwise(flow.route)])
        queue_paths.append([queue_indices[(*hop, flow.tos)] for hop in pairwise(flow.route)])
    width = max(map(len, link_paths), default=0)
    path_links = _padded_indices(link_paths, width)
    count = len(scenario.flows)
    sample = SampleTensors(
        provenance=SampleProvenance("scenario", "what-if", 0),
        flow_ids=tuple(flow_ids),
        link_ids=link_ids,
        queue_ids=tuple(queue_ids),
        distributions=tuple(_distribution(flow.traffic) for flow in scenario.flows),
        flow_tos=torch.tensor([flow.tos for flow in scenario.flows], dtype=torch.long),
        # Scenario descriptors are nominal configured values. No simulator outcomes or labels are supplied.
        generated_bits_per_time_unit=torch.tensor(
            [flow.traffic.bit_rate for flow in scenario.flows], dtype=torch.float32
        ),
        generated_packets_per_time_unit=torch.tensor(
            [flow.traffic.bit_rate / flow.traffic.packet_size_bits for flow in scenario.flows],
            dtype=torch.float32,
        ),
        link_capacity_bits_per_time_unit=torch.tensor(
            [link.capacity_bits_per_time_unit for link in links], dtype=torch.float32
        ),
        link_scheduling_policy=tuple(link.scheduling_policy for link in links),
        queue_buffer_bits=torch.tensor(queue_buffers, dtype=torch.long),
        queue_weight=torch.tensor(queue_weights, dtype=torch.float32),
        queue_links=torch.tensor(queue_owners, dtype=torch.long),
        path_links=path_links,
        path_queues=_padded_indices(queue_paths, width),
        path_mask=path_links >= 0,
        mean_delay=torch.zeros(count, dtype=torch.float32),
        delay_mask=torch.zeros(count, dtype=torch.bool),
    )
    return ScenarioTensors(sample, tuple(flow.id for flow in scenario.flows))
