"""RouteNet-Fermi-style per-flow delay prediction with PyTorch."""

from dataclasses import dataclass, fields

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from twin.batch import BatchedSamples
from twin.data import SampleTensors
from twin.traffic import configured_traffic, offered_utilization

_POLICIES = ("FIFO", "SP", "WFQ", "DRR")
_TIME_CODES = 8
_TIME_PARAMETERS = ("AvgPktsLambda", "ExpMaxFactor", "PktsLambdaOn", "AvgTOn", "AvgTOff", "AR-a", "sigma")
_FLOW_FEATURES = 3 + _TIME_CODES + len(_TIME_PARAMETERS) + 1
_QUEUE_FEATURES = 3
_LINK_FEATURES = 1 + len(_POLICIES)


@dataclass(frozen=True)
class ModelInputs:
    """Tensor-only model input with the same entity row order as its source graph."""

    flow_features: Tensor
    queue_features: Tensor
    link_features: Tensor
    packet_size_bits: Tensor
    link_capacity_bits_per_time_unit: Tensor
    port_buffer_bits: Tensor
    path_links: Tensor
    path_queues: Tensor
    path_mask: Tensor
    link_queues: Tensor
    link_queue_mask: Tensor

    def to(self, device: torch.device | str, *, dtype: torch.dtype | None = None) -> "ModelInputs":
        """Move inputs to a device, preserving index and mask dtypes."""
        tensors = {}
        for field in fields(self):
            tensor = getattr(self, field.name)
            target_dtype = dtype if tensor.is_floating_point() else None
            tensors[field.name] = tensor.to(device=device, dtype=target_dtype)
        return ModelInputs(**tensors)


def prepare_model_inputs(sample: SampleTensors | BatchedSamples) -> ModelInputs:
    """Encode configured traffic, routes, and queues without reading outcome fields.

    Prepare a CPU sample before transfer to an accelerator when training. Link
    utilization uses configured offered load and ignores measured link statistics.
    """
    capacity = sample.link_capacity_bits_per_time_unit
    bit_rate, packet_size = configured_traffic(sample)
    distributions = sample.distributions
    time_codes = torch.tensor(
        [item.time_code for item in distributions], dtype=torch.long, device=capacity.device
    )
    time_onehot = F.one_hot(time_codes, num_classes=_TIME_CODES).to(dtype=capacity.dtype)
    parameters = capacity.new_tensor(
        [[item.time_parameters.get(name, 0.0) for name in _TIME_PARAMETERS] for item in distributions]
    ).reshape(len(distributions), len(_TIME_PARAMETERS))
    external_ar1_1 = capacity.new_tensor(
        [item.time_parameters.get("Distribution") == "AR1-1" for item in distributions]
    )
    flow_scale = torch.stack((bit_rate, packet_size, bit_rate / packet_size), dim=1).log1p()
    flow_features = torch.cat(
        (flow_scale, parameters.sign() * parameters.abs().log1p(), external_ar1_1[:, None], time_onehot),
        dim=1,
    )

    weights = sample.queue_weight.to(dtype=capacity.dtype)
    owners = sample.queue_links
    total_weight = torch.zeros_like(capacity).index_add(0, owners, weights)
    owner_weight = total_weight[owners]
    normalized_weights = weights / torch.where(owner_weight > 0, owner_weight, 1.0)
    queue_bits = sample.queue_buffer_bits.to(dtype=capacity.dtype)
    priority = capacity.new_tensor([rank for _, _, rank in sample.queue_ids])
    queue_features = torch.stack((queue_bits.log1p(), normalized_weights, priority), dim=1)
    port_bits = torch.zeros_like(capacity).index_add(0, owners, queue_bits)

    policy_codes = torch.tensor(
        [_POLICIES.index(policy) for policy in sample.link_scheduling_policy],
        dtype=torch.long,
        device=capacity.device,
    )
    policy_onehot = F.one_hot(policy_codes, num_classes=len(_POLICIES)).to(dtype=capacity.dtype)
    utilization = offered_utilization(sample, bit_rate)
    link_features = torch.cat((utilization[:, None], policy_onehot), dim=1)
    link_queues, link_queue_mask = _ordered_link_queues(sample)
    return ModelInputs(
        flow_features=flow_features,
        queue_features=queue_features,
        link_features=link_features,
        packet_size_bits=packet_size,
        link_capacity_bits_per_time_unit=capacity,
        port_buffer_bits=port_bits,
        path_links=sample.path_links,
        path_queues=sample.path_queues,
        path_mask=sample.path_mask,
        link_queues=link_queues,
        link_queue_mask=link_queue_mask,
    )


def _ordered_link_queues(sample: SampleTensors | BatchedSamples) -> tuple[Tensor, Tensor]:
    ordered = [[] for _ in sample.link_ids]
    for index, (owner, (_, _, priority)) in enumerate(
        zip(sample.queue_links.detach().cpu().tolist(), sample.queue_ids, strict=True)
    ):
        ordered[owner].append((priority, index))
    width = max(map(len, ordered), default=0)
    rows = []
    masks = []
    for queues in ordered:
        row = [index for _, index in sorted(queues)]
        rows.append(row + [0] * (width - len(row)))
        masks.append([True] * len(row) + [False] * (width - len(row)))
    device = sample.queue_links.device
    shape = (len(ordered), width)
    return (
        torch.tensor(rows, device=device, dtype=torch.long).reshape(shape),
        torch.tensor(masks, device=device, dtype=torch.bool).reshape(shape),
    )


def _embedding(input_dim: int, hidden_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.ReLU(),
    )


class RouteNetFermi(nn.Module):
    """Predict per-flow mean delay in native simulator time units."""

    def __init__(self, hidden_dim: int = 32, rounds: int = 8):
        super().__init__()
        if hidden_dim < 1 or rounds < 1:
            raise ValueError("Hidden dimension and message-passing rounds must be positive")
        self.rounds = rounds
        self.flow_embedding = _embedding(_FLOW_FEATURES, hidden_dim)
        self.queue_embedding = _embedding(_QUEUE_FEATURES, hidden_dim)
        self.link_embedding = _embedding(_LINK_FEATURES, hidden_dim)
        self.flow_update = nn.GRUCell(2 * hidden_dim, hidden_dim)
        self.queue_update = nn.GRUCell(hidden_dim, hidden_dim)
        self.link_update = nn.GRUCell(hidden_dim, hidden_dim)
        readout_dim = max(1, hidden_dim // 2)
        self.occupancy_readout = nn.Sequential(
            nn.Linear(hidden_dim, readout_dim),
            nn.ReLU(),
            nn.Linear(readout_dim, 1),
        )
        nn.init.constant_(self.occupancy_readout[-1].bias, -4.0)

    def forward(self, inputs: ModelInputs | SampleTensors | BatchedSamples) -> Tensor:
        if not isinstance(inputs, ModelInputs):
            inputs = prepare_model_inputs(inputs)
        parameter = next(self.parameters())
        inputs = inputs.to(parameter.device, dtype=parameter.dtype)
        flow_state = self.flow_embedding(inputs.flow_features)
        delay = flow_state.new_zeros(len(flow_state))
        if not len(flow_state):
            return delay

        queue_state = self.queue_embedding(inputs.queue_features)
        link_state = self.link_embedding(inputs.link_features)
        path_links = inputs.path_links.masked_fill(~inputs.path_mask, 0)
        path_queues = inputs.path_queues.masked_fill(~inputs.path_mask, 0)
        for iteration in range(self.rounds):
            final_round = iteration == self.rounds - 1
            queue_messages = torch.zeros_like(queue_state)
            for hop in range(path_links.shape[1]):
                valid = inputs.path_mask[:, hop, None]
                links = path_links[:, hop]
                queues = path_queues[:, hop]
                context = torch.cat((queue_state[queues], link_state[links]), dim=1)
                pre_hop_state = flow_state
                next_state = self.flow_update(context, pre_hop_state)
                flow_state = torch.where(valid, next_state, pre_hop_state)

                if final_round:
                    # The learned scale represents effective occupancy across queues on the port.
                    occupancy = F.softplus(self.occupancy_readout(flow_state).squeeze(-1))
                    occupancy = occupancy * inputs.port_buffer_bits[links]
                    hop_delay = (
                        occupancy + inputs.packet_size_bits
                    ) / inputs.link_capacity_bits_per_time_unit[links]
                    delay = delay + torch.where(valid.squeeze(-1), hop_delay, 0.0)
                else:
                    messages = torch.where(valid, pre_hop_state, 0.0)
                    queue_messages = queue_messages.index_add(0, queues, messages)

            if not final_round:
                queue_state = self.queue_update(queue_messages, queue_state)
                for position in range(inputs.link_queues.shape[1]):
                    queues = inputs.link_queues[:, position]
                    next_state = self.link_update(queue_state[queues], link_state)
                    link_state = torch.where(
                        inputs.link_queue_mask[:, position, None], next_state, link_state
                    )
        return delay
