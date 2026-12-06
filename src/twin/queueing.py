"""Analytical path-delay baselines based on independent single-server links."""

import torch
from torch import Tensor

from twin.data import SampleTensors, _transmission_delay
from twin.traffic import configured_traffic, offered_utilization


def queueing_delays(sample: SampleTensors) -> dict[str, Tensor]:
    """Return M/M/1 and M/D/1 predictions in native time units and flow order.

    Each directed link is approximated by one FIFO server with Poisson arrivals
    and an unlimited buffer. The link's mean service time is its utilization
    divided by its aggregate routed packet rate, which weights packet sizes by
    packet arrivals. M/M/1 uses exponential service around that mean. M/D/1
    assumes constant service at that mean. The waiting times for each flow's
    hops are summed and the flow's own transmission delay is added once.

    Paths containing a link at or above capacity return NaN, so finite
    predictions define baseline coverage. Inputs are restricted to routes,
    capacities and configured traffic descriptors.
    """
    bit_rate, packet_size = configured_traffic(sample)
    packet_rate = bit_rate / packet_size
    utilization = offered_utilization(sample, bit_rate)
    valid_hops = sample.path_mask
    links = sample.path_links[valid_hops]
    rate_per_hop = packet_rate[:, None].expand_as(sample.path_links)
    link_packet_rate = torch.zeros_like(utilization)
    link_packet_rate.index_add_(0, links, rate_per_hop[valid_hops])

    stable = utilization < 1
    active_stable = stable & (link_packet_rate > 0)
    mean_service = utilization[active_stable] / link_packet_rate[active_stable]
    link_wait_mm1 = torch.zeros_like(utilization)
    link_wait_mm1[~stable] = torch.nan
    rho = utilization[active_stable]
    link_wait_mm1[active_stable] = rho * mean_service / (1 - rho)

    hop_wait = utilization.new_zeros(sample.path_links.shape)
    hop_wait[valid_hops] = link_wait_mm1[links]
    path_wait_mm1 = hop_wait.sum(dim=1)
    transmission = _transmission_delay(
        sample.link_capacity_bits_per_time_unit, bit_rate, packet_rate, sample.path_links, valid_hops
    )
    return {
        "mm1": transmission + path_wait_mm1,
        "md1": transmission + 0.5 * path_wait_mm1,
    }
