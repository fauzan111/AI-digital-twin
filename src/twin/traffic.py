"""Read traffic descriptors available before simulation and route offered load."""

from math import isfinite

from third_party.datanetAPI import SizeDist
from torch import Tensor

from twin.data import SampleTensors, _link_utilization


def configured_traffic(sample: SampleTensors) -> tuple[Tensor, Tensor]:
    """Return configured bit rate and mean packet size in stable flow order.

    The units are bits per dataset time unit and bits, respectively. Trace-size
    records are unsupported because the reader derives their size from measured
    outcomes.
    """
    bit_rates = []
    packet_sizes = []
    for flow_id, distribution in zip(sample.flow_ids, sample.distributions, strict=True):
        if distribution.size_code == SizeDist.TRACE_S:
            raise ValueError(f"Flow {flow_id} has no configured mean packet size for trace traffic")
        try:
            bit_rate = float(distribution.time_parameters["EqLambda"])
            packet_size = float(distribution.size_parameters["AvgPktSize"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Flow {flow_id} requires a configured EqLambda and AvgPktSize") from error
        if not isfinite(bit_rate) or not isfinite(packet_size) or bit_rate <= 0 or packet_size <= 0:
            raise ValueError(f"Flow {flow_id} requires finite positive EqLambda and AvgPktSize")
        bit_rates.append(bit_rate)
        packet_sizes.append(packet_size)

    capacity = sample.link_capacity_bits_per_time_unit
    return capacity.new_tensor(bit_rates), capacity.new_tensor(packet_sizes)


def offered_utilization(sample: SampleTensors, bit_rate: Tensor) -> Tensor:
    """Return the configured offered load divided by capacity on each directed link."""
    return _link_utilization(
        sample.link_capacity_bits_per_time_unit,
        bit_rate,
        sample.path_links,
        sample.path_mask,
    )
