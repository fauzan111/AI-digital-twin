"""Streaming, paired evaluation of per-flow delay predictions."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from math import isfinite

import numpy as np
import torch
from third_party.datanetAPI import TimeDist

from twin.data import SampleTensors

_TRAFFIC_NAMES = {int(distribution): distribution.name for distribution in TimeDist}
_GROUPS = ("topology_size", "traffic_model", "scheduling")


def _ratio(numerator: float, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _r_squared(count: int, residual_squares: float, target_centered_squares: float) -> float | None:
    if count < 2 or target_centered_squares <= 0:
        return None
    return 1 - residual_squares / target_centered_squares


@dataclass
class _Scores:
    flows: int = 0
    target_mean: float = 0.0
    target_centered_squares: float = 0.0
    absolute_error: float = 0.0
    percentage_error: float = 0.0
    squared_error: float = 0.0
    graphs: int = 0
    graph_mae: float = 0.0
    graph_mape: float = 0.0
    graph_r2: float = 0.0
    r2_graphs: int = 0

    def add_graph(self, targets: np.ndarray, predictions: np.ndarray) -> None:
        count = int(targets.size)
        if not count:
            return
        mean = float(targets.mean())
        centered = targets - mean
        target_centered_squares = float(np.square(centered).sum())
        if target_centered_squares > 0 and np.all(targets == targets[0]):
            mean = float(targets[0])
            target_centered_squares = 0.0
        errors = predictions - targets
        absolute = np.abs(errors)
        absolute_error = float(absolute.sum())
        percentage_error = float((absolute / targets).sum())
        squared_error = float(np.square(errors).sum())
        r2 = _r_squared(count, squared_error, target_centered_squares)
        self.merge(
            _Scores(
                flows=count,
                target_mean=mean,
                target_centered_squares=target_centered_squares,
                absolute_error=absolute_error,
                percentage_error=percentage_error,
                squared_error=squared_error,
                graphs=1,
                graph_mae=absolute_error / count,
                graph_mape=percentage_error / count,
                graph_r2=r2 if r2 is not None else 0.0,
                r2_graphs=int(r2 is not None),
            )
        )

    def merge(self, other: "_Scores") -> None:
        if not other.flows:
            return
        total = self.flows + other.flows
        shift = other.target_mean - self.target_mean
        self.target_centered_squares += (
            other.target_centered_squares + shift**2 * self.flows * other.flows / total
        )
        if self.flows == 0 and other.target_centered_squares == 0:
            self.target_mean = other.target_mean
        else:
            self.target_mean += shift * other.flows / total
        self.flows = total
        self.absolute_error += other.absolute_error
        self.percentage_error += other.percentage_error
        self.squared_error += other.squared_error
        self.graphs += other.graphs
        self.graph_mae += other.graph_mae
        self.graph_mape += other.graph_mape
        self.graph_r2 += other.graph_r2
        self.r2_graphs += other.r2_graphs

    def summary(self, eligible_flows: int) -> dict:
        return {
            "predicted_flows": self.flows,
            "coverage": _ratio(self.flows, eligible_flows),
            "per_flow": {
                "mae": _ratio(self.absolute_error, self.flows),
                "mape_percent": _ratio(100 * self.percentage_error, self.flows),
                "r2": _r_squared(self.flows, self.squared_error, self.target_centered_squares),
            },
            "graph_macro": {
                "graphs": self.graphs,
                "r2_graphs": self.r2_graphs,
                "mae": _ratio(self.graph_mae, self.graphs),
                "mape_percent": _ratio(100 * self.graph_mape, self.graphs),
                "r2": _ratio(self.graph_r2, self.r2_graphs),
            },
        }


@dataclass
class _Cohort:
    graphs: int = 0
    active_flows: int = 0
    invalid_labels: int = 0
    near_zero_labels: int = 0
    eligible_flows: int = 0
    eligible_graphs: int = 0
    own: dict[str, _Scores] = field(default_factory=dict)
    shared: dict[str, _Scores] = field(default_factory=dict)

    def add_graph(
        self,
        targets: np.ndarray,
        valid_labels: np.ndarray,
        eligible: np.ndarray,
        predictions: dict[str, np.ndarray],
    ) -> None:
        self.graphs += 1
        eligible_count = int(eligible.sum())
        valid_count = int(valid_labels.sum())
        self.active_flows += int(targets.size)
        self.invalid_labels += int(targets.size) - valid_count
        self.near_zero_labels += valid_count - eligible_count
        self.eligible_flows += eligible_count
        self.eligible_graphs += int(eligible_count > 0)
        supported = {name: eligible & np.isfinite(values) for name, values in predictions.items()}
        shared = np.logical_and.reduce(tuple(supported.values()), axis=0)
        shared_targets = targets[shared]
        for name, values in predictions.items():
            own = supported[name]
            self.own.setdefault(name, _Scores()).add_graph(targets[own], values[own])
            self.shared.setdefault(name, _Scores()).add_graph(shared_targets, values[shared])

    def merge(self, other: "_Cohort") -> None:
        self.graphs += other.graphs
        self.active_flows += other.active_flows
        self.invalid_labels += other.invalid_labels
        self.near_zero_labels += other.near_zero_labels
        self.eligible_flows += other.eligible_flows
        self.eligible_graphs += other.eligible_graphs
        for name, score in other.own.items():
            self.own.setdefault(name, _Scores()).merge(score)
        for name, score in other.shared.items():
            self.shared.setdefault(name, _Scores()).merge(score)

    def summary(self, models: tuple[str, ...]) -> dict:
        shared_count = self.shared.get(models[0], _Scores()).flows
        return {
            "graphs": self.graphs,
            "active_flows": self.active_flows,
            "invalid_labels": self.invalid_labels,
            "near_zero_labels": self.near_zero_labels,
            "eligible_flows": self.eligible_flows,
            "eligible_graphs": self.eligible_graphs,
            "shared_predicted_flows": shared_count,
            "shared_coverage": _ratio(shared_count, self.eligible_flows),
            "models": {
                name: {
                    "own": self.own.get(name, _Scores()).summary(self.eligible_flows),
                    "shared": self.shared.get(name, _Scores()).summary(self.eligible_flows),
                }
                for name in models
            },
        }


def _traffic_groups(sample: SampleTensors) -> dict[str, np.ndarray]:
    indices: dict[str, list[int]] = {}
    for row, distribution in enumerate(sample.distributions):
        label = _TRAFFIC_NAMES[distribution.time_code]
        variant = distribution.time_parameters.get("Distribution")
        if variant:
            label = f"{label}/{variant}"
        indices.setdefault(label, []).append(row)
    return {label: np.asarray(rows, dtype=np.intp) for label, rows in indices.items()}


def _scheduling_groups(sample: SampleTensors) -> dict[str, np.ndarray]:
    if not sample.flow_ids:
        return {}
    policies = sorted(set(sample.link_scheduling_policy))
    policy_bits = {policy: 1 << index for index, policy in enumerate(policies)}
    link_bits = np.asarray([policy_bits[policy] for policy in sample.link_scheduling_policy], dtype=np.uint64)
    valid_hops = sample.path_mask.numpy()
    hop_bits = np.zeros(valid_hops.shape, dtype=np.uint64)
    hop_bits[valid_hops] = link_bits[sample.path_links.numpy()[valid_hops]]
    path_bits = np.bitwise_or.reduce(hop_bits, axis=1, initial=0)
    groups = {}
    for code in np.unique(path_bits):
        label = "+".join(policy for policy, bit in policy_bits.items() if int(code) & bit)
        groups[label or "unrouted"] = np.flatnonzero(path_bits == code)
    return groups


def _prediction_array(value: np.ndarray | torch.Tensor, name: str, flow_count: int) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        if value.device.type != "cpu" or value.is_complex() or value.dtype == torch.bool:
            raise ValueError(f"Predictions for {name!r} must be a real numerical array or CPU tensor")
        value = value.detach().to(dtype=torch.float64).numpy()
    array = np.asarray(value)
    if array.shape != (flow_count,):
        raise ValueError(f"Predictions for {name!r} must have shape ({flow_count},), got {array.shape}")
    if array.dtype.kind not in {"f", "i", "u"}:
        raise ValueError(f"Predictions for {name!r} must be real numerical values")
    return array.astype(np.float64, copy=False)


class Evaluator:
    """Accumulate delay scores by flow and by network sample.

    Every prediction array follows the sample's flow row order. Nonfinite
    predictions mean unsupported. Own scores use each model's finite eligible
    predictions. Shared scores use the intersection across every registered
    model on those same flow rows. Graph macro averages each graph that has at
    least one prediction in the cohort. Macro R² averages only graphs with at
    least two predictions and nonconstant targets. MAPE is expressed in percent.
    Topology size counts nodes incident to a link. Scheduling joins the distinct
    egress policies on the flow's path, including all policies on mixed paths.
    """

    def __init__(self, model_names: Sequence[str], *, min_delay: float = 1e-12):
        names = tuple(model_names)
        if not names or any(not isinstance(name, str) or not name for name in names):
            raise ValueError("At least one nonempty model name is required")
        if len(set(names)) != len(names):
            raise ValueError("Model names must be unique")
        if not isfinite(min_delay) or min_delay < 0:
            raise ValueError("min_delay must be finite and nonnegative")
        self.model_names = names
        self.min_delay = float(min_delay)
        self._overall = _Cohort()
        self._groups: dict[str, dict[str, _Cohort]] = {group: {} for group in _GROUPS}

    def update(self, sample: SampleTensors, predictions: Mapping[str, np.ndarray | torch.Tensor]) -> None:
        """Score one CPU sample. Call once per sample for each evaluation."""
        if predictions.keys() != set(self.model_names):
            raise ValueError("Prediction names must match the registered models")
        flow_count = len(sample.flow_ids)
        arrays = {name: _prediction_array(predictions[name], name, flow_count) for name in self.model_names}
        targets = sample.mean_delay.numpy().astype(np.float64, copy=False)
        valid_labels = sample.delay_mask.numpy() & np.isfinite(targets) & (targets > 0)
        eligible = valid_labels & (targets > self.min_delay)
        groups = {
            "traffic_model": _traffic_groups(sample),
            "scheduling": _scheduling_groups(sample),
        }
        topology = str(len({node for link in sample.link_ids for node in link}))
        self._overall.add_graph(targets, valid_labels, eligible, arrays)
        self._groups["topology_size"].setdefault(topology, _Cohort()).add_graph(
            targets, valid_labels, eligible, arrays
        )
        for dimension, assignments in groups.items():
            for key, rows in assignments.items():
                self._groups[dimension].setdefault(key, _Cohort()).add_graph(
                    targets[rows],
                    valid_labels[rows],
                    eligible[rows],
                    {name: values[rows] for name, values in arrays.items()},
                )

    def merge(self, other: "Evaluator") -> None:
        """Merge a worker's evaluator for a disjoint set of network samples."""
        if other is self or self.model_names != other.model_names or self.min_delay != other.min_delay:
            raise ValueError("Merge requires a different evaluator with matching models and minimum delay")
        self._overall.merge(other._overall)
        for dimension, groups in other._groups.items():
            for key, cohort in groups.items():
                self._groups[dimension].setdefault(key, _Cohort()).merge(cohort)

    def summary(self) -> dict:
        """Return aggregate and subgroup scores, including empty coverage."""
        return {
            "model_names": list(self.model_names),
            "min_delay_exclusive": self.min_delay,
            "overall": self._overall.summary(self.model_names),
            "groups": {
                dimension: {key: groups[key].summary(self.model_names) for key in sorted(groups)}
                for dimension, groups in self._groups.items()
            },
        }
