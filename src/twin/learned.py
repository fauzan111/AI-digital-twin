"""A non-graph delay baseline trained on All Mixed path features."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from math import log

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from twin.data import SampleTensors
from twin.traffic import configured_traffic, offered_utilization

_POLICIES = ("FIFO", "SP", "WFQ", "DRR")
_TRAFFIC_CODES = tuple(range(8))
_FEATURE_BATCH_SIZE = 8192
_LOG_DELAY_MIN = log(np.finfo(np.float64).tiny)
_LOG_DELAY_MAX = log(np.finfo(np.float64).max) - 1.0

PATH_FEATURE_NAMES = (
    "n_hops",
    "log1p_configured_bits_per_time_unit",
    "log1p_configured_packet_bits",
    "log_serialization_delay",
    "log1p_max_link_utilization",
    "log1p_mean_link_utilization",
    "log1p_full_queue_delay_over_serialization",
    "mean_queue_weight_share",
    "mean_queue_priority_index",
    "flow_tos",
    *(f"fraction_{policy}_hops" for policy in _POLICIES),
    *(f"traffic_code_{code}" for code in _TRAFFIC_CODES),
    "traffic_ar1_1",
)


@dataclass(frozen=True)
class LearnedConfig:
    """Fixed model settings. Fit uses all eligible training rows."""

    random_state: int = 20261126
    max_iter: int = 120
    learning_rate: float = 0.1
    max_leaf_nodes: int = 31
    min_samples_leaf: int = 30
    l2_regularization: float = 0.5


@dataclass(frozen=True)
class LearnedBaseline:
    """A fitted regressor whose input and output rows follow SampleTensors."""

    config: LearnedConfig
    training_sample_ids: tuple[tuple[str, str, int], ...]
    training_label_count: int
    regressor: HistGradientBoostingRegressor

    def predict(self, sample: SampleTensors, *, batch_size: int = _FEATURE_BATCH_SIZE) -> np.ndarray:
        """Return one mean-delay prediction per flow in native simulator time units."""
        predictions = np.empty(len(sample.flow_ids), dtype=np.float64)
        with threadpool_limits(limits=1, user_api="openmp"):
            for rows, features, serialization in _feature_batches(sample, batch_size):
                log_delay = np.log(serialization) + self.regressor.predict(features)
                predictions[rows] = np.exp(np.clip(log_delay, _LOG_DELAY_MIN, _LOG_DELAY_MAX))
        return predictions


def fit_learned_baseline(
    samples: Iterable[SampleTensors],
    *,
    config: LearnedConfig = LearnedConfig(),
) -> LearnedBaseline:
    """Fit to positive, finite, unmasked delays from official training samples."""
    sample_ids = []
    feature_chunks = []
    target_chunks = []
    for sample in samples:
        if sample.provenance.split != "train":
            raise ValueError(f"Learned baseline requires training samples: {sample.provenance.sample_id}")
        sample_ids.append(sample.provenance.sample_id)
        delays = _numpy(sample.mean_delay)
        eligible = _numpy(sample.delay_mask) & np.isfinite(delays) & (delays > 0)
        if not eligible.any():
            continue
        for rows, features, serialization in _feature_batches(sample, _FEATURE_BATCH_SIZE):
            valid = eligible[rows]
            if valid.any():
                feature_chunks.append(features[valid])
                target_chunks.append(
                    np.log(delays[rows][valid].astype(np.float64)) - np.log(serialization[valid])
                )

    if not target_chunks:
        raise ValueError("No valid delay labels in the training samples")
    features = np.concatenate(feature_chunks)
    targets = np.concatenate(target_chunks)
    del feature_chunks, target_chunks
    regressor = HistGradientBoostingRegressor(
        max_iter=config.max_iter,
        learning_rate=config.learning_rate,
        max_leaf_nodes=config.max_leaf_nodes,
        min_samples_leaf=config.min_samples_leaf,
        l2_regularization=config.l2_regularization,
        random_state=config.random_state,
        early_stopping=False,
    )
    with threadpool_limits(limits=1, user_api="openmp"):
        regressor.fit(features, targets)
    return LearnedBaseline(config, tuple(sample_ids), len(targets), regressor)


def _numpy(tensor) -> np.ndarray:
    return tensor.detach().cpu().numpy()


def _feature_batches(
    sample: SampleTensors, batch_size: int
) -> Iterator[tuple[slice, np.ndarray, np.ndarray]]:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if not sample.flow_ids:
        return

    bit_rate, packet_size = configured_traffic(sample)
    bit_rate_values = _numpy(bit_rate).astype(np.float64)
    packet_bits = _numpy(packet_size).astype(np.float64)
    utilization = _numpy(offered_utilization(sample, bit_rate)).astype(np.float64)
    inverse_capacity = 1.0 / _numpy(sample.link_capacity_bits_per_time_unit).astype(np.float64)
    policies = np.asarray(sample.link_scheduling_policy)
    queue_owners = _numpy(sample.queue_links)
    buffers = _numpy(sample.queue_buffer_bits)
    weights = _numpy(sample.queue_weight).astype(np.float64)
    total_weights = np.bincount(queue_owners, weights=weights, minlength=len(inverse_capacity))[queue_owners]
    weight_shares = np.divide(weights, total_weights, out=np.zeros_like(weights), where=total_weights > 0)
    priorities = np.asarray([priority for _, _, priority in sample.queue_ids], dtype=np.float64)

    for start in range(0, len(sample.flow_ids), batch_size):
        rows = slice(start, start + batch_size)
        mask = _numpy(sample.path_mask[rows])
        links = np.where(mask, _numpy(sample.path_links[rows]), 0)
        queues = np.where(mask, _numpy(sample.path_queues[rows]), 0)
        hops = mask.sum(axis=1)
        if np.any(hops == 0):
            raise ValueError("Active flows require a non-empty route")
        hop_inverse_capacity = np.where(mask, inverse_capacity[links], 0.0)
        serialization = packet_bits[rows] * hop_inverse_capacity.sum(axis=1)
        hop_utilization = np.where(mask, utilization[links], 0.0)
        time_code = np.fromiter((item.time_code for item in sample.distributions[rows]), dtype=np.int64)
        is_ar1_1 = np.fromiter(
            (item.time_parameters.get("Distribution") == "AR1-1" for item in sample.distributions[rows]),
            dtype=np.bool_,
        )
        features = np.column_stack(
            (
                hops,
                np.log1p(bit_rate_values[rows]),
                np.log1p(packet_bits[rows]),
                np.log(serialization),
                np.log1p(hop_utilization.max(axis=1)),
                np.log1p(hop_utilization.sum(axis=1) / hops),
                np.log1p((buffers[queues] * hop_inverse_capacity).sum(axis=1) / serialization),
                np.where(mask, weight_shares[queues], 0.0).sum(axis=1) / hops,
                np.where(mask, priorities[queues], 0.0).sum(axis=1) / hops,
                _numpy(sample.flow_tos[rows]),
                *((mask & (policies[links] == policy)).sum(axis=1) / hops for policy in _POLICIES),
                *((time_code == code) for code in _TRAFFIC_CODES),
                is_ar1_1,
            )
        ).astype(np.float32)
        yield rows, features, serialization
