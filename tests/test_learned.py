from contextlib import closing
from dataclasses import replace
from pathlib import Path
from pickle import dumps, loads

import numpy as np
import pytest
import torch

from twin.data import SampleProvenance, SampleTensors, SplitReadReport, TrafficDistribution, iter_split
from twin.learned import PATH_FEATURE_NAMES, LearnedConfig, _feature_batches, fit_learned_baseline


@pytest.fixture
def sample() -> SampleTensors:
    return SampleTensors(
        provenance=SampleProvenance("train", "fixture.tar.gz", 0),
        flow_ids=((0, 2, 0), (1, 2, 0)),
        link_ids=((0, 1), (1, 2)),
        queue_ids=((0, 1, 0), (1, 2, 0), (1, 2, 1)),
        distributions=(
            TrafficDistribution(4, {"EqLambda": 10.0}, 0, {"AvgPktSize": 20.0}),
            TrafficDistribution(1, {"EqLambda": 30.0}, 0, {"AvgPktSize": 40.0}),
        ),
        flow_tos=torch.tensor([1, 0]),
        generated_bits_per_time_unit=torch.tensor([150.0, 350.0]),
        generated_packets_per_time_unit=torch.tensor([15.0, 35.0]),
        link_capacity_bits_per_time_unit=torch.tensor([200.0, 400.0]),
        link_scheduling_policy=("FIFO", "WFQ"),
        queue_buffer_bits=torch.tensor([320, 640, 640]),
        queue_weight=torch.tensor([0.0, 3.0, 1.0]),
        queue_links=torch.tensor([0, 1, 1]),
        path_links=torch.tensor([[0, 1], [1, -1]]),
        path_queues=torch.tensor([[0, 2], [1, -1]]),
        path_mask=torch.tensor([[True, True], [True, False]]),
        mean_delay=torch.tensor([0.6, 0.4]),
        delay_mask=torch.tensor([True, True]),
    )


def test_path_features_use_configured_rates_and_mask_padding(sample: SampleTensors):
    ((_, features, serialization),) = _feature_batches(sample, batch_size=10)
    columns = dict(zip(PATH_FEATURE_NAMES, features.T, strict=True))
    np.testing.assert_allclose(serialization, [0.15, 0.10])
    np.testing.assert_allclose(columns["n_hops"], [2, 1])
    np.testing.assert_allclose(columns["log1p_max_link_utilization"], np.log1p([0.1, 0.1]))
    np.testing.assert_allclose(columns["log1p_mean_link_utilization"], np.log1p([0.075, 0.1]))
    np.testing.assert_allclose(columns["fraction_FIFO_hops"], [0.5, 0.0])
    np.testing.assert_allclose(columns["fraction_WFQ_hops"], [0.5, 1.0])
    np.testing.assert_allclose(columns["mean_queue_weight_share"], [0.125, 0.75])
    np.testing.assert_allclose(columns["mean_queue_priority_index"], [0.5, 0.0])
    np.testing.assert_allclose(columns["traffic_code_4"], [1.0, 0.0])


def test_predict_is_scale_aware_label_independent_batched_and_picklable(sample: SampleTensors):
    config = LearnedConfig(max_iter=4, min_samples_leaf=1)
    fitted = fit_learned_baseline([sample], config=config)
    assert fitted.training_sample_ids == (sample.provenance.sample_id,)
    assert fitted.training_label_count == 2
    original = fitted.predict(sample)
    np.testing.assert_allclose(original, [0.6, 0.4], rtol=1e-6)
    np.testing.assert_array_equal(fitted.predict(sample, batch_size=1), original)

    lookalike = replace(
        sample,
        provenance=SampleProvenance("test", "different.tar.gz", 2),
        mean_delay=torch.tensor([9.0, 10.0]),
        delay_mask=torch.tensor([False, False]),
        generated_bits_per_time_unit=torch.tensor([0.01, 0.02]),
        generated_packets_per_time_unit=torch.tensor([100.0, 200.0]),
    )
    np.testing.assert_array_equal(loads(dumps(fitted)).predict(lookalike), original)
    faster = replace(lookalike, link_capacity_bits_per_time_unit=sample.link_capacity_bits_per_time_unit * 10)
    np.testing.assert_allclose(fitted.predict(faster), original / 10, rtol=1e-6)


def test_fit_rejects_other_splits_and_ignores_masked_labels(sample: SampleTensors):
    validation = replace(sample, provenance=SampleProvenance("validation", "fixture.tar.gz", 0))
    with pytest.raises(ValueError, match="requires training samples"):
        fit_learned_baseline([sample, validation])
    masked = replace(
        sample, mean_delay=torch.tensor([float("inf"), 0.4]), delay_mask=torch.tensor([False, True])
    )
    model = fit_learned_baseline([masked], config=LearnedConfig(max_iter=1))
    assert model.training_label_count == 1
    assert np.isfinite(model.predict(validation)).all()
    assert (model.predict(validation) > 0).all()
    with pytest.raises(ValueError, match="No valid delay labels"):
        fit_learned_baseline([replace(masked, delay_mask=torch.tensor([False, False]))])


@pytest.mark.data
def test_learned_baseline_with_real_samples():
    root = Path(__file__).resolve().parents[1] / "data" / "raw" / "all_mixed"
    if not root.is_dir():
        pytest.skip("RouteNet-Fermi All Mixed data is unavailable")
    report = SplitReadReport()
    with closing(iter_split(root, "train", report=report)) as samples:
        train = next(samples)
    with closing(iter_split(root, "validation", report=report)) as samples:
        validation = next(samples)

    model = fit_learned_baseline([train], config=LearnedConfig(max_iter=4, min_samples_leaf=5))
    delays = model.predict(validation, batch_size=256)
    assert delays.shape == (len(validation.flow_ids),)
    assert np.isfinite(delays).all() and (delays > 0).all()
