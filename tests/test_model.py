from contextlib import closing
from dataclasses import replace
from math import expm1, log
from pathlib import Path

import pytest
import torch
from third_party.datanetAPI import Sample
from torch import nn
from torch.nn import functional as F

from twin.batch import collate_samples
from twin.data import SampleProvenance, SampleTensors, SplitReadReport, iter_split, tensorize_sample
from twin.model import RouteNetFermi, prepare_model_inputs


@pytest.fixture
def network(three_node_sample: Sample) -> SampleTensors:
    return tensorize_sample(three_node_sample, provenance=SampleProvenance("fixture", "three-nodes", 0))


def _model(rounds: int = 2) -> RouteNetFermi:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(47)
        return RouteNetFermi(hidden_dim=12, rounds=rounds)


def test_delay_readout_uses_port_occupancy_and_one_serialization_term(network: SampleTensors):
    model = _model()
    final_layer = model.occupancy_readout[-1]
    with torch.no_grad():
        final_layer.weight.zero_()
        final_layer.bias.fill_(-torch.inf)
        serialization_only = model(network)
        final_layer.bias.fill_(log(expm1(0.05)))
        with_queueing = model(network)

    # The routed ports have 6,400, 11,200 and 6,400 bits of total buffer.
    # At 5% effective occupancy those ports add .32, .28 and .08 time units.
    torch.testing.assert_close(serialization_only, torch.tensor([0.15, 0.15, 0.05, 0.025]))
    torch.testing.assert_close(with_queueing, torch.tensor([0.75, 0.75, 0.33, 0.105]))


class _StepForward(nn.Module):
    def forward(self, message: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        return state + 1


def test_queue_messages_use_pre_hop_states_and_readout_uses_post_hop_states(network: SampleTensors):
    model = _model()
    with torch.no_grad():
        for parameter in model.flow_embedding.parameters():
            parameter.zero_()
    model.flow_update = _StepForward()
    queue_messages = []
    readout_states = []
    queue_hook = model.queue_update.register_forward_pre_hook(
        lambda _module, args: queue_messages.append(args[0].detach())
    )
    readout_hook = model.occupancy_readout.register_forward_pre_hook(
        lambda _module, args: readout_states.append(args[0].detach())
    )
    try:
        with torch.no_grad():
            model(network)
    finally:
        queue_hook.remove()
        readout_hook.remove()

    # The two 0→2 flows first meet at queue 0 with zero entry state.
    # After the first hop they each send a state of ones to their own queue.
    expected = torch.zeros((8, 12))
    expected[4] = 1
    expected[6] = 1
    assert len(queue_messages) == 1
    torch.testing.assert_close(queue_messages[0], expected)
    # The long flows start the final round at two and advance at each hop.
    assert len(readout_states) == 2
    torch.testing.assert_close(readout_states[0][:2], torch.full((2, 12), 3.0))
    torch.testing.assert_close(readout_states[1][:2], torch.full((2, 12), 4.0))


def _permuted_graph(network: SampleTensors) -> SampleTensors:
    link_order = torch.tensor([2, 0, 3, 1])
    queue_order = torch.arange(len(network.queue_ids) - 1, -1, -1)
    link_inverse = torch.argsort(link_order)
    queue_inverse = torch.argsort(queue_order)
    return replace(
        network,
        link_ids=tuple(network.link_ids[index] for index in link_order.tolist()),
        link_capacity_bits_per_time_unit=network.link_capacity_bits_per_time_unit[link_order],
        link_scheduling_policy=tuple(network.link_scheduling_policy[index] for index in link_order.tolist()),
        queue_ids=tuple(network.queue_ids[index] for index in queue_order.tolist()),
        queue_buffer_bits=network.queue_buffer_bits[queue_order],
        queue_weight=network.queue_weight[queue_order],
        queue_links=link_inverse[network.queue_links[queue_order]],
        path_links=link_inverse[network.path_links.clamp_min(0)].masked_fill(~network.path_mask, -1),
        path_queues=queue_inverse[network.path_queues.clamp_min(0)].masked_fill(~network.path_mask, -1),
    )


def test_model_is_invariant_to_padding_entity_order_and_disjoint_batching(network: SampleTensors):
    model = _model()
    padded = replace(
        network,
        path_links=F.pad(network.path_links, (0, 2), value=-1),
        path_queues=F.pad(network.path_queues, (0, 2), value=-1),
        path_mask=F.pad(network.path_mask, (0, 2), value=False),
    )
    second = replace(
        network,
        provenance=replace(network.provenance, sample_index=1),
        link_capacity_bits_per_time_unit=network.link_capacity_bits_per_time_unit * 2,
    )
    with torch.no_grad():
        prediction = model(network)
        torch.testing.assert_close(model(padded), prediction)
        torch.testing.assert_close(model(_permuted_graph(network)), prediction)
        batch = collate_samples([padded, second])
        torch.testing.assert_close(model(batch), torch.cat((prediction, model(second))))


def test_model_ignores_measured_traffic_and_outcomes(network: SampleTensors):
    model = _model()
    changed = replace(
        network,
        generated_bits_per_time_unit=network.generated_bits_per_time_unit * 100,
        generated_packets_per_time_unit=network.generated_packets_per_time_unit / 100,
        mean_delay=network.mean_delay + 100,
        delay_mask=~network.delay_mask,
    )
    with torch.no_grad():
        torch.testing.assert_close(model(changed), model(network), rtol=0, atol=0)


def test_empty_batch_returns_no_predictions():
    assert _model()(collate_samples([])).shape == (0,)


def test_tiny_network_backward_and_overfit(network: SampleTensors):
    model = _model()
    inputs = prepare_model_inputs(network)
    target = network.mean_delay[network.delay_mask]
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)

    def loss() -> torch.Tensor:
        prediction = model(inputs)[network.delay_mask]
        assert torch.isfinite(prediction).all() and (prediction > 0).all()
        return F.mse_loss(prediction.log(), target.log())

    initial = loss()
    initial.backward()
    for module in (model.flow_update, model.queue_update, model.link_update, model.occupancy_readout):
        gradients = [parameter.grad for parameter in module.parameters()]
        assert all(grad is not None and torch.isfinite(grad).all() for grad in gradients)
        assert any(torch.count_nonzero(grad) for grad in gradients)
    optimizer.step()
    for _ in range(119):
        optimizer.zero_grad(set_to_none=True)
        loss().backward()
        optimizer.step()
    with torch.no_grad():
        assert loss().item() < initial.item() * 0.03
        torch.testing.assert_close(model(inputs)[network.delay_mask], target, rtol=0.05, atol=0)


@pytest.mark.data
def test_forward_backward_on_real_training_sample():
    dataset = Path(__file__).resolve().parents[1] / "data" / "raw" / "all_mixed"
    if not (dataset / "train").is_dir():
        pytest.skip("RouteNet-Fermi All Mixed training data is unavailable")
    with closing(iter_split(dataset, "train", report=SplitReadReport())) as samples:
        sample = next(samples)
    model = _model()
    predictions = model(sample)
    assert predictions.shape == (len(sample.flow_ids),)
    assert torch.isfinite(predictions).all() and (predictions > 0).all()
    loss = F.mse_loss(predictions[sample.delay_mask].log(), sample.mean_delay[sample.delay_mask].log())
    loss.backward()
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS is unavailable in this session")
def test_mps_forward_backward_matches_cpu(network: SampleTensors):
    model = _model()
    inputs = prepare_model_inputs(network)
    with torch.no_grad():
        cpu_predictions = model(inputs)
    device = torch.device("mps")
    mps_predictions = model.to(device)(inputs.to(device))
    torch.testing.assert_close(mps_predictions.detach().cpu(), cpu_predictions, rtol=2e-4, atol=1e-5)
    mps_predictions.sum().backward()
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )
