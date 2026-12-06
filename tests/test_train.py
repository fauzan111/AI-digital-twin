from dataclasses import replace
from pathlib import Path

import pytest
import torch
from third_party.datanetAPI import Sample

from twin import train
from twin.data import SampleProvenance, SampleTensors, SplitReadIssue, tensorize_sample
from twin.model import RouteNetFermi


def test_minimum_delay_uses_unrounded_cutoff_and_label_mask():
    labels = torch.tensor([0.1, 0.2, float("inf"), 0.0], dtype=torch.float32)
    masks = torch.tensor([True, False, True, True])
    assert train._eligible_indices(labels, masks, 0.1).tolist() == [0]


@pytest.fixture
def streams(three_node_sample: Sample, monkeypatch: pytest.MonkeyPatch):
    training = tensorize_sample(three_node_sample, provenance=SampleProvenance("train", "small.tar.gz", 0))
    validation = replace(training, provenance=SampleProvenance("validation", "dev.tar.gz", 0))
    calls = []
    samples_by_split = {
        "train": [training, replace(training, provenance=replace(training.provenance, sample_index=2))],
        "validation": [validation],
    }
    issues_by_split = {"train": [], "validation": []}

    def archives(_root, split, limit):
        calls.append(("discover", split, limit))
        return {samples_by_split[split][0].provenance.archive: "digest"}

    def reader(_root, split, *, report, archives):
        calls.append(("read", split))
        report.selected_archives = tuple(archives)
        report.issues = issues_by_split[split]
        for sample in samples_by_split[split]:
            report.yielded_samples += 1
            yield sample
        report.exhausted = True

    monkeypatch.setattr(train, "_archives", archives)
    monkeypatch.setattr(train, "iter_split", reader)
    return validation, calls, samples_by_split, issues_by_split


def test_train_selects_validation_epoch_and_round_trips(tmp_path: Path, streams, monkeypatch):
    validation, calls, _, _ = streams
    actual_validate = train._validate_epoch
    captured = []
    proposed_scores = iter((3.0, 1.0, 1.0))

    def validate(model, samples, config):
        metrics, _ = actual_validate(model, samples, config)
        assert not model.training
        with torch.inference_mode():
            captured.append(model(validation))
        score = next(proposed_scores)
        metrics["overall"]["models"]["route_net_fermi"]["own"]["per_flow"]["mape_percent"] = score
        return metrics, score

    monkeypatch.setattr(train, "_validate_epoch", validate)
    config = train.TrainConfig(epochs=3, hidden_dim=4, rounds=2, device="cpu", batch_size=2)
    checkpoint = tmp_path / "output" / "model.pt"
    summary = train.train_route_net(tmp_path, checkpoint, config=config, archive_limit=1)
    model, metadata = train.load_checkpoint(checkpoint)

    assert summary == metadata
    assert summary["selected_epoch"] == 2
    assert summary["selected_validation_mape_percent"] == 1.0
    assert summary["training_order"] == "sorted split-relative archive path, then raw record ordinal"
    assert all(epoch["training"]["samples"] == 2 for epoch in summary["epochs"])
    assert all(epoch["training"]["fitted_flows"] == 4 for epoch in summary["epochs"])
    assert all(epoch["training"]["optimizer_steps"] == 1 for epoch in summary["epochs"])
    assert calls == [
        ("discover", "train", 1),
        ("discover", "validation", 1),
        ("read", "train"),
        ("read", "validation"),
        ("read", "train"),
        ("read", "validation"),
        ("read", "train"),
        ("read", "validation"),
    ]
    assert not model.training
    with torch.inference_mode():
        torch.testing.assert_close(model(validation), captured[1], rtol=0, atol=0)


def test_auto_falls_back_after_mps_probe_failure(tmp_path: Path, streams, monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    failures = []

    def failing_probe(_model, sample: SampleTensors):
        failures.append(sample.provenance.split)
        raise RuntimeError("fixture GPU error")

    monkeypatch.setattr(train, "_probe_mps", failing_probe)
    model = RouteNetFermi(hidden_dim=4, rounds=2)
    device, status = train._choose_device(model, "auto", tmp_path, {"small.tar.gz": "digest"})
    assert device.type == "cpu"
    assert status["mps_probe"] == "failed"
    assert "fixture GPU error" in status["fallback_reason"]
    with pytest.raises(RuntimeError, match="MPS forward/backward probe failed"):
        train._choose_device(model, "mps", tmp_path, {"small.tar.gz": "digest"})
    assert failures == ["train", "train"]


def test_hard_source_issue_or_wrong_split_preserves_checkpoint(tmp_path: Path, streams):
    validation, _, samples, issues = streams
    checkpoint = tmp_path / "existing.pt"
    checkpoint.write_bytes(b"previous")
    config = train.TrainConfig(device="cpu", hidden_dim=4, rounds=2)
    samples["train"] = [validation]
    with pytest.raises(ValueError, match="Expected only train"):
        train.train_route_net(tmp_path, checkpoint, config=config)
    assert checkpoint.read_bytes() == b"previous"

    samples["train"] = [replace(validation, provenance=SampleProvenance("train", "small.tar.gz", 0))]
    issues["train"] = [SplitReadIssue("small.tar.gz", 1, "record_error", "fixture malformed row")]
    with pytest.raises(RuntimeError, match="train source failure"):
        train.train_route_net(tmp_path, checkpoint, config=config)
    assert checkpoint.read_bytes() == b"previous"


def test_failed_checkpoint_publication_keeps_prior_file(tmp_path: Path, monkeypatch):
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"previous")

    def fail_replacement(*_args):
        raise OSError("fixture interrupted publication")

    monkeypatch.setattr(Path, "replace", fail_replacement)
    with pytest.raises(OSError, match="fixture interrupted"):
        train._atomic_checkpoint(checkpoint, {"value": torch.ones(1)})
    assert list(tmp_path.iterdir()) == [checkpoint]
    assert checkpoint.read_bytes() == b"previous"
