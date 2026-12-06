from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path

import pytest
import torch
from third_party.datanetAPI import Sample

from twin import baselines
from twin.data import SampleProvenance, tensorize_sample
from twin.model import RouteNetFermi
from twin.train import CHECKPOINT_VERSION, TrainConfig


@pytest.fixture
def fixture_sources(three_node_sample: Sample, monkeypatch: pytest.MonkeyPatch):
    raw = {
        "train": {"train.tar.gz": "training digest"},
        "validation": {"validation.tar.gz": "validation digest"},
        "test": {"test.tar.gz": "held-out digest"},
    }
    sample = tensorize_sample(three_node_sample, provenance=SampleProvenance("train", "train.tar.gz", 0))
    reads = []
    discoveries = []

    def sources(_root, split, limit):
        discoveries.append((split, limit))
        return raw[split]

    def reader(_root, split, *, report, archives):
        selected = tuple(archives)
        reads.append(split)
        report.selected_archives = selected
        report.yielded_samples = 1
        yield replace(sample, provenance=SampleProvenance(split, selected[0], 0))
        report.exhausted = True

    monkeypatch.setattr(baselines, "_source_archives", sources)
    monkeypatch.setattr(baselines, "iter_split", reader)
    return raw, reads, discoveries


def _checkpoint(tmp_path: Path, sources: dict) -> Path:
    config = TrainConfig(device="cpu", hidden_dim=4, rounds=2)
    model = RouteNetFermi(hidden_dim=config.hidden_dim, rounds=config.rounds)
    metadata = {
        "schema_version": CHECKPOINT_VERSION,
        "model_name": "route_net_fermi",
        "config": asdict(config),
        "selected_epoch": 1,
        "selected_validation_mape_percent": 32.5,
        "selection_metric": "validation per-flow MAPE percent",
        "archive_limit_per_split": 1,
        "source_archives_sha256": {split: sources[split] for split in ("train", "validation")},
    }
    path = tmp_path / "frozen.pt"
    torch.save({"metadata": metadata, "state_dict": model.state_dict()}, path)
    return path


def test_optional_checkpoint_compares_four_predictors_on_one_cohort(tmp_path: Path, fixture_sources):
    source, reads, discovered = fixture_sources
    checkpoint = _checkpoint(tmp_path, source)
    comparison = baselines.run_baselines(tmp_path, checkpoint=checkpoint)

    assert reads == ["train", "test"]
    assert discovered == [("train", None), ("test", None), ("train", 1), ("validation", 1)]
    assert comparison["checkpoint"]["sha256"] == sha256(checkpoint.read_bytes()).hexdigest()
    assert comparison["checkpoint"]["selected_epoch"] == 1
    assert comparison["checkpoint"]["archive_limit_per_split"] == 1
    assert comparison["checkpoint"]["source_archives_sha256"]["validation"] == source["validation"]
    test = comparison["splits"]["test"]
    assert test["archive_coverage"] == {"test.tar.gz": {"samples": 1, "source_issues": 0}}
    scores = test["evaluation"]
    assert scores["model_names"] == ["mm1", "md1", "learned", "route_net_fermi"]
    assert scores["min_delay_exclusive"] == 1e-12
    assert scores["overall"]["shared_predicted_flows"] == 2
    assert scores["overall"]["models"]["route_net_fermi"]["own"]["predicted_flows"] == 2


def test_existing_m2_mode_keeps_validation_and_test(tmp_path: Path, fixture_sources):
    _, reads, _ = fixture_sources
    report = baselines.run_baselines(tmp_path)

    assert reads == ["train", "validation", "test"]
    assert "checkpoint" not in report
    assert report["schema_version"] == 1
    for split in ("validation", "test"):
        assert "archive_coverage" not in report["splits"][split]
        assert report["splits"][split]["evaluation"]["model_names"] == ["mm1", "md1", "learned"]


def test_checkpoint_fingerprint_and_held_out_overlap_checked_before_training(tmp_path: Path, fixture_sources):
    source, reads, _ = fixture_sources
    checkpoint = _checkpoint(tmp_path, source)
    source["train"]["train.tar.gz"] = "changed"
    with pytest.raises(ValueError, match="training and validation|train archive hashes"):
        baselines.run_baselines(tmp_path, checkpoint=checkpoint)
    assert reads == []
    source["train"]["train.tar.gz"] = "training digest"
    source["test"]["test.tar.gz"] = "validation digest"
    with pytest.raises(ValueError, match="overlaps fitting or checkpoint-selection"):
        baselines.run_baselines(tmp_path, checkpoint=checkpoint)
    assert reads == []
