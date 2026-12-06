import json
from contextlib import closing
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from twin import cache
from twin.data import (
    SampleProvenance,
    SampleTensors,
    SplitReadIssue,
    SplitReadReport,
    TrafficDistribution,
    iter_split,
)


def _sample(archive: str, index: int, delay: float) -> SampleTensors:
    return SampleTensors(
        provenance=SampleProvenance("train", archive, index),
        flow_ids=((0, 1, 0),),
        link_ids=((0, 1),),
        queue_ids=((0, 1, 0),),
        distributions=(
            TrafficDistribution(7, {"Distribution": "AR1-0", "EqLambda": 25.0}, 0, {"AvgPktSize": 5.0}),
        ),
        flow_tos=torch.tensor([2]),
        generated_bits_per_time_unit=torch.tensor([25.0]),
        generated_packets_per_time_unit=torch.tensor([5.0]),
        link_capacity_bits_per_time_unit=torch.tensor([100.0]),
        link_scheduling_policy=("FIFO",),
        queue_buffer_bits=torch.tensor([6400]),
        queue_weight=torch.tensor([0.0]),
        queue_links=torch.tensor([0]),
        path_links=torch.tensor([[0, -1]]),
        path_queues=torch.tensor([[0, -1]]),
        path_mask=torch.tensor([[True, False]]),
        mean_delay=torch.tensor([delay]),
        delay_mask=torch.tensor([True]),
    )


def _assert_equal(actual: SampleTensors, expected: SampleTensors) -> None:
    for field in fields(SampleTensors):
        left, right = getattr(actual, field.name), getattr(expected, field.name)
        if isinstance(right, torch.Tensor):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
        else:
            assert left == right, field.name


@pytest.fixture
def fake_source(monkeypatch: pytest.MonkeyPatch):
    state = SimpleNamespace(
        samples=[_sample("a.tar.gz", 0, 0.125), _sample("b.tar.gz", 3, 0.25), _sample("b.tar.gz", 4, 0.5)],
        issues=[SplitReadIssue("b.tar.gz", 2, "unstable_record", "unstable synthetic record")],
    )

    def read(_root, split, *, report, archives):
        assert split == "train"
        report.selected_archives = tuple(
            sorted(
                {sample.provenance.archive for sample in state.samples} if archives is None else set(archives)
            )
        )
        report.issues = [issue for issue in state.issues if issue.archive in report.selected_archives]
        for sample in state.samples:
            if sample.provenance.archive in report.selected_archives:
                report.yielded_samples += 1
                yield sample
        report.exhausted = True

    monkeypatch.setattr(cache, "iter_split", read)
    return state


def test_cache_manifest_and_complete_round_trip(tmp_path: Path, fake_source):
    raw = tmp_path / "raw"
    target = tmp_path / "cache"
    manifest = cache.build_split_cache(raw, target, "train", samples_per_shard=2)

    assert manifest.schema_version == cache.CACHE_SCHEMA_VERSION
    assert manifest.dataset_root == str(raw)
    assert manifest.source_archives == ("a.tar.gz", "b.tar.gz")
    assert not manifest.source_is_subset
    assert manifest.sample_count == 3
    assert [shard.sample_count for shard in manifest.shards] == [2, 1]
    assert manifest.issues == tuple(fake_source.issues)
    assert not manifest.has_source_errors
    assert cache.load_cache_manifest(target, "train") == manifest
    loaded = list(cache.iter_cached_split(target, "train"))
    for actual, expected in zip(loaded, fake_source.samples, strict=True):
        _assert_equal(actual, expected)


def test_cache_replacement_keeps_active_reader_on_old_generation(tmp_path: Path, fake_source):
    target = tmp_path / "cache"
    first = cache.build_split_cache(tmp_path, target, "train", samples_per_shard=1)
    with closing(cache.iter_cached_split(target, "train")) as old_reader:
        _assert_equal(next(old_reader), fake_source.samples[0])
        second = cache.build_split_cache(tmp_path, target, "train", archives=["b.tar.gz"])
        for sample, expected in zip(old_reader, fake_source.samples[1:], strict=True):
            _assert_equal(sample, expected)

    assert first.generation != second.generation
    assert second.source_is_subset
    assert second.source_archives == ("b.tar.gz",)
    assert second.sample_count == 2
    assert cache.load_cache_manifest(target, "train") == second
    assert [sample.provenance.sample_index for sample in cache.iter_cached_split(target, "train")] == [3, 4]

    empty = cache.build_split_cache(tmp_path, target, "train", archives=[])
    assert empty.source_is_subset
    assert empty.source_archives == empty.shards == ()
    assert list(cache.iter_cached_split(target, "train")) == []


@pytest.mark.parametrize("operation", ["write_shard", "publish"])
def test_interrupted_rebuild_preserves_current_manifest(tmp_path: Path, fake_source, monkeypatch, operation):
    target = tmp_path / "cache"
    original = cache.build_split_cache(tmp_path, target, "train", samples_per_shard=1)

    def abort(*_args, **_kwargs):
        raise KeyboardInterrupt

    if operation == "write_shard":
        monkeypatch.setattr(torch, "save", abort)
    else:
        monkeypatch.setattr(Path, "replace", abort)
    with pytest.raises(KeyboardInterrupt):
        cache.build_split_cache(tmp_path, target, "train", archives=["a.tar.gz"], samples_per_shard=1)
    assert cache.load_cache_manifest(target, "train") == original
    assert len(list(cache.iter_cached_split(target, "train"))) == 3
    assert not list((target / "train").glob(".build-*"))


def test_hard_source_issues_require_explicit_partial_build(tmp_path: Path, fake_source):
    target = tmp_path / "cache"
    first = cache.build_split_cache(tmp_path, target, "train")
    fake_source.issues.append(SplitReadIssue("a.tar.gz", 1, "archive_error", "truncated fixture archive"))

    with pytest.raises(cache.CacheBuildError) as error:
        cache.build_split_cache(tmp_path, target, "train")
    assert error.value.report.issues == fake_source.issues
    assert cache.load_cache_manifest(target, "train") == first

    partial = cache.build_split_cache(tmp_path, target, "train", allow_partial=True)
    assert partial.has_source_errors
    assert partial.issues == tuple(fake_source.issues)


def test_rejects_missing_and_incompatible_caches(tmp_path: Path, fake_source):
    target = tmp_path / "cache"
    with pytest.raises(FileNotFoundError, match="manifest.json"):
        list(cache.iter_cached_split(target, "train"))
    manifest = cache.build_split_cache(tmp_path, target, "train")
    manifest_path = target / "train" / "manifest.json"
    bad = manifest.model_dump(mode="json")
    bad["schema_version"] += 1
    manifest_path.write_text(json.dumps(bad))

    with pytest.raises(cache.CacheFormatError, match="Unsupported cache schema"):
        list(cache.iter_cached_split(target, "train"))

    manifest_path.write_text(manifest.model_dump_json())
    (target / "train" / manifest.generation / manifest.shards[0].file).unlink()
    with pytest.raises(cache.CacheFormatError, match="Unable to read cache shard"):
        list(cache.iter_cached_split(target, "train"))


def test_rejects_non_schema_shard_content(tmp_path: Path, fake_source):
    target = tmp_path / "cache"
    manifest = cache.build_split_cache(tmp_path, target, "train")
    shard = target / "train" / manifest.generation / manifest.shards[0].file
    torch.save([{}] * manifest.sample_count, shard)
    with pytest.raises(cache.CacheFormatError, match="Sample fields do not match"):
        list(cache.iter_cached_split(target, "train"))

    torch.save(SimpleNamespace(payload=[]), shard)
    with pytest.raises(cache.CacheFormatError, match="Unable to read cache shard"):
        list(cache.iter_cached_split(target, "train"))


@pytest.mark.data
def test_real_archive_cache_round_trip(tmp_path: Path):
    dataset = Path(__file__).resolve().parents[1] / "data" / "raw" / "all_mixed"
    train = dataset / "train"
    if not train.is_dir():
        pytest.skip("RouteNet-Fermi All Mixed data is unavailable")
    archive = min(train.rglob("*.tar.gz"), key=lambda path: path.stat().st_size).relative_to(train).as_posix()
    report = SplitReadReport()
    raw_samples = list(iter_split(dataset, "train", report=report, archives=[archive]))

    manifest = cache.build_split_cache(dataset, tmp_path, "train", archives=[archive], samples_per_shard=1)
    cached_samples = list(cache.iter_cached_split(tmp_path, "train"))

    assert manifest.sample_count == len(raw_samples) == len(cached_samples) > 0
    assert manifest.issues == tuple(report.issues)
    for actual, expected in zip(cached_samples, raw_samples, strict=True):
        _assert_equal(actual, expected)
