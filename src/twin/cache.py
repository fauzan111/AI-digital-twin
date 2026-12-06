"""Build and read versioned, split-specific tensor caches."""

from collections.abc import Iterable, Iterator
from contextlib import closing
from dataclasses import asdict, fields
from pathlib import Path
from pickle import UnpicklingError
from tempfile import TemporaryDirectory
from uuid import uuid4

import torch
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from twin.data import (
    SampleProvenance,
    SampleTensors,
    SplitReadIssue,
    SplitReadReport,
    TrafficDistribution,
    iter_split,
)

CACHE_SCHEMA_VERSION = 1
_ADVISORY_KINDS = frozenset({"optional_stream_short", "unstable_record"})
_SAMPLE_FIELDS = {field.name for field in fields(SampleTensors)}


class CacheFormatError(ValueError):
    """The committed cache is incompatible, incomplete, or corrupt."""


class CacheBuildError(RuntimeError):
    """The source scan reported failures and its cache was not published."""

    def __init__(self, report: SplitReadReport):
        self.report = report
        failures = sum(issue.kind not in _ADVISORY_KINDS for issue in report.issues)
        super().__init__(f"Source scan reported {failures} failures. The cache was not published.")


class CacheShard(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    file: str
    sample_count: int = Field(gt=0)


class CacheManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    schema_version: int
    dataset_root: str
    split: str
    generation: str = Field(pattern=r"^generation-[0-9a-f]{32}$")
    source_archives: tuple[str, ...]
    source_is_subset: bool
    samples_per_shard: int = Field(gt=0)
    sample_count: int = Field(ge=0)
    shards: tuple[CacheShard, ...]
    issues: tuple[SplitReadIssue, ...]

    @property
    def has_source_errors(self) -> bool:
        return any(issue.kind not in _ADVISORY_KINDS for issue in self.issues)


class _SampleMetadata(BaseModel):
    provenance: SampleProvenance
    flow_ids: tuple[tuple[int, int, int], ...]
    link_ids: tuple[tuple[int, int], ...]
    queue_ids: tuple[tuple[int, int, int], ...]
    distributions: tuple[TrafficDistribution, ...]
    link_scheduling_policy: tuple[str, ...]


def _split_directory(cache_root: str | Path, split: str) -> Path:
    if split not in {"train", "validation", "test"}:
        raise ValueError(f"Unknown dataset split: {split}")
    return Path(cache_root) / split


def _shard_name(index: int) -> str:
    return f"shard-{index:05d}.pt"


def _encode_sample(sample: SampleTensors) -> dict:
    payload = {name: getattr(sample, name) for name in _SAMPLE_FIELDS}
    payload["provenance"] = asdict(sample.provenance)
    payload["distributions"] = tuple(asdict(distribution) for distribution in sample.distributions)
    return payload


def _write_shard(generation: Path, shards: list[CacheShard], samples: list[dict]) -> None:
    filename = _shard_name(len(shards))
    torch.save(samples, generation / filename)
    shards.append(CacheShard(file=filename, sample_count=len(samples)))
    samples.clear()


def build_split_cache(
    dataset_root: str | Path,
    cache_root: str | Path,
    split: str,
    *,
    archives: Iterable[str] | None = None,
    samples_per_shard: int = 16,
    allow_partial: bool = False,
) -> CacheManifest:
    """Stream one split or archive subset and atomically publish its manifest.

    Builds retain at most one shard of sample payloads. A failed build leaves the
    previous manifest in place. Archived generations remain available to readers
    that opened the previous manifest. Rebuild snapshots after source changes.
    """
    if type(samples_per_shard) is not int or samples_per_shard < 1:
        raise ValueError("samples_per_shard must be a positive integer")
    split_directory = _split_directory(cache_root, split)
    source = Path(dataset_root).resolve()
    split_directory.mkdir(parents=True, exist_ok=True)
    generation = f"generation-{uuid4().hex}"
    report = SplitReadReport()
    shards = []
    pending = []
    with TemporaryDirectory(prefix=".build-", dir=split_directory) as directory:
        staging = Path(directory)
        staged_generation = staging / generation
        staged_generation.mkdir()
        with closing(iter_split(source, split, report=report, archives=archives)) as samples:
            for sample in samples:
                pending.append(_encode_sample(sample))
                if len(pending) == samples_per_shard:
                    _write_shard(staged_generation, shards, pending)
        if pending:
            _write_shard(staged_generation, shards, pending)
        manifest = CacheManifest(
            schema_version=CACHE_SCHEMA_VERSION,
            dataset_root=str(source),
            split=split,
            generation=generation,
            source_archives=report.selected_archives,
            source_is_subset=archives is not None,
            samples_per_shard=samples_per_shard,
            sample_count=report.yielded_samples,
            shards=tuple(shards),
            issues=tuple(report.issues),
        )
        if not allow_partial and manifest.has_source_errors:
            raise CacheBuildError(report)
        staged_manifest = staging / "manifest.json"
        staged_manifest.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
        staged_generation.rename(split_directory / generation)
        staged_manifest.replace(split_directory / "manifest.json")
    return manifest


def load_cache_manifest(cache_root: str | Path, split: str) -> CacheManifest:
    """Load and validate the committed manifest for this split."""
    path = _split_directory(cache_root, split) / "manifest.json"
    try:
        manifest = CacheManifest.model_validate_json(path.read_bytes())
    except ValidationError as error:
        raise CacheFormatError(f"Invalid cache manifest at {path}: {error}") from error
    if manifest.schema_version != CACHE_SCHEMA_VERSION:
        raise CacheFormatError(
            f"Unsupported cache schema version {manifest.schema_version}. Expected {CACHE_SCHEMA_VERSION}."
        )
    if manifest.split != split:
        raise CacheFormatError(f"Cache manifest split {manifest.split!r} does not match {split!r}")
    if (
        sum(shard.sample_count for shard in manifest.shards) != manifest.sample_count
        or any(shard.sample_count > manifest.samples_per_shard for shard in manifest.shards)
        or any(shard.file != _shard_name(index) for index, shard in enumerate(manifest.shards))
    ):
        raise CacheFormatError(f"Invalid shard counts or names in {path}")
    if tuple(sorted(set(manifest.source_archives))) != manifest.source_archives or any(
        issue.archive not in manifest.source_archives for issue in manifest.issues
    ):
        raise CacheFormatError(f"Invalid source archive coverage in {path}")
    return manifest


def _decode_sample(payload: dict) -> SampleTensors:
    if not isinstance(payload, dict) or payload.keys() != _SAMPLE_FIELDS:
        raise CacheFormatError("Sample fields do not match the cache schema")
    metadata = _SampleMetadata.model_validate({name: payload[name] for name in _SampleMetadata.model_fields})
    flows = len(metadata.flow_ids)
    links = len(metadata.link_ids)
    queues = len(metadata.queue_ids)
    if len(metadata.distributions) != flows or len(metadata.link_scheduling_policy) != links:
        raise CacheFormatError("Sample metadata row counts do not match its IDs")
    path_links = payload["path_links"]
    if not isinstance(path_links, torch.Tensor) or path_links.ndim != 2 or path_links.shape[0] != flows:
        raise CacheFormatError("Invalid path_links dimensions in a cached sample")
    path_shape = tuple(path_links.shape)
    specs = {
        "flow_tos": (torch.long, (flows,)),
        "generated_bits_per_time_unit": (torch.float32, (flows,)),
        "generated_packets_per_time_unit": (torch.float32, (flows,)),
        "link_capacity_bits_per_time_unit": (torch.float32, (links,)),
        "queue_buffer_bits": (torch.long, (queues,)),
        "queue_weight": (torch.float32, (queues,)),
        "queue_links": (torch.long, (queues,)),
        "path_links": (torch.long, path_shape),
        "path_queues": (torch.long, path_shape),
        "path_mask": (torch.bool, path_shape),
        "mean_delay": (torch.float32, (flows,)),
        "delay_mask": (torch.bool, (flows,)),
    }
    for name, (dtype, shape) in specs.items():
        tensor = payload[name]
        if not isinstance(tensor, torch.Tensor) or tensor.dtype != dtype or tuple(tensor.shape) != shape:
            raise CacheFormatError(f"Invalid {name} tensor in a cached sample")
    return SampleTensors(
        **(payload | {name: getattr(metadata, name) for name in _SampleMetadata.model_fields})
    )


def _read_shard(path: Path, sample_count: int) -> list[dict]:
    try:
        payloads = torch.load(path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, EOFError, UnpicklingError) as error:
        raise CacheFormatError(f"Unable to read cache shard {path}: {error}") from error
    if not isinstance(payloads, list) or len(payloads) != sample_count:
        raise CacheFormatError(f"Invalid sample count in cache shard {path}")
    return payloads


def iter_cached_split(cache_root: str | Path, split: str) -> Iterator[SampleTensors]:
    """Stream cached samples from one committed generation, with tensors on CPU."""
    manifest = load_cache_manifest(cache_root, split)
    generation = _split_directory(cache_root, split) / manifest.generation
    if not generation.is_dir():
        raise CacheFormatError(f"Cache generation is missing: {generation}")
    source_archives = set(manifest.source_archives)
    previous_id = None
    for shard in manifest.shards:
        path = generation / shard.file
        for index, payload in enumerate(_read_shard(path, shard.sample_count)):
            try:
                sample = _decode_sample(payload)
            except (CacheFormatError, ValidationError) as error:
                raise CacheFormatError(f"Invalid sample {index} in cache shard {path}: {error}") from error
            provenance = sample.provenance
            if (
                provenance.split != split
                or provenance.archive not in source_archives
                or provenance.sample_index < 0
            ):
                raise CacheFormatError(f"Invalid sample provenance in cache shard {path}: {provenance}")
            if previous_id is not None and provenance.sample_id <= previous_id:
                raise CacheFormatError(f"Out-of-order or duplicate sample ID in cache shard {path}")
            previous_id = provenance.sample_id
            yield sample
