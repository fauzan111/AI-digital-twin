"""Inspect All Mixed archives and decoded samples without building tensor caches."""

import argparse
import hashlib
import json
import math
import sys
import tarfile
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from itertools import combinations
from pathlib import Path
from tempfile import NamedTemporaryFile

import networkx as nx
import numpy as np
import torch
from third_party.datanetAPI import DatanetAPI, TimeDist

from twin.data import SampleTensors, SplitReadReport, iter_split

SPLITS = ("train", "validation", "test")
_DELAY_BIN_RATIO = 1.05
_FEATURE_NAMES = (
    "generated_bits_per_time_unit",
    "generated_packets_per_time_unit",
    "link_capacity_bits_per_time_unit",
    "queue_buffer_bits",
    "queue_weight",
    "flow_tos",
)
_COUNT_NAMES = (
    "samples",
    "active_flows",
    "valid_delay_labels",
    "masked_delay_labels",
    "directed_links",
    "egress_queues",
)


@dataclass
class _Ranges:
    count: int = 0
    minimum: float | None = None
    maximum: float | None = None

    def add(self, values: np.ndarray) -> None:
        if values.size:
            self.merge(_Ranges(int(values.size), float(values.min()), float(values.max())))

    def merge(self, other: "_Ranges") -> None:
        if other.count:
            self.minimum = other.minimum if self.minimum is None else min(self.minimum, other.minimum)
            self.maximum = other.maximum if self.maximum is None else max(self.maximum, other.maximum)
            self.count += other.count


@dataclass
class _Decoded:
    counts: Counter = field(default_factory=Counter)
    traffic: Counter = field(default_factory=Counter)
    link_policies: Counter = field(default_factory=Counter)
    sample_policies: Counter = field(default_factory=Counter)
    topology_counts: Counter = field(default_factory=Counter)
    topologies: dict[str, tuple[tuple[int, int], ...]] = field(default_factory=dict)
    sizes: dict[int, Counter] = field(default_factory=dict)
    features: dict[str, _Ranges] = field(default_factory=dict)
    delay_range: _Ranges = field(default_factory=_Ranges)
    delay_sum: float = 0.0
    delay_bins: Counter = field(default_factory=Counter)

    def add_sample(self, sample: SampleTensors) -> None:
        delay = sample.mean_delay.numpy()[sample.delay_mask.numpy()]
        links = sample.link_ids
        node_count = len({node for link in links for node in link})
        graph_id = hashlib.sha256(json.dumps(links, separators=(",", ":")).encode()).hexdigest()
        self.topology_counts[graph_id] += 1
        self.topologies.setdefault(graph_id, links)
        counts = Counter(
            samples=1,
            active_flows=len(sample.flow_ids),
            valid_delay_labels=len(delay),
            masked_delay_labels=len(sample.flow_ids) - len(delay),
            directed_links=len(links),
            egress_queues=len(sample.queue_ids),
        )
        self.counts.update(counts)
        self.sizes.setdefault(node_count, Counter()).update(counts)
        self.link_policies.update(sample.link_scheduling_policy)
        self.sample_policies["+".join(sorted(set(sample.link_scheduling_policy)))] += 1
        self.traffic.update(
            _traffic_label(distribution.time_code, distribution.time_parameters)
            for distribution in sample.distributions
        )
        for name in _FEATURE_NAMES:
            self.features.setdefault(name, _Ranges()).add(getattr(sample, name).numpy())
        self.features.setdefault("mean_generated_packet_bits", _Ranges()).add(
            sample.generated_bits_per_time_unit.numpy() / sample.generated_packets_per_time_unit.numpy()
        )
        self.features.setdefault("route_hops", _Ranges()).add(sample.path_mask.numpy().sum(axis=1))
        self.features.setdefault("offered_link_utilization", _Ranges()).add(sample.link_utilization().numpy())
        if delay.size:
            self.delay_range.add(delay)
            self.delay_sum += float(delay.sum(dtype=np.float64))
            bins, counts = np.unique(
                np.floor(np.log(delay.astype(np.float64)) / math.log(_DELAY_BIN_RATIO)), return_counts=True
            )
            self.delay_bins.update(
                {int(index): int(count) for index, count in zip(bins, counts, strict=True)}
            )

    def merge(self, other: "_Decoded") -> None:
        self.counts.update(other.counts)
        self.traffic.update(other.traffic)
        self.link_policies.update(other.link_policies)
        self.sample_policies.update(other.sample_policies)
        self.topology_counts.update(other.topology_counts)
        self.topologies.update(other.topologies)
        for size, counts in other.sizes.items():
            self.sizes.setdefault(size, Counter()).update(counts)
        for name, ranges in other.features.items():
            self.features.setdefault(name, _Ranges()).merge(ranges)
        self.delay_range.merge(other.delay_range)
        self.delay_sum += other.delay_sum
        self.delay_bins.update(other.delay_bins)

    def summary(self) -> dict:
        quantiles = {}
        if self.delay_range.count:
            cumulative = 0
            percentiles = iter((1, 10, 25, 50, 75, 90, 95, 99))
            percentile = next(percentiles)
            for bin_index, count in sorted(self.delay_bins.items()):
                cumulative += count
                while percentile is not None and cumulative >= math.ceil(
                    self.delay_range.count * percentile / 100
                ):
                    quantiles[f"p{percentile}"] = _DELAY_BIN_RATIO ** (bin_index + 0.5)
                    percentile = next(percentiles, None)
        return {
            "counts": {name: self.counts[name] for name in _COUNT_NAMES},
            "by_incident_node_count": self.sizes,
            "traffic_models_by_active_flow": self.traffic,
            "scheduling_policies_by_directed_link": self.link_policies,
            "scheduling_policy_sets_by_sample": self.sample_policies,
            "feature_ranges": {name: asdict(ranges) for name, ranges in self.features.items()},
            "valid_mean_delay": {
                **asdict(self.delay_range),
                "mean": self.delay_sum / self.delay_range.count if self.delay_range.count else None,
                "approximate_percentiles": quantiles,
                "log_histogram_counts": dict(sorted(self.delay_bins.items())),
            },
            "topologies": {
                fingerprint: {
                    "samples": self.topology_counts[fingerprint],
                    "directed_links": len(links),
                    "incident_nodes": len({node for link in links for node in link}),
                }
                for fingerprint, links in self.topologies.items()
            },
        }


def _traffic_label(code: int, parameters: dict) -> str:
    label = TimeDist(code).name
    variant = parameters.get("Distribution")
    return f"{label}/{variant}" if variant else label


def _read_status(path: Path) -> list[str]:
    with tarfile.open(path, "r|gz") as archive:
        folder = archive.next()
        name = f"{folder.name}/stability.txt" if folder else ""
        for member in archive:
            if member.name == name and member.isfile():
                with archive.extractfile(member) as source:
                    return [
                        "blank" if not row.strip() else "stable" if b";OK;" in row else "unstable"
                        for row in source
                    ]
    raise ValueError("Raw status member stability.txt is missing")


def _scan_archive(task: tuple[Path, str, str]) -> tuple[dict, _Decoded]:
    root, split, archive = task
    path = root / split / archive
    checksum = None
    archive_error = None
    try:
        with path.open("rb") as source:
            checksum = hashlib.file_digest(source, "sha256").hexdigest()
        statuses = _read_status(path)
    except (OSError, EOFError, ValueError, tarfile.TarError) as error:
        archive_error = f"{type(error).__name__}: {error}"
        statuses = []

    report = SplitReadReport()
    decoded = _Decoded()
    yielded = set()
    for sample in iter_split(root, split, report=report, archives=[archive]):
        yielded.add(sample.provenance.sample_index)
        decoded.add_sample(sample)
    reported_rows = {
        issue.record_index
        for issue in report.issues
        if issue.record_index is not None
        and issue.kind in {"unstable_record", "record_error", "tensor_error"}
    }
    return (
        {
            "archive": archive,
            "sha256": checksum,
            "raw_status_records": len(statuses),
            "raw_status_counts": Counter(statuses),
            "raw_inventory_error": archive_error,
            "decoded_samples": report.yielded_samples,
            "duplicate_decoded_ordinals": report.yielded_samples - len(yielded),
            "decoded_without_stable_status": sorted(
                index for index in yielded if index >= len(statuses) or statuses[index] != "stable"
            ),
            "unaccounted_raw_ordinals": sorted(set(range(len(statuses))) - yielded - reported_rows),
            "reader_issue_counts": Counter(issue.kind for issue in report.issues),
            "reader_issues": [asdict(issue) for issue in report.issues],
        },
        decoded,
    )


def _overlap(topologies: dict[str, dict], archives: dict[str, list[dict]]) -> dict:
    graphs = {key: nx.DiGraph(edges) for samples in topologies.values() for key, edges in samples.items()}
    degree_profiles = {
        key: sorted((graph.in_degree(node), graph.out_degree(node)) for node in graph)
        for key, graph in graphs.items()
    }
    overlap = {}
    for left, right in combinations(topologies, 2):
        left_archives = {item["sha256"] for item in archives[left] if item["sha256"]}
        right_archives = {item["sha256"] for item in archives[right] if item["sha256"]}
        overlap[f"{left}:{right}"] = {
            "shared_archive_sha256": sorted(left_archives & right_archives),
            "shared_labeled_topology_sha256": sorted(topologies[left].keys() & topologies[right].keys()),
            "directed_isomorphic_topology_pairs": [
                [a, b]
                for a in sorted(topologies[left])
                for b in sorted(topologies[right])
                if degree_profiles[a] == degree_profiles[b]
                and (a == b or nx.is_isomorphic(graphs[a], graphs[b]))
            ],
        }
    return overlap


def run_census(
    dataset_root: Path,
    *,
    splits: Sequence[str] = SPLITS,
    limit_archives: int | None = None,
    workers: int = 1,
    progress: Callable[[str], None] | None = None,
) -> dict:
    """Summarize decoded samples and raw status rows using one archive at a time per worker."""
    if workers < 1 or (limit_archives is not None and limit_archives < 1):
        raise ValueError("Worker count and archive limit must be positive")
    dataset_root = dataset_root.resolve()
    summaries = {}
    archives_per_split = {}
    topologies = {}
    pool = ProcessPoolExecutor(workers, initializer=_limit_torch_threads) if workers > 1 else nullcontext()
    with pool as executor:
        for split in dict.fromkeys(splits):
            if split not in SPLITS:
                raise ValueError(f"Unknown dataset split: {split}")
            split_root = dataset_root / split
            reader = DatanetAPI(str(split_root))
            available = sorted(
                Path(directory, name).relative_to(split_root).as_posix()
                for directory, name in reader.get_available_files()
            )
            if not available:
                raise FileNotFoundError(f"No dataset archives found under {split_root}")
            selected = available[:limit_archives]
            jobs = ((dataset_root, split, archive) for archive in selected)
            if progress:
                progress(f"{split}: scanning {len(selected)} of {len(available)} archives")
            results = executor.map(_scan_archive, jobs) if executor else map(_scan_archive, jobs)
            decoded = _Decoded()
            archives = []
            statuses = Counter()
            issues = Counter()
            for index, (raw, converted) in enumerate(results, 1):
                archives.append(raw)
                decoded.merge(converted)
                statuses.update(raw["raw_status_counts"])
                issues.update(raw["reader_issue_counts"])
                if progress:
                    progress(
                        f"{split}: {index}/{len(selected)} archives, {decoded.counts['samples']} decoded samples"
                    )
            archives_per_split[split] = archives
            topologies[split] = decoded.topologies
            summaries[split] = {
                "available_archives": len(available),
                "scanned_archives": len(selected),
                "raw_status_records": statuses.total(),
                "raw_status_counts": statuses,
                "reader_issue_counts": issues,
                "raw_inventory_failures": sum(bool(row["raw_inventory_error"]) for row in archives),
                "unaccounted_raw_ordinals": sum(len(row["unaccounted_raw_ordinals"]) for row in archives),
                "duplicate_decoded_ordinals": sum(row["duplicate_decoded_ordinals"] for row in archives),
                "decoded_without_stable_status": sum(
                    len(row["decoded_without_stable_status"]) for row in archives
                ),
                "archives": archives,
                **decoded.summary(),
            }
    return {
        "schema_version": 1,
        "dataset_root": str(dataset_root),
        "delay_histogram": {
            "bin_ratio": _DELAY_BIN_RATIO,
            "bin_definition": "floor(log(delay) / log(bin_ratio))",
            "percentiles": "geometric midpoint of the bin containing the empirical percentile rank",
            "units": "native simulator time units",
        },
        "archive_identity": "SHA-256 of compressed archive bytes",
        "topology_identity": (
            "Directed connectivity among nodes incident to links, ignoring capacities, routes and queue policies. "
            "Labeled identities hash sorted directed link IDs; structural overlap checks exact directed isomorphism."
        ),
        "splits": summaries,
        "cross_split_overlap": _overlap(topologies, archives_per_split),
    }


def _limit_torch_threads() -> None:
    torch.set_num_threads(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("data/raw/all_mixed"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=SPLITS, action="append")
    parser.add_argument("--limit-archives", type=int)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    _limit_torch_threads()
    result = run_census(
        args.dataset_root,
        splits=args.split or SPLITS,
        limit_archives=args.limit_archives,
        workers=args.workers,
        progress=lambda message: print(message, file=sys.stderr, flush=True),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=args.output.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            json.dump(result, output, indent=2, sort_keys=True, allow_nan=False)
            output.write("\n")
            output.close()
            temporary.replace(args.output)
        finally:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
