"""Score delay baselines and an optional frozen GNN on the official splits."""

import argparse
import hashlib
import json
import platform
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing, nullcontext
from dataclasses import asdict
from io import BytesIO
from itertools import repeat
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import sklearn
import torch
from third_party.datanetAPI import DatanetAPI
from threadpoolctl import threadpool_limits

from twin.data import SplitReadReport, iter_split
from twin.evaluate import Evaluator
from twin.learned import PATH_FEATURE_NAMES, LearnedBaseline, fit_learned_baseline
from twin.model import RouteNetFermi
from twin.queueing import queueing_delays
from twin.train import load_checkpoint

_MODELS = ("mm1", "md1", "learned")
_GNN_NAME = "route_net_fermi"
_ADVISORIES = {"optional_stream_short", "unstable_record"}
_worker_model: LearnedBaseline | None = None
_worker_gnn: RouteNetFermi | None = None


def _source_archives(root: Path, split: str, limit: int | None) -> dict[str, str]:
    directory = root / split
    reader = DatanetAPI(str(directory))
    paths = sorted(Path(folder, name) for folder, name in reader.get_available_files())
    if not paths:
        raise FileNotFoundError(f"No source archives found under {directory}")
    fingerprints = {}
    for path in paths[:limit]:
        with path.open("rb") as source:
            fingerprints[path.relative_to(directory).as_posix()] = hashlib.file_digest(
                source, "sha256"
            ).hexdigest()
    return fingerprints


def _check_source(report: SplitReadReport) -> None:
    failures = [issue for issue in report.issues if issue.kind not in _ADVISORIES]
    if not report.exhausted:
        raise RuntimeError("The selected source archives were not fully read")
    if failures:
        raise RuntimeError(f"{len(failures)} source failure(s). First issue: {failures[0]}")


def _load_frozen_gnn(checkpoint: bytes) -> tuple[RouteNetFermi, dict]:
    model, metadata = load_checkpoint(BytesIO(checkpoint))
    return model.requires_grad_(False), metadata


def _initialize_worker(model: LearnedBaseline, checkpoint: bytes | None = None) -> None:
    global _worker_model, _worker_gnn
    torch.set_num_threads(1)
    _worker_model = model
    _worker_gnn = _load_frozen_gnn(checkpoint)[0] if checkpoint is not None else None


def _evaluate_in_worker(root: Path, split: str, archive: str) -> tuple[Evaluator, SplitReadReport]:
    if _worker_model is None:
        raise RuntimeError("Evaluation worker has no fitted baseline")
    return _evaluate_archive(root, split, archive, _worker_model, _worker_gnn)


def _evaluate_archive(
    root: Path, split: str, archive: str, model: LearnedBaseline, gnn: RouteNetFermi | None = None
) -> tuple[Evaluator, SplitReadReport]:
    evaluator = Evaluator(_MODELS if gnn is None else (*_MODELS, _GNN_NAME))
    report = SplitReadReport()
    with (
        threadpool_limits(limits=1),
        closing(iter_split(root, split, report=report, archives=[archive])) as samples,
    ):
        for sample in samples:
            predictions = queueing_delays(sample)
            predictions["learned"] = model.predict(sample)
            if gnn is not None:
                with torch.inference_mode():
                    delay = gnn(sample)
                if not torch.all(torch.isfinite(delay) & (delay > 0)):
                    raise FloatingPointError(
                        f"Invalid frozen GNN predictions for {sample.provenance.sample_id}"
                    )
                predictions[_GNN_NAME] = delay
            evaluator.update(sample, predictions)
    _check_source(report)
    return evaluator, report


def _progress(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _verify_checkpoint_sources(root: Path, metadata: dict, source: dict, archive_limit: int | None) -> None:
    checkpoint_sources = metadata.get("source_archives_sha256")
    checkpoint_limit = metadata.get("archive_limit_per_split")
    if not isinstance(checkpoint_sources, dict) or checkpoint_sources.keys() != {"train", "validation"}:
        raise ValueError("Checkpoint must identify its training and validation archives")
    if checkpoint_limit is not None and (type(checkpoint_limit) is not int or checkpoint_limit < 1):
        raise ValueError("Invalid checkpoint archive limit")
    for split in ("train", "validation"):
        expected = (
            source[split]
            if split in source and checkpoint_limit == archive_limit
            else _source_archives(root, split, checkpoint_limit)
        )
        if checkpoint_sources[split] != expected:
            raise ValueError(f"Checkpoint {split} archive hashes do not match the current dataset")
    selected_test = set(source["test"].values())
    fitting_archives = (
        set(checkpoint_sources["train"].values())
        | set(checkpoint_sources["validation"].values())
        | set(source["train"].values())
    )
    if selected_test & fitting_archives:
        raise ValueError("Selected test archive content overlaps fitting or checkpoint-selection archives")


def run_baselines(
    dataset_root: Path,
    *,
    workers: int = 1,
    archive_limit: int | None = None,
    checkpoint: Path | None = None,
    include_validation: bool = False,
) -> dict:
    """Fit the fixed baseline on train and compare the requested predictors."""
    if workers < 1 or (archive_limit is not None and archive_limit < 1):
        raise ValueError("Worker count and archive limit must be positive")
    root = dataset_root.resolve()
    scored_splits = ("validation", "test") if checkpoint is None or include_validation else ("test",)
    source = {split: _source_archives(root, split, archive_limit) for split in ("train", *scored_splits)}
    checkpoint_bytes = checkpoint_info = gnn = None
    if checkpoint is not None:
        checkpoint = checkpoint.resolve()
        checkpoint_bytes = checkpoint.read_bytes()
        gnn, metadata = _load_frozen_gnn(checkpoint_bytes)
        _verify_checkpoint_sources(root, metadata, source, archive_limit)
        checkpoint_info = {
            "path": str(checkpoint),
            "sha256": hashlib.sha256(checkpoint_bytes).hexdigest(),
            "evaluation_device": "cpu",
            "workers": workers,
            "torch_threads_per_worker": 1,
            **{
                field: metadata[field]
                for field in (
                    "model_name",
                    "schema_version",
                    "config",
                    "archive_limit_per_split",
                    "source_archives_sha256",
                    "selected_epoch",
                    "selected_validation_mape_percent",
                    "selection_metric",
                )
            },
        }
        _progress(f"checkpoint: {checkpoint.name}, frozen epoch {metadata['selected_epoch']}")
    _progress(f"train: fitting from {len(source['train'])} archives")
    train_report = SplitReadReport()
    torch.set_num_threads(1)
    with (
        threadpool_limits(limits=1),
        closing(iter_split(root, "train", report=train_report, archives=source["train"])) as samples,
    ):
        model = fit_learned_baseline(samples)
    _check_source(train_report)
    _progress(f"train: read {train_report.yielded_samples} samples and froze the model")

    evaluations = {}
    pool = (
        ProcessPoolExecutor(workers, initializer=_initialize_worker, initargs=(model, checkpoint_bytes))
        if workers > 1
        else nullcontext()
    )
    with pool as executor:
        for split in scored_splits:
            archives = source[split]
            _progress(f"{split}: scoring {len(archives)} archives")
            evaluator = Evaluator(_MODELS if gnn is None else (*_MODELS, _GNN_NAME))
            issues = []
            archive_coverage = {}
            sample_count = 0
            arguments = repeat(root), repeat(split), archives
            results = (
                executor.map(_evaluate_in_worker, *arguments)
                if executor is not None
                else map(_evaluate_archive, *arguments, repeat(model), repeat(gnn))
            )
            for index, (archive, (partial, report)) in enumerate(zip(archives, results, strict=True), 1):
                evaluator.merge(partial)
                issues.extend(asdict(issue) for issue in report.issues)
                sample_count += report.yielded_samples
                if gnn is not None:
                    archive_coverage[archive] = {
                        "samples": report.yielded_samples,
                        "source_issues": len(report.issues),
                    }
                _progress(f"{split}: {index}/{len(archives)} archives, {sample_count} samples")
            evaluations[split] = {
                "samples": sample_count,
                "source_issues": issues,
                "evaluation": evaluator.summary(),
            }
            if gnn is not None:
                evaluations[split]["archive_coverage"] = archive_coverage

    result = {
        "schema_version": 1,
        "dataset_root": str(root),
        "archive_limit_per_split": archive_limit,
        "source_archives_sha256": source,
        "runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "torch": str(torch.__version__),
        },
        "training": {
            "samples": train_report.yielded_samples,
            "fit_labels": model.training_label_count,
            "source_issues": [asdict(issue) for issue in train_report.issues],
            "learned_config": asdict(model.config),
            "learned_features": PATH_FEATURE_NAMES,
        },
        "splits": evaluations,
    }
    if checkpoint_info is not None:
        result["checkpoint"] = checkpoint_info
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("data/raw/all_mixed"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit-archives", type=int, help="Limit each split for a smoke run")
    parser.add_argument("--checkpoint", type=Path, help="Add an existing frozen RouteNet-Fermi checkpoint")
    parser.add_argument(
        "--include-validation", action="store_true", help="Score validation in checkpoint mode"
    )
    args = parser.parse_args()
    if args.checkpoint is not None and args.output.resolve() == args.checkpoint.resolve():
        parser.error("--output and --checkpoint must be different files")
    result = run_baselines(
        args.dataset_root,
        workers=args.workers,
        archive_limit=args.limit_archives,
        checkpoint=args.checkpoint,
        include_validation=args.include_validation,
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
