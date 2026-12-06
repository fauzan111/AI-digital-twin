"""Train and select a RouteNet-Fermi checkpoint using the train and validation splits."""

import argparse
import json
import platform
import sys
from collections.abc import Callable, Iterator
from contextlib import closing
from copy import deepcopy
from dataclasses import asdict, dataclass
from hashlib import file_digest
from itertools import islice
from math import isfinite
from os import fsync
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import torch
from third_party.datanetAPI import DatanetAPI
from torch import Tensor
from torch.nn import functional as F

from twin.batch import collate_samples
from twin.data import SampleTensors, SplitReadReport, iter_split
from twin.evaluate import Evaluator
from twin.model import RouteNetFermi, prepare_model_inputs

CHECKPOINT_VERSION = 1
_MODEL_NAME = "route_net_fermi"
_ADVISORIES = {"unstable_record", "optional_stream_short"}


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 20261126
    device: str = "auto"
    epochs: int = 1
    batch_size: int = 8
    hidden_dim: int = 32
    rounds: int = 8
    learning_rate: float = 1e-3
    huber_beta: float = 0.25
    min_delay: float = 1e-12
    cpu_threads: int = 2

    def __post_init__(self) -> None:
        if self.device not in {"auto", "cpu", "mps"}:
            raise ValueError("device must be auto, cpu, or mps")
        if min(self.epochs, self.batch_size, self.hidden_dim, self.rounds, self.cpu_threads) < 1:
            raise ValueError("Epochs, batch size, hidden dimension, rounds and CPU threads must be positive")
        if not isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not isfinite(self.huber_beta) or self.huber_beta <= 0:
            raise ValueError("huber_beta must be finite and positive")
        if not isfinite(self.min_delay) or self.min_delay < 0:
            raise ValueError("min_delay must be finite and nonnegative")


def _archives(root: Path, split: str, limit: int | None) -> dict[str, str]:
    split_root = root / split
    reader = DatanetAPI(str(split_root))
    paths = sorted(Path(directory, archive) for directory, archive in reader.get_available_files())
    if not paths:
        raise FileNotFoundError(f"No source archives found under {split_root}")
    selected = {}
    for path in paths[:limit]:
        with path.open("rb") as source:
            selected[path.relative_to(split_root).as_posix()] = file_digest(source, "sha256").hexdigest()
    return selected


def _check_source(report: SplitReadReport, split: str) -> None:
    if not report.exhausted:
        raise RuntimeError(f"The {split} source stream did not finish")
    for issue in report.issues:
        if issue.kind not in _ADVISORIES:
            raise RuntimeError(f"{split} source failure: {issue}")


def _checked_sample(sample: SampleTensors, split: str) -> SampleTensors:
    if sample.provenance.split != split:
        raise ValueError(f"Expected only {split} samples, received {sample.provenance.sample_id}")
    return sample


def _probe_mps(model: RouteNetFermi, sample: SampleTensors) -> None:
    probe = deepcopy(model).to("mps")
    predictions = probe(prepare_model_inputs(sample))
    if not bool(torch.all(torch.isfinite(predictions) & (predictions > 0)).item()):
        raise RuntimeError("Model probe produced invalid delays")
    predictions.log().mean().backward()
    gradients = [parameter.grad for parameter in probe.parameters() if parameter.grad is not None]
    if not gradients or any(not bool(gradient.isfinite().all().item()) for gradient in gradients):
        raise RuntimeError("Model probe did not produce finite gradients")
    torch.mps.synchronize()


def _choose_device(
    model: RouteNetFermi, requested: str, root: Path, train_archives: dict[str, str]
) -> tuple[torch.device, dict]:
    status = {
        "requested": requested,
        "mps_built": torch.backends.mps.is_built(),
        "mps_available": torch.backends.mps.is_available(),
        "mps_probe": "not_requested",
        "fallback_reason": None,
    }
    if requested == "cpu":
        return torch.device("cpu"), status
    if not status["mps_available"]:
        status["mps_probe"] = "unavailable"
        reason = "MPS is unavailable in this PyTorch session"
    else:
        report = SplitReadReport()
        with closing(iter_split(root, "train", report=report, archives=train_archives)) as samples:
            example = next((_checked_sample(sample, "train") for sample in samples if sample.flow_ids), None)
        if example is None:
            raise ValueError("MPS probing requires a training graph with active flows")
        try:
            _probe_mps(model, example)
        except (RuntimeError, NotImplementedError) as error:
            status["mps_probe"] = "failed"
            reason = f"MPS forward/backward probe failed: {error}"
        else:
            status["mps_probe"] = "passed"
            return torch.device("mps"), status
    if requested == "mps":
        raise RuntimeError(reason)
    status["fallback_reason"] = reason
    return torch.device("cpu"), status


def _eligible_indices(labels: Tensor, mask: Tensor, minimum: float) -> Tensor:
    precise_labels = labels.to(dtype=torch.float64)
    return (mask & torch.isfinite(precise_labels) & (precise_labels > minimum)).nonzero(as_tuple=True)[0]


def _loss(predictions: Tensor, labels: Tensor, indices: Tensor, device: torch.device, beta: float) -> Tensor:
    selected = predictions.index_select(0, indices.to(device))
    return F.smooth_l1_loss(selected.log(), labels.index_select(0, indices).to(device).log(), beta=beta)


def _fit_epoch(
    model: RouteNetFermi,
    optimizer: torch.optim.Optimizer,
    samples: Iterator[SampleTensors],
    device: torch.device,
    config: TrainConfig,
    progress: Callable[[str], None] | None,
) -> dict:
    model.train()
    samples_seen = labels_used = steps = 0
    weighted_loss = 0.0
    while samples_batch := list(islice(samples, config.batch_size)):
        batch = collate_samples([_checked_sample(sample, "train") for sample in samples_batch])
        samples_seen += len(samples_batch)
        indices = _eligible_indices(batch.mean_delay, batch.delay_mask, config.min_delay)
        if not len(indices):
            continue
        optimizer.zero_grad(set_to_none=True)
        predictions = model(prepare_model_inputs(batch))
        loss = _loss(predictions, batch.mean_delay, indices, device, config.huber_beta)
        loss_value = float(loss.detach().item())
        if not isfinite(loss_value):
            raise FloatingPointError(f"Nonfinite training loss in batch ending at sample {samples_seen}")
        loss.backward()
        optimizer.step()
        labels_used += len(indices)
        weighted_loss += loss_value * len(indices)
        steps += 1
        if progress and steps % 100 == 0:
            progress(f"  train: {samples_seen} samples, {steps} optimizer steps")
    if not labels_used:
        raise ValueError("No eligible delay labels in the selected training split")
    return {
        "samples": samples_seen,
        "fitted_flows": labels_used,
        "optimizer_steps": steps,
        "mean_log_delay_huber": weighted_loss / labels_used,
    }


def _validate_epoch(
    model: RouteNetFermi,
    samples: Iterator[SampleTensors],
    config: TrainConfig,
) -> tuple[dict, float]:
    model.eval()
    evaluator = Evaluator((_MODEL_NAME,), min_delay=config.min_delay)
    with torch.inference_mode():
        for sample in samples:
            _checked_sample(sample, "validation")
            predictions = model(prepare_model_inputs(sample)).cpu()
            if not torch.all(torch.isfinite(predictions) & (predictions > 0)):
                raise FloatingPointError(f"Invalid validation predictions for {sample.provenance.sample_id}")
            evaluator.update(sample, {_MODEL_NAME: predictions})
    metrics = evaluator.summary()
    score = metrics["overall"]["models"][_MODEL_NAME]["own"]["per_flow"]["mape_percent"]
    if score is None or not isfinite(score):
        raise ValueError("No finite validation MAPE for the selected validation split")
    return metrics, score


def _atomic_checkpoint(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("wb", dir=path.parent, prefix=f".{path.name}-", delete=False) as file:
        temporary = Path(file.name)
        try:
            torch.save(payload, file)
            file.flush()
            fsync(file.fileno())
            file.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def train_route_net(
    dataset_root: str | Path,
    checkpoint: str | Path,
    *,
    config: TrainConfig = TrainConfig(),
    archive_limit: int | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict:
    """Train on sorted raw training archives, then select the best validation epoch."""
    if archive_limit is not None and archive_limit < 1:
        raise ValueError("archive_limit must be positive")
    root = Path(dataset_root).resolve()
    source = {split: _archives(root, split, archive_limit) for split in ("train", "validation")}
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(config.seed)
        model = RouteNetFermi(hidden_dim=config.hidden_dim, rounds=config.rounds)

    original_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(config.cpu_threads)
        device, device_status = _choose_device(model, config.device, root, source["train"])
        device_status["selected"] = str(device)
        if progress:
            progress(
                f"device: {device}"
                + (f" ({device_status['fallback_reason']})" if device_status["fallback_reason"] else "")
            )
        model.to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
        history = []
        best_score = float("inf")
        best_epoch = None
        best_state = None
        start = perf_counter()
        for epoch in range(1, config.epochs + 1):
            if progress:
                progress(f"epoch {epoch}/{config.epochs}: training")
            train_report = SplitReadReport()
            train_start = perf_counter()
            with closing(iter_split(root, "train", report=train_report, archives=source["train"])) as samples:
                training = _fit_epoch(model, optimizer, samples, device, config, progress)
            _check_source(train_report, "train")
            training["seconds"] = perf_counter() - train_start
            training["source_issues"] = [asdict(issue) for issue in train_report.issues]

            if progress:
                progress(f"epoch {epoch}/{config.epochs}: validation")
            validation_report = SplitReadReport()
            validation_start = perf_counter()
            with closing(
                iter_split(root, "validation", report=validation_report, archives=source["validation"])
            ) as samples:
                metrics, score = _validate_epoch(model, samples, config)
            _check_source(validation_report, "validation")
            validation = {
                "samples": validation_report.yielded_samples,
                "seconds": perf_counter() - validation_start,
                "source_issues": [asdict(issue) for issue in validation_report.issues],
                "evaluation": metrics,
            }
            history.append({"epoch": epoch, "training": training, "validation": validation})
            if score < best_score:
                best_score = score
                best_epoch = epoch
                best_state = {
                    name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()
                }
            if progress:
                progress(
                    f"epoch {epoch}: {training['fitted_flows']} fitted flows, "
                    f"log Huber {training['mean_log_delay_huber']:.6f}, validation MAPE {score:.4f}%"
                )
    finally:
        torch.set_num_threads(original_threads)

    summary = {
        "schema_version": CHECKPOINT_VERSION,
        "model_name": _MODEL_NAME,
        "config": asdict(config),
        "device": device_status,
        "runtime": {"python": platform.python_version(), "torch": str(torch.__version__)},
        "dataset_root": str(root),
        "archive_limit_per_split": archive_limit,
        "source_archives_sha256": source,
        "training_order": "sorted split-relative archive path, then raw record ordinal",
        "selection_metric": "validation per-flow MAPE percent (ties select earliest epoch)",
        "selected_epoch": best_epoch,
        "selected_validation_mape_percent": best_score,
        "train_and_validation_seconds": perf_counter() - start,
        "epochs": history,
    }
    output = Path(checkpoint)
    _atomic_checkpoint(output, {"metadata": summary, "state_dict": best_state})
    return summary


def load_checkpoint(path: str | Path, *, device: str | torch.device = "cpu") -> tuple[RouteNetFermi, dict]:
    """Load an inference model and run metadata using restricted PyTorch loading."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or set(payload) != {"metadata", "state_dict"}:
        raise ValueError("Invalid RouteNet-Fermi checkpoint")
    metadata = payload["metadata"]
    if (
        not isinstance(metadata, dict)
        or metadata.get("schema_version") != CHECKPOINT_VERSION
        or metadata.get("model_name") != _MODEL_NAME
    ):
        raise ValueError("Unsupported RouteNet-Fermi checkpoint schema")
    config = TrainConfig(**metadata["config"])
    with torch.random.fork_rng(devices=[]):
        model = RouteNetFermi(hidden_dim=config.hidden_dim, rounds=config.rounds)
    model.load_state_dict(payload["state_dict"], strict=True)
    return model.to(device).eval(), metadata


def main() -> None:
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("data/raw/all_mixed"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--limit-archives", type=int, help="Limit both splits for a smoke run")
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default=defaults.device)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--hidden-dim", type=int, default=defaults.hidden_dim)
    parser.add_argument("--rounds", type=int, default=defaults.rounds)
    parser.add_argument("--learning-rate", type=float, default=defaults.learning_rate)
    parser.add_argument("--huber-beta", type=float, default=defaults.huber_beta)
    parser.add_argument("--min-delay", type=float, default=defaults.min_delay)
    parser.add_argument("--cpu-threads", type=int, default=defaults.cpu_threads)
    args = parser.parse_args()
    if args.report is not None and args.report.resolve() == args.checkpoint.resolve():
        parser.error("--report and --checkpoint must be different files")
    config = TrainConfig(**{name: getattr(args, name) for name in asdict(defaults)})
    summary = train_route_net(
        args.dataset_root,
        args.checkpoint,
        config=config,
        archive_limit=args.limit_archives,
        progress=lambda message: print(message, file=sys.stderr, flush=True),
    )
    formatted = json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(formatted, encoding="utf-8")
    else:
        print(formatted, end="")


if __name__ == "__main__":
    main()
