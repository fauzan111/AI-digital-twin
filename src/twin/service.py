"""Compare per-flow delay with local predictors and serve the what-if API."""

import argparse
import hashlib
from collections.abc import Callable, Mapping
from contextlib import asynccontextmanager, closing
from math import isfinite
from pathlib import Path
from threading import Lock
from types import MappingProxyType
from typing import Literal

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict
from torch import Tensor

from twin.baselines import _check_source
from twin.data import SampleTensors, SplitReadReport, iter_split
from twin.learned import fit_learned_baseline
from twin.train import load_checkpoint
from twin.whatif import Operation, Scenario, apply_change, scenario_to_tensors

ModelName = Literal["learned", "route_net_fermi"]
Predictor = Callable[[SampleTensors], Tensor | np.ndarray]


class WhatIfRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    scenario: Scenario
    operation: Operation | None = None
    model: ModelName = "learned"


class ScenarioPredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    scenario: Scenario
    model: ModelName = "learned"


class FlowDelay(BaseModel):
    status: Literal["predicted", "disconnected", "unsupported"]
    route: tuple[str, ...] | None
    mean_delay: float | None


class FlowComparison(BaseModel):
    flow_id: str
    before: FlowDelay
    after: FlowDelay
    delta: float | None


class WhatIfResult(BaseModel):
    model: ModelName
    units: Literal["native"] = "native"
    flows: tuple[FlowComparison, ...]


class FlowPrediction(FlowDelay):
    flow_id: str


class ScenarioPredictionResult(BaseModel):
    model: ModelName
    units: Literal["native"] = "native"
    checkpoint_sha256: str | None = None
    flows: tuple[FlowPrediction, ...]


class ModelUnavailableError(LookupError):
    """The selected model has no predictor configured for this service."""


class PredictionUnavailableError(RuntimeError):
    """The configured predictor failed to produce an aligned result."""


class WhatIfService:
    """Compare a scenario and one change using already loaded predictors."""

    def __init__(self, predictors: Mapping[ModelName, Predictor],
                 checkpoint_sha256: Mapping[ModelName, str] | None = None):
        self.predictors = MappingProxyType(dict(predictors))
        self.checkpoint_sha256 = MappingProxyType(dict(checkpoint_sha256 or {}))
        self._prediction_lock = Lock()

    def compare(self, request: WhatIfRequest) -> WhatIfResult:
        predictor = self.predictors.get(request.model)
        if predictor is None:
            raise ModelUnavailableError(f"Model {request.model!r} is unavailable")

        candidate = apply_change(request.scenario, request.operation)
        before = self._predict(request.scenario, predictor)
        if request.operation is None:
            after = before
        else:
            after = self._predict(candidate.scenario, predictor)
            for flow_id in candidate.disconnected_flow_ids:
                after[flow_id] = FlowDelay(status="disconnected", route=None, mean_delay=None)

        comparisons = []
        for flow in request.scenario.flows:
            previous, current = before[flow.id], after[flow.id]
            delta = (
                current.mean_delay - previous.mean_delay
                if previous.mean_delay is not None and current.mean_delay is not None
                else None
            )
            comparisons.append(FlowComparison(flow_id=flow.id, before=previous, after=current, delta=delta))
        return WhatIfResult(model=request.model, flows=tuple(comparisons))

    def predict_scenario(self, scenario: Scenario, model: ModelName) -> dict[str, FlowDelay]:
        """Predict per-flow delay for one scenario with the selected loaded model."""
        predictor = self.predictors.get(model)
        if predictor is None:
            raise ModelUnavailableError(f"Model {model!r} is unavailable")
        return self._predict(scenario, predictor)

    def _predict(self, scenario: Scenario, predictor: Predictor) -> dict[str, FlowDelay]:
        if not scenario.flows:
            return {}
        inputs = scenario_to_tensors(scenario)
        # The learned predictor temporarily limits process-wide numerical threads.
        try:
            with self._prediction_lock, torch.inference_mode():
                predicted = predictor(inputs.sample)
        except (RuntimeError, ValueError) as error:
            raise PredictionUnavailableError("The predictor could not calculate delays") from error
        if predicted.shape != (len(inputs.flow_ids),):
            raise PredictionUnavailableError("Predictor returned an incompatible number of flow delays")
        if isinstance(predicted, Tensor):
            predicted = predicted.detach().cpu()

        routes = {flow.id: flow.route for flow in scenario.flows}
        results = {}
        for flow_id, delay in zip(inputs.flow_ids, predicted.tolist(), strict=True):
            if isfinite(delay) and delay > 0:
                results[flow_id] = FlowDelay(status="predicted", route=routes[flow_id], mean_delay=delay)
            else:
                results[flow_id] = FlowDelay(status="unsupported", route=routes[flow_id], mean_delay=None)
        return results


def load_local_service(
    dataset_root: str | Path, *, gnn_checkpoint: str | Path | None = None, device: str = "cpu"
) -> WhatIfService:
    """Fit the learned baseline once and optionally load a frozen GNN checkpoint."""
    predictors: dict[ModelName, Predictor] = {}
    checkpoint_hashes: dict[ModelName, str] = {}
    if gnn_checkpoint is not None:
        gnn, _ = load_checkpoint(gnn_checkpoint, device=device)
        predictors["route_net_fermi"] = gnn.requires_grad_(False)
        digest = hashlib.sha256()
        with Path(gnn_checkpoint).open("rb") as checkpoint_file:
            for block in iter(lambda: checkpoint_file.read(1024 * 1024), b""):
                digest.update(block)
        checkpoint_hashes["route_net_fermi"] = digest.hexdigest()

    report = SplitReadReport()
    with closing(iter_split(dataset_root, "train", report=report)) as samples:
        learned = fit_learned_baseline(samples)
    _check_source(report)

    return WhatIfService({"learned": learned.predict, **predictors}, checkpoint_hashes)


def create_app(load_service: Callable[[], WhatIfService]):
    """Create a FastAPI app and initialize its predictors in the app lifespan."""
    from fastapi import FastAPI, HTTPException
    from fastapi.exceptions import RequestValidationError
    from fastapi.responses import JSONResponse

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = load_service()
        yield

    app = FastAPI(lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request, error: RequestValidationError):
        # The original input can contain a nonfinite number rejected by the schema.
        detail = [{key: issue[key] for key in ("loc", "msg", "type")} for issue in error.errors()]
        return JSONResponse(status_code=422, content={"detail": detail})

    @app.post("/what-if")
    def compare(request: WhatIfRequest) -> WhatIfResult:
        service: WhatIfService = app.state.service
        try:
            return service.compare(request)
        except (ModelUnavailableError, PredictionUnavailableError) as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        except ValueError as error:
            detail = [{"loc": ["body"], "msg": str(error), "type": "value_error"}]
            raise HTTPException(status_code=422, detail=detail) from error

    @app.post("/predict")
    def predict(request: ScenarioPredictionRequest) -> ScenarioPredictionResult:
        service: WhatIfService = app.state.service
        try:
            predictions = service.predict_scenario(request.scenario, request.model)
            flows = tuple(
                FlowPrediction(flow_id=flow.id, **predictions[flow.id].model_dump())
                for flow in request.scenario.flows
            )
            return ScenarioPredictionResult(model=request.model,
                                            checkpoint_sha256=service.checkpoint_sha256.get(request.model),
                                            flows=flows)
        except (ModelUnavailableError, PredictionUnavailableError) as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        except ValueError as error:
            detail = [{"loc": ["body"], "msg": str(error), "type": "value_error"}]
            raise HTTPException(status_code=422, detail=detail) from error

    return app


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("data/raw/all_mixed"))
    parser.add_argument("--gnn-checkpoint", type=Path)
    parser.add_argument("--device", default="cpu", help="PyTorch device for the GNN")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    def load() -> WhatIfService:
        torch.set_num_threads(1)
        return load_local_service(args.dataset_root, gnn_checkpoint=args.gnn_checkpoint, device=args.device)

    uvicorn.run(create_app(load), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
