# Requirements

## Hardware (what this was built on)

- Apple Silicon Mac (M5, 10 CPU cores, 24 GB RAM). Training uses PyTorch's **MPS** GPU backend, with CPU as a fallback.
- About 6 GB of free disk: 1.7 GB dataset zip, 1.6 GB unzipped, plus tensor caches and checkpoints.

## Software

| Need | Version | Why |
|---|---|---|
| Python | 3.12 (3.11–3.13) | everything |
| [uv](https://docs.astral.sh/uv/) | any recent | environment |
| PyTorch | ≥ 2.6 (tested 2.15) | GNN, MPS backend |
| numpy, pandas, networkx, scikit-learn, scipy, matplotlib, pyyaml, pydantic, tqdm | see `pyproject.toml` | data, baselines, statistics, figures, scenario schema |
| fastapi + uvicorn (extra `api`) | ≥ 0.115 | what-if service (M4) |
| pytest, ruff, pillow (extra `dev`) | | tests, lint, demo GIF |
| Docker Desktop | tested 29.x | live lab (M5, M6) |
| Project 4 repo, next to this folder | `../AI network-change assistant with pre-deployment verification` | reuses its Containerlab lab, images and pipeline |

```bash
uv venv --python 3.12 && uv pip install -e ".[dev,api]"
```

## Data

| Dataset | Size | Needed | Get it |
|---|---|---|---|
| RouteNet-Fermi **all mixed** (`dataset-v6-all-mixed`) | 1.68 GB zip | **yes** | `make data` (or `scripts/download_data.sh`) |
| traffic models (`dataset-v6-traffic-models`) | 13.0 GB | no | optional ablation |
| scalability (`dataset-v6-scalability`) | 7.6 GB | no | optional ablation |

The download server labels the zip as `text/html` and doesn't report the file size in `HEAD`
responses, so the script downloads with resume (`curl -C -`) and checks the size against the
expected value.

## Live-lab requirements (M5–M6)

These are added during M5, not needed earlier:
- `tc` (iproute2) inside the lab router image, for link capacity and queue shaping. The project 4 router image is based on FRR's Alpine image; M5 extends it.
- The host image already has Python 3 for the timestamped traffic generator. All containers share the Docker VM's kernel clock, so one-way delay is measurable without clock sync.
- Batfish is **not** needed for this project, only for the M6 integration demo.

## No paid API needed

Nothing in this project calls an LLM API.
