# MobiShift

[![CI](https://github.com/dharal-naik2010/MobiShift/actions/workflows/ci.yml/badge.svg)](https://github.com/dharal-naik2010/MobiShift/actions/workflows/ci.yml)

**AI-Based Mobility-Aware Handover Prediction and Optimization in Cellular Networks**
Wireless Mobile Communication course project.

MobiShift predicts, per user, whether a handover is coming in the next second and to which
cell, then adapts the handover margin (Hys) and Time-to-Trigger (TTT) to the user's speed.
It is evaluated in a 3GPP-based cellular simulator against the best fixed A3 setting, and the
predictor is validated on real 5G driving traces (Raca et al., MMSys 2020).

The phase-by-phase plan, owners and dates are in [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md).

## Setup (macOS)

```bash
git clone https://github.com/dharal-naik2010/MobiShift.git && cd MobiShift
brew install libomp                      # needed by XGBoost on macOS
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q            # all sanity tests should pass
```

**Real 5G dataset** (not in git; about 103k rows of driving traces):

```bash
mkdir -p data/raw/raca5g && cd data/raw/raca5g
curl -L -o 5Gdataset.zip https://github.com/uccmisl/5Gdataset/archive/refs/heads/master.zip
unzip -q 5Gdataset.zip && cd 5Gdataset-master && unzip -q 5G-production-dataset.zip -x "__MACOSX/*"
```

## Dashboard (for evaluators)

```bash
.venv/bin/streamlit run demo/app.py        # opens http://localhost:8501 in the browser
```

Six pages: **Overview** (headline result), **Live simulation** (baseline A3 vs MobiShift on the same
1–240 users, animated cell map plus one user's signal, handovers and predicted probability; either an
*automated scenario* from a mobility model or a *manual setup* where you choose the speed, the distance
each user travels and the baseline's Hys/TTT, including the four Review 1 settings), **Results**
(all six schemes, interactive charts), **Prediction models**, **Parameter sweep** and **Real 5G traces**.
It reads `results/` and the trained models, so run the pipeline below first (or at least the
model training, `controller.tune` and `controller.experiment` steps).

**Deploy** (Streamlit Community Cloud): at share.streamlit.io create an app from this repo with main file
`demo/app.py` and Python 3.12 (Advanced settings). It installs `demo/requirements.txt` (CPU-only PyTorch)
and `packages.txt`; the trained models it needs are committed under `models/saved/`.

## Run

```bash
.venv/bin/python -m sim.run --mobility highway --hys 3 --ttt 320   # one scenario, prints KPIs
.venv/bin/python -m sim.run --speed 120 --hys 3 --ttt 320          # fixed speed (prototype model)
.venv/bin/python -m sim.run --reproduce-prototype                  # the Review 1 feasibility result
.venv/bin/python -m sim.sweep                                      # A3 parameter sweep -> results/
.venv/bin/python -m features.build_dataset                         # simulated dataset -> data/generated/
.venv/bin/python -m features.real_traces                           # real 5G traces -> data/real/
.venv/bin/python -m models.train_classic --data sim                # model ladder -> models/saved/, results/
.venv/bin/python -m models.train_classic --data real
.venv/bin/python -m models.train_gru --data sim                    # GRU (needs train_classic first)
.venv/bin/python -m models.train_gru --data real
.venv/bin/python -m controller.tune                                # controller settings on validation seeds
.venv/bin/python -m controller.experiment                          # final comparison on test seeds -> results/
```

Final results (test seeds 300–304): [results/experiment_summary.md](results/experiment_summary.md);
details and findings per phase in [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md).

Mobility types: `pedestrian` (random waypoint, 3–6 km/h), `vehicular` (Manhattan grid,
20–60 km/h), `highway` (Gauss-Markov, 80–120 km/h).

## Layout

| Path | What |
|---|---|
| `sim/` | Simulator: `config.py` (all parameters), `channel.py` (layout, path loss, shadowing, SINR), `mobility.py` (3 models), `handover.py` (A3, RLF types, ping-pong), `kpi.py` (incl. throughput), `logger.py` (per-step log), `run.py`, `sweep.py` |
| `features/` | Data contract (`schema.py`), labels and splits (`common.py`), simulated (`build_dataset.py`) and real (`real_traces.py`) dataset builders |
| `models/` | Model ladder: `train_classic.py` (rule, LR, RF, XGBoost), `train_gru.py` (GRU); `predictor.py` loads models for the controller |
| `controller/` | Time-stepped engine (`engine.py`), policies and schemes (`mobishift.py`), tuning (`tune.py`), final experiment (`experiment.py`) |
| `demo/` | Streamlit dashboard: `app.py` (entry), `pages.py`, `viz.py` (Plotly figures), `live.py` (live runs) |
| `results/` | Sweep heatmaps, model and experiment tables, charts (`fig_*.png`), chosen settings |
| `tests/` | Sanity tests |
| `review1/` | Review 1 deck, its build script and figures |
| `sim/prototype.py` | Original Review 1 prototype, kept for reference |

## Team

Sania Tanweer · Javin Trivedi · Dharal Naik · Anish Sharan

## Run with Docker

No Python setup needed, only Docker:

~~~bash
docker build -t mobishift:dev .
docker run -d --name mobishift -p 8501:8501 mobishift:dev
# open http://localhost:8501 (health check: curl localhost:8501/_stcore/health)
~~~

The image uses Python 3.12, CPU-only PyTorch and `demo/requirements.txt`, runs as a non-root user,
and has a health check on Streamlit's `/_stcore/health` endpoint.

## Run on Kubernetes (local, kind)

~~~bash
kind create cluster --config k8s/kind-config.yaml        # 1 control plane + 2 workers
docker build -t mobishift:v1 . && kind load docker-image mobishift:v1 --name mobishift
helm upgrade --install metrics-server metrics-server/metrics-server -n kube-system --set 'args={--kubelet-insecure-tls}'
kubectl apply -f k8s/app/                                # namespace, deployment, service, HPA
# open http://localhost:8080
~~~

The Deployment runs 2–4 replicas (HPA on CPU) with startup/readiness/liveness probes on
`/_stcore/health`, resource requests/limits, a non-root security context and zero-downtime rolling updates.

## Monitoring (Prometheus + Grafana on the kind cluster)

~~~bash
helm upgrade --install monitoring prometheus-community/kube-prometheus-stack -n monitoring --create-namespace \
  --set grafana.adminPassword='<choose-one>' --set alertmanager.enabled=false
kubectl apply -f k8s/monitoring/mobishift-alerts.yaml     # CPU saturation, replicas unavailable, restart loops
kubectl -n monitoring port-forward svc/monitoring-grafana 3000:80                       # dashboards
kubectl -n monitoring port-forward svc/monitoring-kube-prometheus-prometheus 9090:9090  # PromQL, alerts
~~~

## Jenkins (self-hosted CI, mirrors GitHub Actions)

~~~bash
docker build -t mobishift-jenkins:lts ci/jenkins          # Jenkins LTS + docker-cli + pipeline plugins
docker run -d --name jenkins -u root -p 8090:8080 \
  -v jenkins_home:/var/jenkins_home -v /var/run/docker.sock:/var/run/docker.sock mobishift-jenkins:lts
# http://localhost:8090 → Pipeline job from SCM (this repo, Script Path: Jenkinsfile)
~~~

`Jenkinsfile` stages: Lint (ruff) → Test (pytest, JUnit report) → Build image → Smoke test, run in
`python:3.12-slim` Docker agents and triggered by SCM polling. GitHub Actions remains the production CI/CD.
The docker.sock mount is for local practice only; production Jenkins uses separate agents.
