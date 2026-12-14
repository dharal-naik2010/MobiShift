# MobiShift

[![Live demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://mobishift-ai.streamlit.app)
[![CI](https://github.com/dharal-naik2010/MobiShift/actions/workflows/ci.yml/badge.svg)](https://github.com/dharal-naik2010/MobiShift/actions/workflows/ci.yml)

**Live demo:**

- **Streamlit Community Cloud** (always available): [mobishift-ai.streamlit.app](https://mobishift-ai.streamlit.app).
  If the app is asleep, click "Yes, get this app back up" and wait about a minute.
- **AWS EC2** (deployed automatically by the CI/CD pipeline): [http://3.105.0.33](http://3.105.0.33).
  The server is started on demand for demos, so this link works only while it is running (see [DevOps](#devops)).

**AI-Based Mobility-Aware Handover Prediction and Optimization in Cellular Networks**

MobiShift predicts, per user, whether a handover is coming in the next second and to which
cell, then adapts the handover margin (Hys) and Time-to-Trigger (TTT) to the user's speed.
It is evaluated in a 3GPP-based cellular simulator against the best fixed A3 setting, and the
predictor is validated on real 5G driving traces (Raca et al., MMSys 2020).

The project ships with a full DevOps pipeline: Docker, GitHub Actions CI/CD, deployment to AWS
provisioned with Terraform, Kubernetes with autoscaling, Prometheus/Grafana monitoring and a Jenkins mirror.

**Contents:** [Results](#results) · [Quick start (Docker)](#quick-start-docker) ·
[Local setup](#local-setup-macos) · [Dashboard](#dashboard) · [Reproduce the pipeline](#reproduce-the-pipeline) ·
[Project layout](#project-layout) · [DevOps](#devops) · [Team](#team)

## Results

Final comparison on unseen test seeds 300–304 (15 runs per scheme), against the best fixed A3 setting:

| Scheme | Cost (lower is better) | RLF/min | Ping-pong <1 s/min | Wins vs baseline |
|---|---|---|---|---|
| Baseline A3 (best fixed) | 0.973 | 0.340 | 0.216 | – |
| **MobiShift (XGBoost)** | **0.771 (−20.8 %)** | **0.277** | **0.066** | **15/15** |
| MobiShift (GRU) | 0.778 (−20.0 %) | 0.261 | 0.068 | 14/15 |

All six schemes and every KPI: [results/experiment_summary.md](results/experiment_summary.md).
Per-phase details and findings: [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md).

## Quick start (Docker)

No Python setup needed, only Docker:

~~~bash
docker build -t mobishift:dev .
docker run -d --name mobishift -p 8501:8501 mobishift:dev
# open http://localhost:8501 (health check: curl localhost:8501/_stcore/health)
~~~

The image uses Python 3.12, CPU-only PyTorch and `demo/requirements.txt`, runs as a non-root user,
and has a health check on Streamlit's `/_stcore/health` endpoint.

## Local setup (macOS)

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

## Dashboard

```bash
.venv/bin/streamlit run demo/app.py        # opens http://localhost:8501 in the browser
```

Six pages:

- **Overview**: the headline result.
- **Live simulation**: baseline A3 vs MobiShift on the same 1–240 users, with an animated cell map plus one
  user's signal, handovers and predicted probability. Choose an *automated scenario* from a mobility model, or
  a *manual setup* (speed, distance travelled, the baseline's Hys/TTT, including the four Review 1 settings).
- **Results**: all six schemes, interactive charts.
- **Prediction models**, **Parameter sweep** and **Real 5G traces**.

The dashboard reads `results/` and the trained models in `models/saved/` (committed), so it works out of the box.
To regenerate them, run the pipeline below (at least model training, `controller.tune` and `controller.experiment`).

**Streamlit Community Cloud:** at share.streamlit.io create an app from this repo with main file
`demo/app.py` and Python 3.12 (Advanced settings). It installs `demo/requirements.txt` (CPU-only PyTorch)
and `packages.txt`.

## Reproduce the pipeline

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

Mobility types: `pedestrian` (random waypoint, 3–6 km/h), `vehicular` (Manhattan grid,
20–60 km/h), `highway` (Gauss-Markov, 80–120 km/h).

## Project layout

| Path | What |
|---|---|
| `sim/` | Simulator: `config.py` (all parameters), `channel.py` (layout, path loss, shadowing, SINR), `mobility.py` (3 models), `handover.py` (A3, RLF types, ping-pong), `kpi.py` (incl. throughput), `logger.py` (per-step log), `run.py`, `sweep.py` |
| `features/` | Data contract (`schema.py`), labels and splits (`common.py`), simulated (`build_dataset.py`) and real (`real_traces.py`) dataset builders |
| `models/` | Model ladder: `train_classic.py` (rule, LR, RF, XGBoost), `train_gru.py` (GRU); `predictor.py` loads models for the controller |
| `controller/` | Time-stepped engine (`engine.py`), policies and schemes (`mobishift.py`), tuning (`tune.py`), final experiment (`experiment.py`) |
| `demo/` | Streamlit dashboard: `app.py` (entry), `pages.py`, `viz.py` (Plotly figures), `live.py` (live runs) |
| `results/` | Sweep heatmaps, model and experiment tables, charts (`fig_*.png`), chosen settings |
| `tests/` | Sanity tests |
| `docs/` | Implementation plan and per-phase findings |
| `review1/` | Review 1 deck, its build script and figures; `sim/prototype.py` is the original prototype |
| `Dockerfile`, `.dockerignore` | Container image for the dashboard |
| `.github/` | CI/CD workflow (`workflows/ci.yml`) and Dependabot config |
| `deploy/` | `deploy.sh`: health-gated deployment with rollback |
| `infra/terraform/` | AWS infrastructure as code (EC2, security group, Elastic IP) |
| `k8s/` | Kubernetes manifests (kind cluster, app, HPA) and Prometheus alert rules |
| `ci/jenkins/`, `Jenkinsfile` | Self-hosted Jenkins controller image and pipeline |

## DevOps

```
PR ──► GitHub Actions: lint (ruff) · tests (pytest) · Docker build + smoke test · Terraform validate · kubeconform
merge to main ──► image pushed to GHCR (sha-<commit>, latest) ──► SSH deploy to AWS EC2 (nginx, health check, rollback)
Kubernetes (kind): 2–4 replicas, probes, rolling updates, HPA ──► Prometheus + Grafana, alert rules
Jenkins: the same lint → test → build → smoke-test pipeline, self-hosted
```

### CI/CD (GitHub Actions)

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs on every pull request and push to `main`:

- **Lint** (ruff) and **Tests** (pytest, Python 3.12, CPU-only PyTorch) in parallel.
- **Docker**: build with the GitHub Actions layer cache, then a smoke test that waits for the container's health endpoint.
- **Terraform** (`fmt -check`, `validate`) and **Kubernetes** (kubeconform) validation.
- On `main` only: push `ghcr.io/dharal-naik2010/mobishift:sha-<commit>` and `:latest`, then **deploy**.

`main` is protected: changes go through pull requests, and all checks above are required to merge.
Dependabot keeps GitHub Actions and the Terraform provider up to date.

### Deployment to AWS (Terraform)

[`infra/terraform/`](infra/terraform) provisions an Ubuntu 24.04 EC2 instance (t3.small) with a security
group (HTTP 80, SSH 22), an Elastic IP, IMDSv2 and a cloud-init script that installs Docker and nginx
(reverse proxy with WebSocket support for Streamlit).

~~~bash
cd infra/terraform
terraform init && terraform plan -out tfplan && terraform apply tfplan
terraform output url
~~~

On every merge, the deploy job runs [`deploy/deploy.sh`](deploy/deploy.sh) on the server over SSH. It pulls the
image built for that commit, swaps the container, waits for the health check, and rolls back to the
previous image if the new one does not become healthy. Secrets: `EC2_SSH_KEY`, `EC2_HOST`.

### Kubernetes (local, kind)

~~~bash
kind create cluster --config k8s/kind-config.yaml        # 1 control plane + 2 workers
docker build -t mobishift:v1 . && kind load docker-image mobishift:v1 --name mobishift
helm upgrade --install metrics-server metrics-server/metrics-server -n kube-system --set 'args={--kubelet-insecure-tls}'
kubectl apply -f k8s/app/                                # namespace, deployment, service, HPA
# open http://localhost:8080
~~~

The Deployment runs 2–4 replicas (HPA on CPU) with startup/readiness/liveness probes on
`/_stcore/health`, resource requests/limits, a non-root security context, session affinity and
zero-downtime rolling updates.

### Monitoring (Prometheus + Grafana)

~~~bash
helm upgrade --install monitoring prometheus-community/kube-prometheus-stack -n monitoring --create-namespace \
  --set grafana.adminPassword='<choose-one>' --set alertmanager.enabled=false
kubectl apply -f k8s/monitoring/mobishift-alerts.yaml     # CPU saturation, replicas unavailable, restart loops
kubectl -n monitoring port-forward svc/monitoring-grafana 3000:80                       # dashboards
kubectl -n monitoring port-forward svc/monitoring-kube-prometheus-prometheus 9090:9090  # PromQL, alerts
~~~

### Jenkins (self-hosted CI)

~~~bash
docker build -t mobishift-jenkins:lts ci/jenkins          # Jenkins LTS + docker-cli + pipeline plugins
docker run -d --name jenkins -u root -p 8090:8080 \
  -v jenkins_home:/var/jenkins_home -v /var/run/docker.sock:/var/run/docker.sock mobishift-jenkins:lts
# http://localhost:8090 → Pipeline job from SCM (this repo, Script Path: Jenkinsfile)
~~~

`Jenkinsfile` stages: Lint (ruff) → Test (pytest, JUnit report) → Build image → Smoke test, run in
`python:3.12-slim` Docker agents and triggered by SCM polling. GitHub Actions remains the production CI/CD.
The docker.sock mount is for local practice only; production Jenkins uses separate agents.

## Team

Sania Tanweer · Javin Trivedi · Dharal Naik · Anish Sharan · Ushika Lunawat
