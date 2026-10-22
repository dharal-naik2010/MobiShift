# MobiShift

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

## Run

```bash
.venv/bin/python -m sim.run --mobility highway --hys 3 --ttt 320   # one scenario, prints KPIs
.venv/bin/python -m sim.run --speed 120 --hys 3 --ttt 320          # fixed speed (prototype model)
.venv/bin/python -m sim.run --reproduce-prototype                  # the Review 1 feasibility result
.venv/bin/python -m sim.sweep                                      # A3 parameter sweep -> results/
.venv/bin/python -m features.build_dataset                         # simulated dataset -> data/generated/
.venv/bin/python -m features.real_traces                           # real 5G traces -> data/real/
```

Mobility types: `pedestrian` (random waypoint, 3–6 km/h), `vehicular` (Manhattan grid,
20–60 km/h), `highway` (Gauss-Markov, 80–120 km/h).

## Layout

| Path | What |
|---|---|
| `sim/` | Simulator: `config.py` (all parameters), `channel.py` (layout, path loss, shadowing, SINR), `mobility.py` (3 models), `handover.py` (A3, RLF types, ping-pong), `kpi.py` (incl. throughput), `logger.py` (per-step log), `run.py`, `sweep.py` |
| `features/` | Data contract (`schema.py`), labels and splits (`common.py`), simulated (`build_dataset.py`) and real (`real_traces.py`) dataset builders |
| `models/` | Model ladder (LR, RF/XGBoost, GRU); `predictor.py` is the interface |
| `controller/` | MobiShift controller (`mobishift.py`) and experiments |
| `demo/` | Animated demo for Review 2 |
| `results/` | Sweep heatmaps, tables, best settings |
| `tests/` | Sanity tests |
| `review1/` | Review 1 deck, its build script and figures |
| `sim/prototype.py` | Original Review 1 prototype, kept for reference |

## Team

Javin Trivedi · Sania Tanweer · Dharal Naik. Implementation: Dharal Naik.
