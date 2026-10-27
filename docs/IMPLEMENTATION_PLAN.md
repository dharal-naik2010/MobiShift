# MobiShift: Implementation Plan

**Fixed dates:** Review 1 on 18 Oct ✅ · Review 2 on 30 Oct · IEEE paper optional (guide approval first)
**Implementation:** done by one person (Dharal). The M1/M2/M3 labels below just name the work packages.

| Phase | Dates (solo) | Goal | Output |
|---|---|---|---|
| **0** Setup + Review 1 | 16–18 Oct | Present the plan; set up repo and tools | ✅ Deck submitted, repo, environment |
| **1** Simulator + baseline | 22–23 Oct | Full simulator; find the best fixed A3 setting | ✅ `sim/` complete, sweep results in `results/` |
| **2** Dataset | 23 Oct | Labelled data from simulation + real traces | ✅ Parquet files, feature pipeline |
| **3** Models + controller | 23–26 Oct | LR → RF/XGBoost → GRU; controller | ✅ Trained models, `controller/`, tuned settings |
| **4** Integration + experiments | 26 Oct | MobiShift vs baseline, all scenarios | ✅ Result tables + charts |
| **5** Review 2 package | 28–29 Oct | Demo, deck, docs, rehearsal | Review 2 PPT, demo, README |
| **6** Paper (optional) | Nov | IEEE paper, with guide approval | Draft |

Dropped to fit the solo timeline: the femtocell scenario (paper only). The GRU is optional.

---

## Phase 0: Setup + Review 1 (16–18 Oct) ✅ scaffolding done

Done:
- Repo structure, `requirements.txt`, `.gitignore`, `.venv` (see README)
- Prototype refactored into `sim/` modules; reproduces the Review 1 result exactly
- Sanity tests in `tests/` (8 passing)
- Interfaces agreed in code: `features/schema.py`, `models/predictor.py`, `controller/mobishift.py`
- Raca et al. 5G dataset downloaded to `data/raw/raca5g/` (not in git, see README)

Still to do (all):
- Fill names, register numbers and guide in the Review 1 deck; rehearse; **submit by 18 Oct**
- Each member clones the repo, creates the venv and runs `python -m pytest -q`
- Create personal branches: `m1-sim`, `m2-models`, `m3-controller`

---

## Phase 1: Simulator + baseline (22–23 Oct) ✅ done

| Day | Task | Details |
|---|---|---|
| 19 | Read `sim/`, extend `config.py` if needed | Every parameter lives in `SimConfig` |
| 20 | Mobility models in `sim/mobility.py` | `random_waypoint` (3–6 km/h), `manhattan_grid` (20–60 km/h), `gauss_markov` (80–120 km/h); same signature as `random_direction` |
| 21 | Handover + KPIs | Add too-early and wrong-cell HO (TR 36.839) and Shannon throughput to `handover.py` / `kpi.py`; vectorise across users if slow |
| 22 | **Parameter sweep** | Hys ∈ {0..5} dB × TTT ∈ {40, 80, 160, 320, 640, 1280} ms × 3 mobility types × 5 seeds. Pick the **best fixed setting** (combined RLF + ping-pong score) and the best setting **per mobility type** (the controller uses these) |

**M3 in parallel:** heatmaps of RLF and ping-pong over the Hys × TTT grid (`results/`).

**Parameters** (`sim/config.py`):

| Parameter | Value | Source |
|---|---|---|
| Layout | 19 hex sites, 500 m apart | Unit 2 |
| Carrier / bandwidth | 2 GHz / 10 MHz | TR 36.814 |
| Tx power | 46 dBm | TR 36.814 |
| Path loss | 128.1 + 37.6 log₁₀(d km) | TR 36.814 |
| Shadowing | σ = 8 dB, decorrelation 50 m | TR 36.814 |
| Noise | −174 dBm/Hz + 10 log₁₀B + 9 dB NF ≈ −95 dBm | Unit 1 |
| Measurement period | 100 ms, L3 filter a = 0.5 | Unit 3 / TS 38.331 |
| RLF | SINR < −6 dB for T310 = 1 s | TS 38.331 |
| Ping-pong | Return to previous cell within 1 s | TR 36.839 |

**Done when:** `python -m sim.run --mobility highway --hys 3 --ttt 320` prints KPIs, the sweep heatmaps and the best settings are in `results/`, and `pytest` still passes.

### Phase 1 results (final, 26 Oct)

`python -m sim.sweep`: 66 settings (Hys 0–10 dB × TTT 40–1280 ms) × 3 mobility types × 5 seeds,
100 UEs × 180 s each, 990 runs in ~20 s. Files: `results/sweep_heatmaps.png`, `sweep_summary.csv`,
`sweep_runs.csv`, `best_settings.json`.

**Cost** (`sim/kpi.py::cost`, used by the sweep, tuning and experiments):
RLF/min + 0.5 × returns-to-the-previous-cell-within-5-s/min. The 3GPP 1 s ping-pong is still
reported, but it is not the cost: in Phase 4 a ping-pong guard that blocks returns for exactly 1 s
drove 1 s ping-pong to zero while users still bounced back just after 1 s (returns within 5 s did
not fall). Counting returns within 5 s, with the guard capped at 3 s, prevents that.

| | Hys | TTT | RLF/min | Returns <5 s/min |
|---|---|---|---|---|
| **Best single fixed setting (baseline)** | 7 dB | 40 ms | ped 0.48 · veh 0.38 · hwy 0.20 | ped 0.01 · veh 1.09 · hwy 2.78 |
| Best for pedestrian | 4 dB | 40 ms | 0.09 | 0.21 |
| Best for vehicular | 7 dB | 40 ms | 0.38 | 1.09 |
| Best for highway | 9 dB | 40 ms | 0.55 | 1.71 |

Findings:
- **The best setting differs by mobility type** (pedestrian 4 dB, highway 9 dB), so per-class
  settings can beat the single fixed baseline. All optima are inside the grid.
- **Fast users want a larger Hys, slow users a smaller one** (the opposite of the Review 1
  starting table): fast users cross edges quickly, so a short TTT keeps the handover on time while
  a large margin filters shadowing-induced crossings; a large margin traps slow users in a fading
  cell, which causes RLFs.
- **TTT 40 ms is best everywhere.** With a 100 ms measurement period it means "trigger on the
  first report that meets A3"; the L3 filter already smooths the measurements.
- An earlier run with Hys only up to 5 dB put the optimum on the grid edge, so the grid was
  widened (twice) until every optimum was interior.

---

## Phase 2: Dataset (23 Oct) ✅ done

| Task | Details |
|---|---|
| Simulator logging | M1 adds `--log out.parquet`, one row per user per step, columns in `features/schema.py` |
| Generate | Best fixed A3, 3 mobility types × 5 seeds × ~100 users × 5 min ≈ 1–2 M rows |
| Labels | `ho_next_1s` (handover within the next 10 steps) and `target_cell`, by looking ahead in the log |
| Features | RSRP serving + top-3 neighbours, SINR, ΔRSRP over 0.5 s and 1 s, speed, heading, time in cell |
| Windows | Last 20 steps (2 s) per sample for the GRU |
| Split | **By user / trajectory**: 70 / 15 / 15. Never by row. |
| Real traces | `data/raw/raca5g/.../Driving/*.csv` (60 traces, ~103k rows, ~2,060 cell-ID changes). A `CellID` change = handover label. **Only serving-cell RSRP/RSRQ/SNR and speed, sampled ~1 s**, so real-data models use that subset and a coarser horizon. |

**Checks:** positive-label share (expect ~2–10 %), no feature uses the future, real-trace label counts look plausible.

**Done when:** `data/generated/{train,val,test}.parquet` and `data/real/raca_processed.parquet` exist, with a short data summary.

### Phase 2 results (final, 26 Oct)

**Simulated** (`python -m features.build_dataset`, ~10 s): best fixed A3 (7 dB / 40 ms) logged
every 100 ms; 3 mobility types × 5 seeds (100–104, unused by the sweep) × 50 UEs × 240 s.

| | Rows | Trajectories | Positive (HO within 1 s) |
|---|---|---|---|
| train | 1,254,750 | 525 | 10.4 % |
| val | 272,460 | 114 | 10.6 % |
| test | 265,290 | 111 | 10.5 % |

By mobility: highway 19.9 % positive (11,695 HOs), vehicular 10.2 % (5,681), pedestrian 1.2 %
(665). The upcoming target is the strongest neighbour (nbr1) in 71–98 % of cases. 17 features
(`features/schema.py::SIM_FEATURES`), all computed from current and past rows only.

**Real** (`python -m features.real_traces`, ~1 s): 59 drives → 96 LTE/5G-NSA stretches, 82,836
rows at ~1 s, **1,968 handovers**, 6.2 % positive (HO within 2 s). Split by drive: 41 / 9 / 9.

Decisions and fixes:
- **Label includes the decision step:** a HO logged on a row executes at the end of that step,
  so that row is positive with time_to_ho = 0 (otherwise the model sees a contradictory example).
- **Real handovers use RAWCELLID** (full E-UTRAN cell identity). `CellID` is only the local cell id
  and missed 198 handovers between base stations that reuse it.
- Real traces: drops to 3G/2G end a stretch (inter-RAT is out of scope); RSRP outside −140…−44 dBm
  (logged as −200 when absent) is treated as missing; duplicate timestamps are removed.

Files: `data/generated/{train,val,test}.parquet`, `data/real/raca_processed.parquet` (not in git;
rebuild with the two commands), summaries in `results/dataset_summary_{sim,real}.json`.

---

## Phase 3: Models + controller (23–24 Oct) ✅ done

### M2: model ladder
| Day | Task |
|---|---|
| 23 | Logistic Regression + Random Forest (scikit-learn), class weights |
| 24 | XGBoost; choose the decision threshold on validation (best F1) |
| 25 | GRU (PyTorch, 2 × 64, two heads: HO-in-1-s and target cell) on the 2 s windows |
| 26 | Test-set and real-trace evaluation of all models |

Report per model: precision, recall, F1, target-cell accuracy, **lead time**, inference time.
Wrap the best model so it satisfies `models.predictor.Predictor`.

### M3: controller (start 23 Oct with `StubPredictor`)
Implement `controller/mobishift.py::decide`:
- Speed class: pedestrian < 10, vehicular 10–60, high-speed > 60 km/h → Hys/TTT from the Phase 1 sweep
- Early preparation: P > threshold (default 0.8) → hand over to the predicted target if its RSRP is within x dB of the best
- Ping-pong guard: block a return to the previous cell for T_guard (~2 s) unless the gap > y dB
- Fallback: low confidence → plain A3 with the class settings

**Done when:** the best model is saved in `models/saved/` and `controller/experiment.py` runs MobiShift end-to-end in the simulator.

### Phase 3 results (final, 26 Oct)

**Prediction, simulated test set** (`python -m models.train_classic --data sim`,
`python -m models.train_gru --data sim`; HO within 1 s, 10.5 % positive; thresholds chosen on
validation):

| Model | F1 | PR-AUC | HOs flagged | Mean lead |
|---|---|---|---|---|
| Rule (margin1 only) | 0.502 | 0.545 | 100 % | 0.50 s |
| Logistic Regression | 0.581 | 0.614 | 99.4 % | 0.67 s |
| Random Forest | 0.596 | 0.656 | 100 % | 0.66 s |
| **XGBoost (deployed)** | 0.596 | 0.657 | 100 % | 0.65 s |
| GRU (2 × 64, 2 s window)* | 0.598 | 0.655 | 100 % | 0.66 s |

\* GRU scored on rows with a full 2 s window; XGBoost on the same rows: F1 0.595. The GRU ties the
tree models: the hand-made trend features (ΔRSRP over 0.5 s / 1 s) already carry what the sequence
adds. XGBoost had the best validation F1 (the pre-set selection rule). **Target cell:** an XGBoost
model scored 75.7 % vs 75.8 % for "the strongest neighbour", so the controller uses the strongest
neighbour.

**Prediction, real 5G traces** (`--data real`; HO within 2 s, 5.8 % positive in test):
Random Forest (deployed) F1 0.30, PR-AUC 0.22 (~4× chance), flags 51 % of HOs ~1.4 s ahead;
XGBoost 0.28; GRU 0.25 (8-sample windows, same rows as RF 0.30). Weaker than in simulation because
the traces log no neighbour-cell RSRP.

**Controller.** `controller/engine.py` steps all users together and computes the 17 features
online; with a fixed policy it reproduces `run_a3` exactly, and its online features equal the
dataset features (tests). The GRU runs in the controller through a per-user 2 s history buffer
(`models/predictor.py::GRUPredictor`). Early HO only relaxes the A3 margin (needs margin ≥ Hys −
relief_db); the first design (any margin) caused up to 17 ping-pongs/min on highway.

**Tuning** (`python -m controller.tune`, validation seeds 200–201, 444 runs in ~1 min).
Chosen settings, used unchanged in Phase 4:

| Scheme | Threshold | Relief | Guard | Val. cost |
|---|---|---|---|---|
| baseline (7 dB / 40 ms) | – | – | – | 0.932 |
| speed_only (4 / 7 / 9 dB) | – | – | – | 0.793 |
| speed_guard | – | – | 3 s, +2 dB | 0.766 |
| ml_only | 0.75 | 0 dB | – | 0.932 (= baseline) |
| mobishift (XGBoost) | 0.95 | 1 dB | 3 s, +2 dB | 0.722 |
| mobishift_gru | 0.75 | 1 dB | 3 s, +2 dB | 0.719 |

Engineering notes: XGBoost and PyTorch bundle different OpenMP runtimes and segfault together
on macOS under multi-threading. GRU training therefore reads the classic model's saved test
probabilities instead of loading XGBoost, and in the controller both predictors run single-threaded
(stress-tested). The GRU was trained after all (it was optional).

---

## Phase 4: Integration + experiments (26 Oct) ✅ done

| Scheme | What it is |
|---|---|
| Baseline | Best fixed A3 setting from the sweep |
| Speed-only | Per-class Hys/TTT, no ML (ablation) |
| ML-only | Fixed Hys/TTT + early HO from the prediction (ablation) |
| MobiShift | Per-class Hys/TTT + prediction + ping-pong guard |

3 mobility types (+ 4 fixed speeds) × 5 seeds. Charts:
1. RLF/min by speed, grouped bars per scheme (mean ± std)
2. Ping-pong % by speed
3. HOs/min and average throughput
4. Model table: LR vs RF vs XGBoost vs GRU (F1, lead time), simulated and real data
5. Trade-off scatter: RLF vs ping-pong, one point per scheme

If MobiShift doesn't win somewhere, report it honestly and explain why.

### Phase 4 results (26 Oct)

`python -m controller.experiment`: 6 schemes × 3 mobility types × **test seeds 300–304** (unused by
the sweep, the dataset, training and tuning) × 50 UEs × 240 s = 90 runs in ~15 s. All schemes run on
the same channels, so comparisons are paired. Means weight the three mobility types equally.
Files: `results/experiment_summary.md` (table), `experiment_headline.json`, `experiment_runs.csv`,
`fig_rlf_pingpong.png`, `fig_ho_throughput.png`, `fig_tradeoff.png`, `fig_models.png`.

| Scheme | Cost | Δ cost | RLF/min | Returns <5 s | Returns <10 s | Ping-pong <1 s | HO/min | Wins vs baseline |
|---|---|---|---|---|---|---|---|---|
| Baseline A3 (7 dB / 40 ms) | 0.973 | – | 0.340 | 1.265 | 1.478 | 0.216 | 5.94 | – |
| Speed-only | 0.818 | −15.9 % | 0.326 | 0.984 | 1.245 | 0.086 | 5.41 | 10/15 |
| Speed + guard | 0.785 | −19.3 % | 0.366 | 0.839 | 1.100 | 0.045 | 5.29 | 15/15 |
| ML-only (XGBoost) | 0.973 | 0.0 % | 0.340 | 1.265 | 1.478 | 0.216 | 5.94 | 0/15 |
| **MobiShift (XGBoost)** | **0.771** | **−20.8 %** | 0.277 | 0.987 | 1.265 | 0.066 | 5.85 | **15/15** |
| MobiShift (GRU) | 0.778 | −20.0 % | 0.261 | 1.033 | 1.317 | 0.068 | 5.96 | 14/15 |

Throughput is unchanged (29.1–29.2 Mbit/s for every scheme).

What the results say:
1. **MobiShift beats the best fixed A3 setting in all 15 paired runs:** cost −21 %, RLF −19 %,
   returns within 5 s −22 % and within 10 s −14 % (so the gain is not a window artefact),
   1 s ping-pong −69 %, with the same handover rate and throughput.
2. **Most of the gain comes from per-speed settings and the guard.** Speed-only gives −16 %,
   speed + guard −19 %. The prediction adds a further −1.5 points, mainly fewer RLFs (−24 % vs
   speed + guard) traded for more returns; it beats speed + guard in only 7/15 paired runs, so this
   extra step is **not** a robust improvement.
3. **ML-only = baseline exactly:** at 7 dB / 40 ms, A3 already fires on the first qualifying report,
   so a prediction has nothing to bring forward without per-speed margins.
4. **GRU ≈ XGBoost** in prediction (F1 0.60 vs 0.60) and in control (−20.0 % vs −20.8 %).
5. **By mobility:** pedestrians gain most (cost 0.49 → 0.19; RLF 0.49 → 0.09). On highway,
   per-speed settings cut returns (2.75 → 1.73/min) but raise RLF (0.20 → 0.45/min): a real trade-off
   the cost weight decides.

---

## Phase 5: Review 2 package (28–30 Oct)

| Who | Task |
|---|---|
| M3 | Demo: animated cell map, users coloured by serving cell, HO/RLF events, A3 vs MobiShift side by side (MP4 + live run) |
| M2 | Review 2 deck: implementation, setup, results, comparison with baselines and literature |
| M1 | README, code clean-up, fresh-clone check |
| All | Individual contribution slide; each member presents their own module. Rehearse. |

---

## Phase 6: IEEE paper (optional, November)
Guide approval first. IEEE conference template, ~6 pages: Introduction, Related Work, System Model, Proposed MobiShift, Results, Conclusion. Extras: macro + femtocell scenario (Unit 5), more seeds, sensitivity analysis.

---

## Working rules
- **Daily 15-min check-in:** done · next · blocked.
- **Git:** own branch → PR into `main` → one teammate reviews. Commit small and often; the history is your evidence of individual contribution.
- **Interfaces are frozen** (`features/schema.py`, `models/predictor.py`, `controller/mobishift.py::decide`). Change them only after agreeing at the check-in.
- **Reproducible:** save seed and config with every result.
- **Tests:** run `python -m pytest -q` before every PR.

## Risks and fallbacks
| Risk | Fallback |
|---|---|
| Simulator too slow | Vectorise across users; fewer users or shorter runs |
| GRU doesn't beat XGBoost | Use XGBoost in the controller; report the GRU as a comparison (matches Abdah et al.) |
| Real traces lack neighbour features | Use the serving-cell subset and say so on the slide |
| Small MobiShift gain | Show where it helps (high speed); the ablations explain why |
| Someone falls behind | Stubs mean no one is blocked; Phase 5 has 2 days of slack |
