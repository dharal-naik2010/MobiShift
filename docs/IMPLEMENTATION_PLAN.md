# MobiShift: Implementation Plan

**Fixed dates:** Review 1 on 18 Oct ✅ · Review 2 on 30 Oct · IEEE paper optional (guide approval first)
**Implementation:** done by one person (Dharal). The M1/M2/M3 labels below just name the work packages.

| Phase | Dates (solo) | Goal | Output |
|---|---|---|---|
| **0** Setup + Review 1 | 16–18 Oct | Present the plan; set up repo and tools | ✅ Deck submitted, repo, environment |
| **1** Simulator + baseline | 22–23 Oct | Full simulator; find the best fixed A3 setting | ✅ `sim/` complete, sweep results in `results/` |
| **2** Dataset | 23 Oct | Labelled data from simulation + real traces | ✅ Parquet files, feature pipeline |
| **3** Models + controller | 25–26 Oct | LR → RF/XGBoost (GRU only if time allows); controller | Trained models, `controller/` |
| **4** Integration + experiments | 27 Oct | MobiShift vs baseline, all scenarios | Result tables + charts |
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

### Phase 1 results (22 Oct)

`python -m sim.sweep`: 54 settings (Hys 0–8 dB × TTT 40–1280 ms) × 3 mobility types × 5 seeds,
100 UEs × 180 s each, 810 runs in ~17 s. Cost = RLF/min + 0.5 × ping-pong/min.
Files: `results/sweep_heatmaps.png`, `sweep_summary.csv`, `sweep_runs.csv`, `best_settings.json`.

| | Hys | TTT | RLF/min | Ping-pong/min |
|---|---|---|---|---|
| **Best single fixed setting (baseline)** | 5 dB | 80 ms | ped 0.27 · veh 0.18 · hwy 0.16 | ped 0.00 · veh 0.16 · hwy 0.93 |
| Best for pedestrian | 3 dB | 40 ms | 0.03 | 0.02 |
| Best for vehicular | 5 dB | 40 ms | 0.09 | 0.29 |
| Best for highway | 7 dB | 40 ms | 0.20 | 0.59 |

Findings that shape Phase 3:
- **The best setting differs by mobility type**, so per-class settings beat the single fixed
  baseline (pedestrian RLF 0.27 → 0.03 per UE-min with its own setting).
- **The direction is the opposite of the Review 1 "intuition" table.** Fast users want a *larger*
  Hys (7 dB) with a short TTT: they cross cell edges quickly, so a short TTT keeps the handover
  on time while the large margin filters shadowing-induced crossings. Slow users want a *smaller*
  Hys (3 dB): a large margin traps them in a fading serving cell, which causes RLFs.
  The controller uses the sweep values, not the Review 1 starting values.
- **TTT 40 ms is best everywhere.** With a 100 ms measurement period, 40 ms means "trigger on
  the first report that meets A3"; the L3 filter already smooths the measurements.
- Highway ping-pong stays high even at its best setting (0.59/min), which leaves room for the
  prediction-based ping-pong guard.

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

### Phase 2 results (23 Oct)

**Simulated** (`python -m features.build_dataset`, ~10 s): best fixed A3 (5 dB / 80 ms) logged
every 100 ms; 3 mobility types × 5 seeds (100–104, unused by the sweep) × 50 UEs × 240 s.

| | Rows | Trajectories | Positive (HO within 1 s) |
|---|---|---|---|
| train | 1,254,750 | 525 | 12.1 % |
| val | 272,460 | 114 | 12.3 % |
| test | 265,290 | 111 | 12.1 % |

By mobility: highway 22 % positive (13,183 HOs), vehicular 12 % (6,885), pedestrian 2 % (1,090).
The upcoming target is the strongest neighbour (nbr1) in 73–97 % of cases. 17 features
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
- The positive rate (12 %) is above the 2–10 % first estimate because highway users hand over
  ~13 times a minute; class weights still matter for pedestrians (2 %).

Files: `data/generated/{train,val,test}.parquet`, `data/real/raca_processed.parquet` (not in git;
rebuild with the two commands), summaries in `results/dataset_summary_{sim,real}.json`.

---

## Phase 3: Models + controller (23–26 Oct)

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

---

## Phase 4: Integration + experiments (26–28 Oct) — owner M3, all help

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
