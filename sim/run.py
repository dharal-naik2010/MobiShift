"""Command-line entry point.

  python -m sim.run --mobility highway --hys 3 --ttt 320   # one scenario, print KPIs
  python -m sim.run --speed 120 --hys 3 --ttt 320          # fixed speed (prototype model)
  python -m sim.run --reproduce-prototype                  # re-run the Review 1 result
"""
import argparse
from pathlib import Path

import numpy as np

from sim.channel import hex_sites, measure
from sim.config import DEFAULT, SimConfig
from sim.handover import run_a3
from sim.kpi import summarize
from sim.mobility import MOBILITY, random_direction

PROTOTYPE_SPEEDS = [3, 30, 60, 120]
PROTOTYPE_CONFIGS = [(1.0, 0.04), (2.0, 0.16), (3.0, 0.32), (4.0, 0.64)]  # (Hys dB, TTT s)


def simulate(speed_kmh, n_ue, duration_s, cfg: SimConfig, rng):
    """Fixed-speed trajectories plus measurements. Returns (meas, filt)."""
    traj = random_direction(speed_kmh, n_ue, duration_s, cfg, rng)
    return measure(traj, hex_sites(cfg), cfg, rng)


def simulate_mobility(mobility: str, n_ue, duration_s, cfg: SimConfig, rng):
    """Trajectories from a named mobility model plus measurements. Returns (traj, meas, filt)."""
    traj = MOBILITY[mobility](n_ue, duration_s, cfg, rng)
    meas, filt = measure(traj, hex_sites(cfg), cfg, rng)
    return traj, meas, filt


def fmt(v, hys, ttt, k):
    return (f"v={v:4d} km/h  Hys={hys:.0f} dB TTT={int(ttt * 1000):4d} ms | "
            f"HO/min={k['ho_per_min']:6.2f}  RLF/min={k['rlf_per_min']:5.3f}  "
            f"ping-pong={100 * k['pingpong_ratio']:5.1f}%")


def report(title: str, k: dict) -> str:
    lines = [title,
             f"  handovers        {k['ho_per_min']:7.2f} per UE-min",
             f"  ping-pong        {k['pingpong_per_min']:7.3f} per UE-min ({100 * k['pingpong_ratio']:.1f} % of HOs)",
             f"  RLF              {k['rlf_per_min']:7.3f} per UE-min",
             f"    too late       {k['too_late_per_min']:7.3f}",
             f"    too early      {k['too_early_per_min']:7.3f}",
             f"    wrong cell     {k['wrong_cell_per_min']:7.3f}",
             f"    other          {k['other_per_min']:7.3f}",
             f"  throughput       {k['throughput_mbps']:7.2f} Mbit/s per UE",
             f"  outage           {100 * k['outage_ratio']:7.2f} % of time"]
    return "\n".join(lines)


def reproduce_prototype(cfg=DEFAULT, seed=1, n_ue=60, duration_s=120):
    """Same scenario and random stream as the Review 1 prototype (sim/prototype.py)."""
    rng = np.random.default_rng(seed)
    res = {}
    for v in PROTOTYPE_SPEEDS:
        meas, filt = simulate(v, n_ue, duration_s, cfg, rng)
        for hys, ttt in PROTOTYPE_CONFIGS:
            k = summarize(run_a3(meas, filt, hys, ttt, cfg), n_ue, meas.shape[1], cfg)
            res[(v, hys, ttt)] = (k["ho_per_min"], k["rlf_per_min"], k["pingpong_ratio"])
            print(fmt(v, hys, ttt, k))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--mobility", choices=["fixed", *MOBILITY], default="fixed",
                    help="mobility model; 'fixed' uses --speed")
    ap.add_argument("--speed", type=int, default=60, help="km/h, for --mobility fixed")
    ap.add_argument("--hys", type=float, default=3.0, help="dB")
    ap.add_argument("--ttt", type=float, default=320, help="ms")
    ap.add_argument("--n-ue", type=int, default=60)
    ap.add_argument("--duration", type=float, default=120, help="s")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--reproduce-prototype", action="store_true")
    a = ap.parse_args()

    if a.reproduce_prototype:
        res = reproduce_prototype()
        ref = np.load(Path(__file__).with_name("prototype_results.npy"), allow_pickle=True).item()
        same = all(np.allclose(res[k], ref[k]) for k in ref)
        print("matches sim/prototype_results.npy" if same else "DIFFERS from sim/prototype_results.npy")
        return

    cfg = DEFAULT
    rng = np.random.default_rng(a.seed)
    if a.mobility == "fixed":
        meas, filt = simulate(a.speed, a.n_ue, a.duration, cfg, rng)
        scenario = f"{a.speed} km/h"
    else:
        _, meas, filt = simulate_mobility(a.mobility, a.n_ue, a.duration, cfg, rng)
        scenario = a.mobility
    k = summarize(run_a3(meas, filt, a.hys, a.ttt / 1000, cfg), a.n_ue, meas.shape[1], cfg)
    print(report(f"A3, Hys {a.hys:g} dB, TTT {a.ttt:g} ms, {scenario}, "
                 f"{a.n_ue} UEs × {a.duration:g} s, seed {a.seed}", k))


if __name__ == "__main__":
    main()
