"""Feasibility prototype: does a single fixed (Hys, TTT) work for all speeds?

19-cell hex layout, 3GPP macro path loss, correlated shadowing, reuse-1 SINR,
L3-filtered RSRP, A3 + TTT handover, RLF (Qout/T310), ping-pong (MTS = 1 s).
"""
from pathlib import Path

import numpy as np

rng = np.random.default_rng(1)
ISD = 500.0
R = ISD / np.sqrt(3)
# 19 hex sites (2 rings)
sites = [(0.0, 0.0)]
for ring in (1, 2):
    for k in range(6):
        a = np.deg2rad(60 * k + 30)
        b = np.deg2rad(60 * (k + 2) + 30)
        p = np.array([np.cos(a), np.sin(a)]) * ISD * ring
        for j in range(ring):
            sites.append(tuple(p + j * ISD * np.array([np.cos(b), np.sin(b)])))
sites = np.array(sites)
K = len(sites)

PTX = 46.0             # dBm
NOISE = -174 + 10 * np.log10(10e6) + 9   # dBm, 10 MHz, NF 9 dB
SIGMA_SF, DCORR = 8.0, 50.0
DT = 0.1               # 100 ms measurement period
L3_A = 0.5             # L3 filter coefficient (k=1)
QOUT, T310 = -6.0, 1.0  # dB, s  (filtered SINR below Qout for T310 -> RLF)
MTS = 1.0              # ping-pong: return within 1 s


def pathloss(d):
    return 128.1 + 37.6 * np.log10(np.maximum(d, 35.0) / 1000.0)


def trajectories(speed_kmh, n_ue, T):
    v = speed_kmh / 3.6
    steps = int(T / DT)
    out = np.empty((n_ue, steps, 2))
    for u in range(n_ue):
        p = rng.uniform(-ISD * 0.9, ISD * 0.9, 2)
        th = rng.uniform(0, 2 * np.pi)
        for t in range(steps):
            # random direction with occasional turns; reflect inside inner area
            if rng.random() < DT / 20:
                th = rng.uniform(0, 2 * np.pi)
            p = p + v * DT * np.array([np.cos(th), np.sin(th)])
            if np.linalg.norm(p) > 1.6 * ISD:
                th = np.arctan2(-p[1], -p[0]) + rng.uniform(-0.6, 0.6)
            out[u, t] = p
    return out


def channel(traj, speed_kmh):
    n, steps, _ = traj.shape
    v = speed_kmh / 3.6
    rho = np.exp(-v * DT / DCORR)
    d = np.linalg.norm(traj[:, :, None, :] - sites[None, None], axis=-1)
    rx = PTX - pathloss(d)
    sf = np.empty((n, steps, K))
    sf[:, 0] = rng.normal(0, SIGMA_SF, (n, K))
    for t in range(1, steps):
        sf[:, t] = rho * sf[:, t - 1] + np.sqrt(1 - rho ** 2) * rng.normal(0, SIGMA_SF, (n, K))
    meas = rx - sf + rng.normal(0, 1.0, rx.shape)  # residual fast-fading / meas. error
    filt = np.empty_like(meas)
    filt[:, 0] = meas[:, 0]
    for t in range(1, steps):
        filt[:, t] = (1 - L3_A) * filt[:, t - 1] + L3_A * meas[:, t]
    return meas, filt


def run(meas, filt, hys, ttt):
    n, steps, _ = meas.shape
    lin = 10 ** (meas / 10)
    noise = 10 ** (NOISE / 10)
    tot = lin.sum(-1)
    n_ttt = int(round(ttt / DT))
    ho = rlf = pp = 0
    for u in range(n):
        s = int(np.argmax(filt[u, 0]))
        cand, cnt, below = -1, 0, 0.0
        last = []  # (time, from, to)
        for t in range(steps):
            sinr = 10 * np.log10(lin[u, t, s] / (tot[u, t] - lin[u, t, s] + noise))
            below = below + DT if sinr < QOUT else 0.0
            if below >= T310:              # radio link failure, re-establish on best
                rlf += 1
                s = int(np.argmax(filt[u, t]))
                below, cand, cnt = 0.0, -1, 0
                continue
            f = filt[u, t].copy()
            f[s] = -np.inf
            b = int(np.argmax(f))
            if filt[u, t, b] - hys > filt[u, t, s]:
                cnt = cnt + 1 if b == cand else 1
                cand = b
                if cnt > n_ttt:
                    ho += 1
                    tnow = t * DT
                    if last and last[-1][2] == s and last[-1][1] == b and tnow - last[-1][0] < MTS:
                        pp += 1
                    last.append((tnow, s, b))
                    s, cand, cnt = b, -1, 0
            else:
                cand, cnt = -1, 0
    minutes = n * steps * DT / 60
    return ho / minutes, rlf / minutes, pp / max(ho, 1)


SPEEDS = [3, 30, 60, 120]
CONFIGS = [(1.0, 0.04), (2.0, 0.16), (3.0, 0.32), (4.0, 0.64)]
N_UE, T = 60, 120
res = {}
for v in SPEEDS:
    tr = trajectories(v, N_UE, T)
    meas, filt = channel(tr, v)
    for hys, ttt in CONFIGS:
        res[(v, hys, ttt)] = run(meas, filt, hys, ttt)
        h, r, p = res[(v, hys, ttt)]
        print(f"v={v:4d} km/h  Hys={hys:.0f} dB TTT={int(ttt*1000):4d} ms | "
              f"HO/min={h:6.2f}  RLF/min={r:5.3f}  ping-pong={100*p:5.1f}%")
np.save(Path(__file__).with_name("prototype_results.npy"), res, allow_pickle=True)
