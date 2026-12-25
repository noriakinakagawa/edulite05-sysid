"""Same weights at two radii: friction and rotor inertia without assuming the unloaded friction.

Coast-down, drive off:  (Jm + JL) a = tau(v)  at the same speed for both radii, so
tau = (J1 - J2) / (1/a1 - 1/a2),  Jm = a2-line intercept.  Spin-up: integral of the torque minus friction = (Jm + JL) dv.
"""
import csv
import glob
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"
M, MC, D, d, JF = 0.920, 0.820, 0.03195, 0.012, 0.00032  # kg, kg, m, m (assumed), kg m2 (82 g frame, computed)
R70 = (0.1092 + 0.1731) / 4  # measured gap and outer distance
JL = lambda r: M * r**2 + MC * (D**2 + d**2) / 8 + JF
RUNS = {"none": ("noload", 0.0), "r070": ("load-r070", JL(R70)), "r100": ("load", JL(R70 + 0.03))}  # r100: hole pitch 30 mm, not measured
f = lambda s: float(s) if s else np.nan


def load(test, cond):
    R = list(csv.DictReader(open(sorted(glob.glob(str(DATA / f"{test}_127_{cond}_2*.csv")))[-1])))
    A = {k: np.array([f(r[k]) for r in R]) for k in ("t", "cmd_vel", "cmd_kd", "fb_pos", "fb_vel", "fb_tau")}
    return A, np.array([r["seg"] for r in R])


def decel(cond, kind, V):
    """Deceleration at each speed in V from a quadratic fit of v(t) around it; one row per coast."""
    A, s = load("T4C", cond)
    out = []
    for g in dict.fromkeys(s):
        if not g.startswith(kind):
            continue
        k = np.where(s == g)[0]
        t, v = A["t"][k], np.abs(A["fb_vel"][k])
        ok = np.isfinite(v)
        t, v = t[ok], v[ok]
        n = np.argmax(v < 0.3) if (v < 0.3).any() else len(v)
        t, v, row = t[:n], v[:n], []
        for w in V:
            m = np.abs(v - w) < 1.5
            row.append(-np.polyval(np.polyder(np.polyfit(t[m] - t[m].mean(), v[m], 2)), np.interp(w, v[::-1], t[::-1]) - t[m].mean()) if m.sum() > 8 else np.nan)
        out.append(row)
    return np.array(out)


def steady(cond):
    A, s = load("T3", cond)
    o = []
    for g in dict.fromkeys(s):
        if g[0] == "v":
            k = np.where(s == g)[0]
            k = k[A["t"][k] > A["t"][k[0]] + 1.2]
            v = np.nanmean(A["fb_vel"][k])
            o.append((abs(v), np.sign(v) * np.nanmean(A["fb_tau"][k]), np.sign(v) * np.nanmean(A["cmd_kd"][k] * (A["cmd_vel"][k] - A["fb_vel"][k]))))
    o = np.array(sorted(o))
    return o


def impulse(cond, col):
    """(torque integral minus steady friction) / speed change over the spin-ups of T4C."""
    A, s = load("T4C", cond)
    F = steady(cond)
    F = F[F[:, 0] > 1]
    p = np.polyfit(F[:, 0], F[:, col], 2)
    e = np.r_[0, np.where(s[1:] != s[:-1])[0] + 1, len(s)]
    r = []
    for a, b in zip(e[:-1], e[1:]):
        if s[a].startswith("spin"):
            t, v = A["t"][a:b], A["fb_vel"][a:b]
            u = A["fb_tau"][a:b] if col == 1 else A["cmd_kd"][a:b] * (A["cmd_vel"][a:b] - v)
            y = u - np.tanh(v / 0.05) * np.polyval(p, np.abs(v))
            r.append(np.trapezoid(y, t) / (v[-20:].mean() - v[:3].mean()))
    return np.array(r)


if __name__ == "__main__":
    V = [2, 3, 4, 5, 6, 7, 8]
    for n, (c, j) in RUNS.items():
        print(n, "JL=%.5f" % j)
    S = {n: steady(c) for n, (c, _) in RUNS.items()}
    st = lambda n, w: np.interp(w, S[n][:, 0], S[n][:, 1])
    print("steady reported torque at", V, *(f"\n  {n}: " + str(np.round([st(n, w) for w in V], 4)) for n in RUNS))
    for kind in ("off", "zero"):
        a = {n: decel(c, kind, V) for n, (c, _) in RUNS.items()}
        for n in a:
            print(kind, n, "decel", np.round(np.nanmean(a[n], 0), 2), "sd", np.round(np.nanstd(a[n], 0, ddof=1), 2))
        i1, i2 = (1 / np.nanmean(a[n], 0) for n in ("r100", "r070"))
        dJ = RUNS["r100"][1] - RUNS["r070"][1]
        tau = dJ / (i1 - i2)
        print("  two radii: tau", np.round(tau, 4), " J0 = tau/a - JL", np.round(tau * i2 - RUNS["r070"][1], 5))
        if kind == "off":
            for n in ("r070", "r100"):
                print("  (Jm=0.00085 assumed) coast torque", n, np.round((RUNS[n][1] + 0.00085) * np.nanmean(a[n], 0), 4))
            print("  Jm none = steady/decel", np.round([st("none", w) for w in V] / np.nanmean(a["none"], 0), 5))
    print("three loads on one line 1/a = (J0 + JL)/tau")
    for kind in ("off", "zero"):
        y = np.array([1 / np.nanmean(decel(c, kind, V), 0) for c, _ in RUNS.values()])
        for e in (0, 0.001, -0.001):  # error of the unmeasured 100 mm position
            x = np.array([0, RUNS["r070"][1], JL(R70 + 0.03 + e)])
            P = [np.polyfit(x, y[:, i], 1, w=1 / y[:, i]) for i in range(len(V))]
            print(f"  {kind} r100{e * 1e3:+.0f}mm tau", np.round([1 / q[0] for q in P], 4), "J0", np.round([q[1] / q[0] for q in P], 5),
                  "resid %", np.round([100 * np.abs(np.polyval(q, x) / y[:, i] - 1).max() for i, q in enumerate(P)], 1))
    for col, nm in ((1, "reported"), (2, "commanded")):
        q = {n: impulse(c, col) for n, (c, _) in RUNS.items()}
        x = np.array([RUNS[n][1] for n in RUNS]); y = np.array([q[n].mean() for n in RUNS])
        p = np.polyfit(x, y, 1)
        print("impulse", nm, {n: (round(v.mean(), 5), round(v.std(ddof=1), 5)) for n, v in q.items()}, "slope %.3f intercept %.5f resid" % tuple(p), np.round(y - np.polyval(p, x), 5))
