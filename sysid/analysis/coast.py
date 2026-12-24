"""Inertia from coast-down: J dv/dt = -(Fc + b|v|), with Fc, b from the steady-speed test (T3)."""
import json
import sys
import numpy as np
import ident


def fit(D, Fc, b):
    R = []
    for s in dict.fromkeys(D["seg"]):
        if not s.startswith(("off", "zero")):
            continue
        i = np.where(D["seg"] == s)[0]
        t, v = D["t"][i] - D["t"][i[0]], np.abs(D["fb_vel"][i])
        dx = abs(D["fb_pos"][i][-1] - D["fb_pos"][i][0])
        raw = D["ok"][i] if "ok" in D else np.ones(len(i), bool)
        # total coasting angle, independent of the time samples: x = J (v0/b - Fc/b^2 ln(1 + b v0/Fc))
        Jx = dx / (v[0] / b - Fc / b**2 * np.log(1 + b * v[0] / Fc))
        print(f"{s:10s} v0={v[0]:.2f} coasted {dx:.2f} rad -> J={Jx:.5f}; silent {(~raw).sum() * 2} ms")
        k = raw & (v < 0.9 * v[0]) & (v > 1.0)
        k &= np.arange(len(v)) < (np.argmax(v < 1.0) if (v < 1.0).any() else len(v))
        if k.sum() < 8:
            print(s, "too few points", k.sum(), v[:20:4]); continue
        # integrated form: b/Fc-aware time law  t = -(J/b) ln(Fc + b v) + const
        g = np.log(Fc + b * v[k]) / b
        J = -1 / np.polyfit(t[k], g, 1)[0]
        res = np.std(g - np.polyval(np.polyfit(t[k], g, 1), t[k])) / np.ptp(g)
        dv = np.polyfit(t[k], v[k], 1)[0]
        R.append((s, J, dv, t[k][-1], res, np.abs(D["fb_tau"][i][k]).mean()))
        print(f"{s:10s} J={J:.5f} mean decel={dv:.1f} rad/s2  1 rad/s at {t[k][-1]:.3f} s  nonlinearity={res:.3f}  |fb_tau|={R[-1][5]:.4f}")
    return R


if __name__ == "__main__":
    c = json.loads((ident.HERE / "ident.json").read_text())["friction_above_0.4"]
    fit(ident.load(sys.argv[1] if len(sys.argv) > 1 else "T4C_*.csv"), c["Fc"], c["b"])
