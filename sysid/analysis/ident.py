"""Friction curve, inertia fit (friction-inclusive output error) and replay check for the EduLite 05 data.

J a = clip(kp (p* - q) + kd (v* - w) + tau_ff) - b w - Fc tanh(w / vs); command delayed by d, PD states are not
(they are computed in the motor). Everything is output-shaft side.
"""
import csv
import ctypes
import glob
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
SRC = r"""
#include <math.h>
void sim(int n,double dt,double lim,const double*c,const double*x,double q0,double*q_,double*w_,double*u_){
 double J=x[0],b=x[1],F=x[2],d=x[3],q=q0,w=0;const double vs=0.05;const int S=40;double h=dt/S;
 for(int k=0;k<n;k++){double u=0;for(int s=0;s<S;s++){
  int j=(s*h>=d)?k:(k>0?k-1:0);const double*C=c+5*j;
  u=C[2]*(C[0]-q)+C[3]*(C[1]-w)+C[4];if(u>lim)u=lim;if(u<-lim)u=-lim;
  if(s==10){q_[k]=q;w_[k]=w;u_[k]=u;}
  double th=tanh(w/vs),g=F*(1-th*th)/vs+b;w+=h*(u-b*w-F*th)/(J+h*g);q+=h*w;}}}
"""
_d = Path(tempfile.mkdtemp())
(_d / "s.c").write_text(SRC)
subprocess.run(["gcc", "-O3", "-shared", "-fPIC", "-o", str(_d / "s.so"), str(_d / "s.c"), "-lm"], check=True)
L = ctypes.CDLL(str(_d / "s.so"))
PD = ctypes.POINTER(ctypes.c_double)


def load(pattern):
    f = sorted(glob.glob(str(DATA / pattern)))[-1]
    R = list(csv.DictReader(open(f)))
    D = {k: np.array([float(r[k] or "nan") for r in R]) for k in R[0] if k != "seg"}
    D["seg"] = np.array([r["seg"] for r in R])
    D["file"] = Path(f).name
    # Uniform 2 ms grid: the motor holds the last command over skipped cycles; feedback is interpolated.
    k = np.round((D["t"] - D["t"][0]) / 0.002).astype(int)
    g = np.arange(k[-1] + 1)
    hold = np.searchsorted(k, g, side="right") - 1
    ok = ~np.isnan(D["fb_pos"])
    D["lost"] = int(len(g) - ok.sum())
    D["ok"] = np.isin(g, k[ok])
    for n in list(D):
        if n.startswith("fb_"):
            D[n] = np.interp(g, k[ok], D[n][ok])
        elif n.startswith("cmd_") or n == "seg":
            D[n] = D[n][hold]
    D["t"] = D["t"][0] + g * 0.002
    q0 = D["fb_pos"][0]
    D["cmd_pos"] = np.where(np.isnan(D["cmd_pos"]), q0, D["cmd_pos"])
    return D


def sim(D, x, lim=6.0):
    c = np.ascontiguousarray(np.stack([D[k] for k in ("cmd_pos", "cmd_vel", "cmd_kp", "cmd_kd", "cmd_tau")], 1))
    n = len(c)
    o = [np.empty(n) for _ in range(3)]
    x = np.asarray(x, float)
    L.sim(n, ctypes.c_double(0.002), ctypes.c_double(lim), c.ctypes.data_as(PD), x.ctypes.data_as(PD),
          ctypes.c_double(D["fb_pos"][0]), *(a.ctypes.data_as(PD) for a in o))
    return o


def friction():
    pts = []
    for pat in ("T3L_*_noload_*.csv", "T3_*_noload_*.csv"):
        D = load(pat)
        segs = [s for s in dict.fromkeys(D["seg"]) if s != "rest"]
        for s in segs:
            i = np.where(D["seg"] == s)[0]
            i = i[D["t"][i] > D["t"][i[0]] + 1.0]
            u = D["cmd_kp"][i] * (D["cmd_pos"][i] - D["fb_pos"][i]) + D["cmd_kd"][i] * (D["cmd_vel"][i] - D["fb_vel"][i]) + D["cmd_tau"][i]
            slope = np.polyfit(D["t"][i], D["fb_pos"][i], 1)[0]
            pts.append((slope, u.mean(), D["fb_tau"][i].mean(), u.std(), D["fb_vel"][i].mean(), D["cmd_vel"][i].mean()))
    return np.array(pts)


def ac(e, w=501):
    return e - np.convolve(np.pad(e, w // 2, mode="edge"), np.ones(w) / w, "valid")


SC = np.array([2e-3, 0.01, 0.05, 1e-3])


def fit(Ds):
    W = []
    for D in Ds:
        env = np.sqrt(np.convolve(ac(D["fb_pos"]) ** 2, np.ones(501) / 501, "same")) + 1e-3
        W.append((1 / env) * (D["t"] > 1))

    def res(z):
        return np.concatenate([ac(sim(D, z * SC)[0] - D["fb_pos"]) * w for D, w in zip(Ds, W)])
    best = None
    for j in (0.5, 1, 3):
        r = least_squares(res, [j, 1, 1, 0.5], bounds=([0.02, 0, 0, 0], [20, 20, 20, 1.9]), diff_step=1e-3)
        if best is None or r.cost < best.cost:
            best = r
    return best.x * SC, best


def pct(a, m):
    return float(100 * (1 - np.linalg.norm(a - m) / np.linalg.norm(a - a.mean())))


if __name__ == "__main__":
    P = friction()
    print("  slope   u_mean  fb_tau  u_std  fb_vel  cmd_vel")
    print("\n".join(" ".join(f"{v:8.4f}" for v in p) for p in P))
    out = {}
    v, u = P[:, 0], P[:, 1]
    A = np.stack([v, np.sign(v), np.ones_like(v)], 1)
    for lab, m in (("all", np.abs(v) > 0), ("above_0.4", np.abs(v) > 0.45)):
        c, *_ = np.linalg.lstsq(A[m], u[m], rcond=None)
        print("friction", lab, "b=%.5f Fc=%.4f offset=%+.4f rms=%.4f" % (*c, np.std(A[m] @ c - u[m])))
        out["friction_" + lab] = dict(b=c[0], Fc=c[1], offset=c[2])
    A3, A6 = load("T4_*A03*.csv"), load("T4_*A06*.csv")
    for lab, S in (("A03", [A3]), ("A06", [A6]), ("both", [A3, A6])):
        x, r = fit(S)
        se = np.sqrt(np.diag(np.linalg.pinv(r.jac.T @ r.jac)) * 2 * r.cost / len(r.fun)) * SC
        fits = {D["file"][:18]: round(pct(ac(D["fb_pos"]), ac(sim(D, x)[0])), 1) for D in (A3, A6)}
        fv = {D["file"][:18]: round(pct(D["fb_vel"], sim(D, x)[1]), 1) for D in (A3, A6)}
        print("T4 fit", lab, "J=%.5f b=%.4f Fc=%.4f d=%.2fms" % (*x[:3], x[3] * 1e3), "se", se.round(6), "pos%", fits, "vel%", fv)
        out["T4_" + lab] = dict(J=x[0], b=x[1], Fc=x[2], delay=x[3])
    for pat in ("T6S_*_noload_*.csv", "T6F_*_noload_*.csv"):
        D = load(pat)
        q, w, uu = sim(D, x)
        um = D["cmd_kp"] * (D["cmd_pos"] - D["fb_pos"]) + D["cmd_kd"] * (D["cmd_vel"] - D["fb_vel"])
        print(pat, "lost", D["lost"], "pos fit %.1f vel fit %.1f" % (pct(D["fb_pos"], q), pct(D["fb_vel"], w)),
              "| fb_tau vs PD formula: slope %.3f corr %.3f rms %.3f" % (np.polyfit(um, D["fb_tau"], 1)[0], np.corrcoef(um, D["fb_tau"])[0, 1], np.std(um - D["fb_tau"])), "max u %.2f fb %.2f" % (abs(um).max(), abs(D["fb_tau"]).max()))
        for s in dict.fromkeys(D["seg"]):
            i = np.where(D["seg"] == s)[0]
            if s.startswith("sin"):
                f = float(s[3:]); tt = D["t"][i]; k = tt > tt[0] + 1 / f
                H = lambda y: np.linalg.lstsq(np.stack([np.sin(2 * np.pi * f * tt[k]), np.cos(2 * np.pi * f * tt[k]), np.ones(k.sum())], 1), y[i][k], rcond=None)[0]
                c0, c1, c2 = (complex(h[0], h[1]) for h in map(H, (D["cmd_pos"], D["fb_pos"], q)))
                g, gm = c1 / c0, c2 / c0
                print(f"  {f:4g} Hz real {20*np.log10(abs(g)):+.2f} dB {np.degrees(np.angle(g)):+.1f} | model {20*np.log10(abs(gm)):+.2f} dB {np.degrees(np.angle(gm)):+.1f}")
            elif s.startswith("step"):
                A = float(s.split("/")[1]); print(f"  {s} rms err {100*np.sqrt(np.mean((D['fb_pos'][i]-q[i])**2))/A:.1f} % of step; final err real {D['cmd_pos'][i][-1]-D['fb_pos'][i][-1]:+.4f} model {D['cmd_pos'][i][-1]-q[i][-1]:+.4f}")
    (HERE / "ident.json").write_text(json.dumps(out, indent=1))
