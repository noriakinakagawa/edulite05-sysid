"""Loaded runs (jig/): driver model fitted to the position steps only, checked on the other runs.

Rotor:   J dw/dt = tau - Fc sign(w) - b w
"pd":    tau = u                                      (ideal PD, J = JL + armature)
"lag":   T dtau/dt = G u - Jx dw/dt - tau             (slow torque loop disturbed by back-EMF; J = JL + Jm)
u = kp (p* - q) + kd (v* - w) + tau_ff, limited to the torque limit. Everything on the output shaft.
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
JL = 0.0096  # nominal load inertia, jig/README.md
JM, FC, B = 0.00085, 0.032, 0.00115  # reported-torque impulse of the spin-ups; steady-speed friction
SRC = r"""
#include <math.h>
void sim(int n,double dt,const double*c,double J,double G,double T,double Jx,double Fc,double b,double q,double w,double*Q,double*W,double*M){
 const int S=20;double h=dt/S,m=0;const double vs=0.05;
 for(int k=0;k<n;k++){const double*C=c+5*k;Q[k]=q;W[k]=w;M[k]=m;for(int s=0;s<S;s++){
  double u=G*(C[2]*(C[0]-q)+C[3]*(C[1]-w)+C[4]),th=tanh(w/vs),F=Fc*th+b*w,g=Fc*(1-th*th)/vs+b;
  if(T<=0){m=u;w+=h*(m-F)/(J+h*g);}
  else{double z=(m-F)/(J+h*g);w+=h*z;m+=h*(u-Jx*z-m)/T;}
  q+=h*w;}}}
"""
_d = Path(tempfile.mkdtemp())
(_d / "l.c").write_text(SRC)
subprocess.run(["gcc", "-O3", "-shared", "-fPIC", "-o", str(_d / "l.so"), str(_d / "l.c"), "-lm"], check=True)
LIB = ctypes.CDLL(str(_d / "l.so"))
PD = ctypes.POINTER(ctypes.c_double)
CD = ctypes.c_double


def load(pat):
    R = list(csv.DictReader(open(sorted(glob.glob(str(HERE.parent / "data" / pat)))[-1])))
    A = {k: np.array([float(r[k] or "nan") for r in R]) for k in R[0] if k != "seg"}
    s = np.array([r["seg"] for r in R])
    t = A["t"]
    g = np.arange(0, t[-1], 0.002)
    ok = np.isfinite(A["fb_pos"])
    h = np.clip(np.searchsorted(t, g + 1e-4) - 1, 0, None)
    D = {k: A[k][h] for k in A if k.startswith("cmd")}
    for k in ("fb_pos", "fb_vel", "fb_tau"):
        D[k] = np.interp(g, t[ok], A[k][ok])
    D["cmd_pos"] = np.nan_to_num(D["cmd_pos"])
    D["t"], D["seg"] = g, s[h]
    return D


def sim(D, J, G, T, Jx):
    c = np.ascontiguousarray(np.stack([D[k] for k in ("cmd_pos", "cmd_vel", "cmd_kp", "cmd_kd", "cmd_tau")], 1))
    o = [np.empty(len(c)) for _ in range(3)]
    LIB.sim(len(c), CD(0.002), c.ctypes.data_as(PD), CD(J), CD(G), CD(T), CD(Jx), CD(FC), CD(B),
            CD(D["fb_pos"][0]), CD(D["fb_vel"][0]), *(a.ctypes.data_as(PD) for a in o))
    return [np.nan_to_num(a, nan=9, posinf=9, neginf=-9) for a in o]


def nrms(D, x, k="fb_pos"):
    i = {"fb_pos": 0, "fb_vel": 1}[k]
    m = D[k]
    return float(np.sqrt(np.mean((sim(D, *x)[i] - m) ** 2)) / m.std())


if __name__ == "__main__":
    st = [(load("T6S_*_noload_*.csv"), 0.0), (load("T6S_*_load_*.csv"), JL)]
    res = lambda f: np.concatenate([(sim(D, *f(j))[0] - D["fb_pos"]) / D["fb_pos"].std() for D, j in st])
    models = {
        "PD, armature 0.0076": (None, lambda j: (j + 0.0076, 1, 0, 0)),
    }
    r = least_squares(lambda x: res(lambda j: (j + x[0], 1, 0, 0)), [0.005], x_scale=[1e-3], bounds=(1e-4, 0.05))
    models["PD, armature fitted"] = (r.x, lambda j, x=r.x: (j + x[0], 1, 0, 0))
    best = min((least_squares(lambda x: res(lambda j: (j + JM, x[2], x[0], x[1])), [T, X, 1.1], x_scale=[1e-2, 5e-3, 1],
                              bounds=([1e-3, 0, 0.3], [0.1, 0.05, 1.5])) for T in (0.01, 0.03) for X in (0.003, 0.012)), key=lambda q: q.cost)
    models["lag"] = (best.x, lambda j, x=best.x: (j + JM, x[2], x[0], x[1]))
    chk = {"steps noload": (*st[0], "fb_pos"), "steps load": (*st[1], "fb_pos"),
           "sines noload*": (load("T6F_*_noload_*.csv"), 0.0, "fb_pos"), "sines load*": (load("T6F_*_load-a005_*.csv"), JL, "fb_pos"),
           "chirp0.1 load*": (load("T4_*_load-A01-kd01_*.csv"), JL, "fb_vel"), "chirp0.3 load*": (load("T4_*_load-A03-kd01_*.csv"), JL, "fb_vel"),
           "aborted chirp*": (load("T4_*_load-A01_*.csv"), JL, "fb_vel"),
           "chirp0.6 noload*": (load("T4_*_noload-A06_*.csv"), 0.0, "fb_vel")}
    out = {}
    print("position (sweeps: speed) error rms / signal rms; * not used in the fit")
    for n, (x, f) in models.items():
        e = {k: round(nrms(D, f(j), key), 3) for k, (D, j, key) in chk.items()}
        out[n] = dict(params=None if x is None else [round(float(v), 5) for v in x], error=e)
        print(n, out[n]["params"], json.dumps(e))
    print("overshoot 0.1 rad load: measured vs lag / PD fitted")
    D = st[1][0]; k = (D["seg"] == "step+0.10/0.1"); i = np.where(k)[0]; q0 = D["fb_pos"][i[0]]; A = D["cmd_pos"][i[0]] - q0
    for n, y in [("measured", D["fb_pos"])] + [(m, sim(D, *models[m][1](JL))[0]) for m in models]:
        print(f"  {n}: {100 * ((y[i].max() - D['cmd_pos'][i[0]]) / A):.0f} %")
    json.dump(out, open(HERE / "load.json", "w"), indent=1)
