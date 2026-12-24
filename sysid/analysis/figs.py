"""Report figures: friction curve, step response, frequency response, commanded vs reported torque."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import ident
plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "DejaVu Sans"], "axes.grid": True, "grid.color": "#e8e8e6",
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
B, O = "#2a78d6", "#eb6834"
r = json.loads((ident.HERE / "ident.json").read_text())
x = [r["T4_both"][k] for k in ("J", "b", "Fc", "delay")]
f, ax = plt.subplots(2, 2, figsize=(11, 7.6))
P = ident.friction(); a = ax[0, 0]
a.plot(P[:, 0], P[:, 1], "o", color=B, ms=6); c = r["friction_above_0.4"]; v = np.linspace(0.01, 15, 50)
for s in (1, -1):
    a.plot(s * v, s * (c["Fc"] + c["b"] * v) + c["offset"], color=O, lw=2)
a.set(title="摩擦トルク（青: 実測、橙: 近似）", xlabel="出力軸速度 [rad/s]", ylabel="トルク [Nm]")
D = ident.load("T6S_*_noload_*.csv"); q, w, _ = ident.sim(D, x); a = ax[0, 1]
i = np.where(D["seg"] == "step+0.10/0.1")[0]; i = np.arange(i[0] - 5, i[0] + 100); t = (D["t"][i] - D["t"][i[5]]) * 1e3; q0 = D["fb_pos"][0]
a.plot(t, D["fb_pos"][i] - q0, color=B, lw=2, label="実測"); a.plot(t, q[i] - q0, "--", color=O, lw=2, label="モデル"); a.legend(frameon=False)
a.set(title="+0.1 rad ステップ応答（Kp 20、Kd 0.5）", xlabel="時間 [ms]", ylabel="位置 [rad]")
u = D["cmd_kp"] * (D["cmd_pos"] - D["fb_pos"]) + D["cmd_kd"] * (D["cmd_vel"] - D["fb_vel"]); a = ax[1, 1]
a.plot(t, u[i], color=B, lw=2, label="PD 式から計算"); a.plot(t, D["fb_tau"][i], color=O, lw=2, label="モータの報告値"); a.legend(frameon=False)
a.set(title="同じステップでのトルク", xlabel="時間 [ms]", ylabel="トルク [Nm]")
D = ident.load("T6F_*_noload_*.csv"); q = ident.sim(D, x)[0]; F, M, S = [], [], []
for s in dict.fromkeys(D["seg"]):
    h = float(s[3:]); k = np.where(D["seg"] == s)[0]; tt = D["t"][k]; m = tt > tt[0] + 1 / h
    H = lambda y: complex(*np.linalg.lstsq(np.stack([np.sin(2 * np.pi * h * tt[m]), np.cos(2 * np.pi * h * tt[m]), 1 + 0 * tt[m]], 1), y[k][m], rcond=None)[0][:2])
    F.append(h); M.append(np.degrees(np.angle(H(D["fb_pos"]) / H(D["cmd_pos"])))); S.append(np.degrees(np.angle(H(q) / H(D["cmd_pos"]))))
a = ax[1, 0]; a.semilogx(F, M, "o-", color=B, lw=2, label="実測"); a.semilogx(F, S, "s--", color=O, lw=2, label="モデル"); a.legend(frameon=False)
a.set_xticks(F, [f"{h:g}" for h in F]); a.minorticks_off(); a.set(title="±0.1 rad 正弦波の位相", xlabel="周波数 [Hz]", ylabel="位相 [度]")
f.tight_layout(); f.savefig(ident.HERE / "summary.png", dpi=120)
