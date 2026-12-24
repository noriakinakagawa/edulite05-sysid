"""Coast-down figure: drive disabled vs zero-torque command."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import ident
plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "DejaVu Sans"], "axes.grid": True, "grid.color": "#e8e8e6",
                     "axes.spines.top": False, "axes.spines.right": False})
D = ident.load("T4C_*.csv")
f, a = plt.subplots(figsize=(8, 4.2))
for kind, c, lab, at in (("off", "#2a78d6", "駆動オフ", (0.22, 0.6)), ("zero", "#eb6834", "トルク 0 を指令", (1.25, 6))):
    for s in [s for s in dict.fromkeys(D["seg"]) if s.startswith(kind)]:
        i = np.where((D["seg"] == s) & D["ok"])[0]
        a.plot(D["t"][i] - D["t"][np.where(D["seg"] == s)[0][0]], abs(D["fb_vel"][i]), color=c, lw=1.5)
    a.annotate(lab, at, color="#333")
a.set(xlim=(0, 3.5), ylim=(0, 10.5), xlabel="切り替えからの時間 [s]", ylabel="速さ [rad/s]", title="10 rad/s からの減速（正逆 2 回ずつ）")
f.tight_layout(); f.savefig(ident.HERE / "coast.png", dpi=120)
