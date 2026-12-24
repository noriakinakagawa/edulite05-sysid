"""Supply power of one EduLite 05 from an INA228 on the supply input: rail off / powered but disabled / enabled at zero torque.

The INA228 also sees the Raspberry Pi, so every state runs the same loop and the motor's share is a difference.
States alternate quickly so that drift of the Raspberry Pi's own draw cancels.
"""
import csv
import statistics as st
import subprocess
import time

from edulite import CanBus, Motor, pack_cmd, parse_fb

rows, m = [], None


def reg(n):
    o = subprocess.run(["i2ctransfer", "-y", "5", "w1@0x40", hex(n), "r3"], capture_output=True, text=True, check=True)
    return int.from_bytes(bytes(int(x, 16) for x in o.stdout.split()), "big") >> 4


def vi():
    """INA228 on i2c-5 (0x40), 0.5 mOhm shunt: volts, amps."""
    s = reg(4)
    s -= (1 << 20) if s & 0x80000 else 0
    return reg(5) * 195.3125e-6, s * 312.5e-9 / 0.5e-3


def rail(on):
    """Motor supply switch (GPIO22). Off returns the pin to its idle state: input with pull-down."""
    subprocess.run(["pinctrl", "set", "22", *(("op", "dh") if on else ("ip", "pd"))], check=True)
    time.sleep(2.0 if on else 0.7)
    s = subprocess.run(["pinctrl", "get", "23"], capture_output=True, text=True).stdout
    if ("| hi" in s) != on:
        raise RuntimeError(f"motor supply state (GPIO23) is not {'high' if on else 'low'}: {s.strip()}")


def state_now(want):
    """Confirm the motor's mode with fresh replies (stale ones are dropped first)."""
    end = m.bus.now() + 0.1
    while m.bus.now() < end:
        while m.bus.recv(m.bus.now() + 1e-3) is not None:
            pass
        f = m._req(26, bytes([0, 0xC4]) + bytes(6), 2, 0.02)  # version query: changes nothing
        s = parse_fb(*f) if f else None
        if s and s["mode"] == want:
            break
    else:
        raise RuntimeError(f"mode {want} not confirmed: {s}")
    if s["fault"] or abs(s["vel"]) > 0.5 or s["temp"] > 60:
        raise RuntimeError(f"unexpected state {s}")
    return s


def measure(kind, cyc, state, sec):
    """No CAN traffic while sampling, so the Raspberry Pi does the same work in every state."""
    want = {"off": None, "disabled": 0, "enabled": 2}[state]
    if want is not None:
        a = state_now(want)
    t0, part = time.perf_counter(), []
    while (t := time.perf_counter() - t0) < sec:
        v, i = vi()
        if not 21 < v < 28:
            raise RuntimeError(f"rail {v:.2f} V")
        if t > 0.3:  # skip the transient
            part.append([kind, cyc, state, t, v, i])
    s = {}
    if want is not None:
        s = state_now(want)
        d = abs((s["pos"] - a["pos"] + 12.57) % 25.14 - 12.57)
        if d > 0.02:
            raise RuntimeError(f"shaft moved {d:.3f} rad")
    rows.extend(r + [s.get("vel", ""), s.get("tau", ""), s.get("temp", "")] for r in part)


def start():
    global m
    bus = CanBus("can0")
    m = Motor(bus)
    if m._req(0, bytes(8), 0, 0.2) is None or not m.stop():
        raise RuntimeError("motor 127 not ready on can0")
    m.write(0x7005, 0, "<B")
    m.write(0x7028, 60000, "<I")  # 3 s motor-side watchdog (no traffic for 1.5 s while sampling)
    m.write(0x700B, 0.5)
    bus.send(4 << 24 | 0xFD << 8 | 127, bytes(8))
    return bus


try:
    for c in range(6):  # rail off -> powered but disabled
        measure("rail", c, "off", 1.8)
        rail(True)
        bus = start()
        measure("rail", c, "disabled", 1.8)
        if c < 5:
            m = None
            rail(False)
    for c in range(14):  # disabled -> enabled
        measure("enable", c, "disabled", 1.5)
        if m.enable() is None:
            raise RuntimeError("no reply to enable")
        bus.send(*pack_cmd(127, 0, 0, 0, 0, 0))
        measure("enable", c, "enabled", 1.5)
        if not m.stop():
            raise RuntimeError("stop not confirmed")
    print("completed")
except BaseException as e:
    print("ABORT", type(e).__name__, e)
finally:
    if m:
        print("stop confirmed:", m.stop())
    rail(False)
    print(subprocess.run(["pinctrl", "get", "22,23"], capture_output=True, text=True).stdout.strip())
out = f"data/PWR_127_idle_{time.strftime('%Y%m%d-%H%M%S')}.csv"
with open(out, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow("block cycle state t bus_v bus_i fb_vel fb_tau fb_temp".split())
    w.writerows(rows)
print(out)
for kind, a, b in (("rail", "off", "disabled"), ("enable", "disabled", "enabled")):
    def mp(s):
        return [st.mean(r[4] * r[5] for r in rows if r[:3] == [kind, c, s]) for c in sorted({r[1] for r in rows if r[0] == kind and r[2] == b})]
    A, B = mp(a), mp(b)
    d = [y - x for x, y in zip(A, B)]
    if len(d) > 1:
        print(f"{a} {st.mean(A):.3f} W -> {b} {st.mean(B):.3f} W: difference {st.mean(d):.3f} W, standard error {st.stdev(d) / len(d) ** .5:.3f}, n={len(d)}", [round(x, 2) for x in d])
e = [r for r in rows if r[2] == "enabled"]
if e:
    print(f"enabled: |v|max {max(abs(r[6]) for r in e):.3f} rad/s, |tau| max {max(abs(r[7]) for r in e):.4f} Nm, {e[0][8]}-{e[-1][8]} C, V {st.mean(r[4] for r in e):.3f}")
