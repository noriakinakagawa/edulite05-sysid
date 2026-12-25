#!/usr/bin/env python3
"""EduLite 05 bench identification runner. Prints the plan only, unless --execute is given."""
import argparse
import csv
import gc
import json
import math
import os
import signal
import struct
import sys
import time

from edulite import FAULTS, HOST, P, CanBus, Motor, SimBus, pack_cmd, parse_fb

HERE = os.path.dirname(os.path.abspath(__file__))
CAN_TIMEOUT_S = 0.1  # motor-side watchdog
OFF_GRACE_S = 0.3  # the motor is silent for a while when disabled at speed
OFF_BAD_READS = 3  # drive off: consecutive over-limit speed reads needed to abort (the first one can be garbage)
MAX_STALL_S = 0.03  # longest tolerated host stall; the motor holds the last command meanwhile
FIELDS = ("t motor_id cmd_pos cmd_vel cmd_kp cmd_kd cmd_tau fb_pos fb_vel fb_tau fb_temp "
          "ext_pos ext_tau bus_v bus_i rtt_ms seg").split()


def seq(parts):
    """parts: [(name, duration, f(tau, s0) -> (dpos, vel, kp, kd, tau))]; positions relative to start."""
    ends, t = [], 0.0
    for n, d, f in parts:
        ends.append((t, t + d, n, f))
        t += d
    return t, ends


def T0(a):  # free: zero torque; communication delay (T1) and sensor noise
    return seq([("free", a.duration or 5.0, lambda t: (0, 0, 0, 0, 0))])


def T3B(a):  # breakaway: slow torque ramps, each ended early once the shaft moves
    parts = []
    for i in range(3):
        for s in (1, -1):
            parts += [(f"ramp{'+' if s > 0 else '-'}{i}", a.tau / 0.2, lambda t, s=s: (0, 0, 0, 0, s * 0.2 * t)),
                      ("rest", 0.7, lambda t: (0, 0, 0, 0.3, 0))]
    return seq(parts)


def T3(a):  # steady speeds, velocity damping only (Kp = 0)
    parts = []
    n = 15
    speeds = [0.5 * (a.vmax / 0.5) ** (i / (n - 1)) for i in range(n)]
    for w in speeds:
        for s in (1, -1):
            parts += [(f"v{s * w:+.3f}", 3.0, lambda t, v=s * w: (0, v * min(1, t / 0.3), 0, a.kd, 0)),
                      ("rest", 0.6, lambda t, v=s * w: (0, v * max(0, 1 - t / 0.4), 0, a.kd, 0))]
    return seq(parts)


def T3L(a):  # low speeds: position ramp there and back
    parts = []
    for w in (0.05, 0.1, 0.2, 0.4):
        d = 3.0
        parts += [(f"p{w:+.2f}", d, lambda t, w=w: (w * t, w, a.kp, a.kd, 0)),
                  (f"p{-w:+.2f}", d, lambda t, w=w, d=d: (w * (d - t), -w, a.kp, a.kd, 0))]
    return seq(parts)


def T4(a):  # torque chirp 0.5-30 Hz about a weak centring spring
    d, f0, f1 = a.duration or 40.0, 0.5, 30.0
    k = math.log(f1 / f0)
    return seq([("chirp", d, lambda t: (0, 0, a.kp, a.kd,
                a.tau * min(1, t) * math.sin(2 * math.pi * f0 * d / k * (math.exp(t / d * k) - 1))))])


def T6S(a):  # position steps
    parts = [("hold", 0.5, lambda t: (0, 0, a.kp, a.kd, 0))]
    for A in [x for x in (0.05, 0.1, 0.3) if x <= a.amp + 1e-9]:
        for s in (A, 0, -A, 0):
            parts.append((f"step{s:+.2f}/{A:g}", 0.8, lambda t, s=s: (s, 0, a.kp, a.kd, 0)))
    return seq(parts)


def T6F(a):  # position sines 0.5-10 Hz
    parts = []
    for f in (0.5, 1, 2, 3, 5, 7, 10):
        d = max(2.0, 4 / f)
        d = round(d * f) / f
        parts += [(f"sin{f:g}", d, lambda t, f=f: (a.amp * math.sin(2 * math.pi * f * t),
                                                 a.amp * 2 * math.pi * f * math.cos(2 * math.pi * f * t) * a.velff,
                                                 a.kp, a.kd, 0))]
    return seq(parts)


def T4C(a):  # coast-down: spin up, then drive off ("off") or zero-torque command ("zero")
    parts = []
    for i in range(2):
        for s in (1, -1):
            for kind in ("off", "zero"):
                v = s * a.vmax
                parts += [(f"spin{v:+g}", 1.5, lambda t, v=v: (0, v * min(1, t / 0.5), 0, a.kd, 0)),
                          ("pre", 0.02, lambda t: (0, 0, 0, 0, 0)),
                          (f"{kind}{v:+g}/{i}", 3.5, lambda t: (0, 0, 0, 0, 0)),
                          ("rest", 0.3, lambda t: (0, 0, 0, 0.02, 0))]
    return seq(parts)


def T5(a):  # no-load speed: reference above the reachable speed, both directions
    parts = []
    for s in (1, -1):
        v = s * a.vmax
        parts += [(f"max{v:+g}", 4.0, lambda t, v=v: (0, v * min(1, t / 2), 0, a.kd, 0)),
                  ("rest", 2.0, lambda t, v=v: (0, v * max(0, 1 - t / 1.5), 0, a.kd, 0))]
    return seq(parts)


# name: (function, description, defaults, limits: speed rad/s, torque Nm, travel rad (None = free rotation))
TESTS = {
    "T0": (T0, "zero torque: delay (T1), noise", {}, (2, 0.5, 1)),
    "T3B": (T3B, "breakaway torque ramps", dict(tau=0.6), (6, 1.0, None)),
    "T3L": (T3L, "low-speed friction, position ramps", dict(kp=20, kd=0.5), (4, 2.0, 2.5)),
    "T3": (T3, "steady-speed friction", dict(kd=0.3, vmax=15), (20, 2.5, None)),
    "T4": (T4, "torque chirp, inertia", dict(kp=2, kd=0.02, tau=0.6), (25, 2.5, 4)),
    "T4C": (T4C, "coast-down, inertia from friction", dict(kd=0.3, vmax=10), (15, 2.5, None)),
    "T5": (T5, "no-load speed", dict(kd=0.3, vmax=27), (28, 3.0, None)),
    "T6S": (T6S, "PD position steps", dict(kp=20, kd=0.5, amp=0.1), (15, 3.0, 0.5)),
    "T6F": (T6F, "PD position sines", dict(kp=20, kd=0.5, amp=0.1, velff=0), (15, 4.0, 1.0)),
}


class Abort(Exception):
    pass


def run(bus, a, rate=500, out=None):
    fn, desc, _, _ = TESTS[a.test]
    total, segs = fn(a)
    vlim, tlim, xlim = a.vlim, a.tlim, a.xlim
    m = Motor(bus, a.id)
    rows, reason, stopflag, stalls, bad, nbad = [], "completed", [], [], [], 0
    old = {s: signal.signal(s, lambda *_: stopflag.append(1)) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    meta = dict(test=a.test, description=desc, motor_id=a.id, rate_hz=rate, args={k: getattr(a, k) for k in
                ("kp", "kd", "tau", "vmax", "amp", "velff")}, limits=dict(speed=vlim, torque=tlim, travel=xlim, temp=a.maxtemp))
    stopped = None
    gc.collect()
    gc.disable()  # collections pause the loop
    try:
        if not m.stop():
            raise Abort("motor does not answer the stop frame")
        meta["bus_v_start"] = bus_v = m.read(0x701C)
        if not 15 < bus_v < 60:
            raise Abort(f"bus voltage {bus_v:.1f} V")
        m.write(0x7005, 0, "<B")  # operation (MIT-like) mode
        m.write(0x7028, int(CAN_TIMEOUT_S * 20000), "<I")
        m.write(0x700B, a.tlim)
        f = m.enable()
        if f is None:
            raise Abort("no reply to enable")
        s = parse_fb(*f)
        if s["fault"]:
            raise Abort("fault at enable")
        p0 = s["pos"]
        x, prev, miss, k, dt = 0.0, p0, 0, 0, 1 / rate
        t0 = bus.now() + dt
        skip, i, seg_x, off, off_ok, off_t = 0.0, 0, 0.0, False, False, 0.0
        while True:
            late = bus.now() - (t0 + k * dt)
            if late > dt / 2:  # stalled: skip the lost cycles, never burst to catch up
                stalls.append((round(k * dt, 4), round(late * 1e3, 2)))
                if late > MAX_STALL_S:
                    raise Abort(f"host stalled {late * 1e3:.0f} ms")
                k += math.ceil(late / dt)
            t = k * dt + skip
            while i < len(segs) and t >= segs[i][1] - 1e-9:
                i += 1
                seg_x = x
            if i >= len(segs):
                break
            ts, te, name, f = segs[i]
            if off and not name.startswith("off"):
                if m.enable() is None:
                    raise Abort("no reply to re-enable")
                off = False
            if name.startswith("off") and not off:
                off, off_ok, off_t = True, False, t
            dpos, vel, kp, kd, tau = f(t - ts)
            pred = kp * (dpos - x) + kd * (vel - s["vel"]) + tau
            if abs(pred) > tlim * 1.1:  # the motor itself clips at tlim (0x700B)
                raise Abort(f"predicted torque {pred:.2f} Nm")
            tgt = (p0 + dpos + P) % (2 * P) - P
            if kp and abs(p0 + dpos) > P - 0.2:
                raise Abort("target near the +-12.57 rad wrap; re-centre the shaft first")
            bus.wait_until(t0 + k * dt)
            from_motor = None
            ask_v = k % 25 == 12
            while bus.recv(bus.now() + 2e-5) is not None:  # drop stale replies
                pass
            ts_send = bus.now()
            idx = None
            if off and not off_ok:  # repeat the stop frame until reset mode is confirmed
                bus.send(4 << 24 | HOST << 8 | a.id, bytes(8))
            elif off:  # then alternate speed and position reads
                idx = 0x701B if k % 2 else 0x7019
                bus.send(17 << 24 | HOST << 8 | a.id, struct.pack("<HHI", idx, 0, 0))
            else:
                bus.send(*pack_cmd(a.id, tgt if kp else 0.0, vel, kp, kd, tau))
            end = ts_send + dt - 4e-4
            while (r := bus.recv(end)) is not None:
                if idx and r[0] is not None and r[0] >> 24 == 17 and struct.unpack_from("<H", r[1])[0] == idx:
                    val = struct.unpack_from("<f", r[1], 4)[0]
                    if idx == 0x701B:
                        nbad = nbad + 1 if not abs(val) <= vlim else 0
                        if 0 < nbad < OFF_BAD_READS:  # recorded as missing
                            bad.append((round(ts_send - t0, 4), round(val, 2)))
                            break
                    from_motor = (bus.now(), {**s, ("vel" if idx == 0x701B else "pos"): val, "tau": 0.0})
                    break
                if not idx and r[0] is not None and r[0] >> 24 == 2 and r[0] >> 8 & 0xFF == a.id:
                    from_motor = (bus.now(), parse_fb(*r))
                    break
            k += 1
            if from_motor is None:
                miss += 1
                if off and not off_ok:
                    if t - off_t > OFF_GRACE_S:
                        raise Abort("disable not confirmed")
                elif miss >= 5:
                    raise Abort("5 consecutive replies missing")
                rows.append([ts_send - t0, a.id, p0 + dpos if kp else "", vel, kp, kd, tau, "", "", "", "",
                             "", "", bus_v, "", "", name])
                continue
            miss = 0
            s = from_motor[1]
            d = (s["pos"] - prev + P) % (2 * P) - P
            x, prev = x + d, s["pos"]
            rows.append([ts_send - t0, a.id, p0 + dpos if kp else "", vel, kp, kd, tau, p0 + x, s["vel"], s["tau"],
                         s["temp"], "", "", bus_v, "", (from_motor[0] - ts_send) * 1e3, name])
            if s["fault"]:
                raise Abort("fault: " + ",".join(n for b, n in FAULTS.items() if s["fault"] >> b & 1))
            if off and s["mode"] == 0:
                off_ok = True
            elif s["mode"] != 2:
                raise Abort(f"left run mode ({s['mode']})")
            if abs(s["vel"]) > vlim:
                raise Abort(f"speed {s['vel']:.1f} rad/s")
            if abs(s["tau"]) > tlim * 1.05:
                raise Abort(f"torque {s['tau']:.2f} Nm")
            if s["temp"] > a.maxtemp:
                raise Abort(f"temperature {s['temp']:.1f} C")
            if xlim and abs(x) > xlim:
                raise Abort(f"travel {x:.2f} rad")
            if stopflag:
                raise Abort("interrupted")
            if name.startswith("ramp") and abs(x - seg_x) > 0.15:  # moved: go to rest
                skip += te - t
            if ask_v:
                f17 = m._req(17, b"\x1c\x70" + bytes(6), 17, max(1e-4, t0 + k * dt - 2e-4 - bus.now()))
                if f17:
                    bus_v = struct.unpack_from("<f", f17[1], 4)[0]
    except (Abort, RuntimeError, OSError) as e:
        reason = f"{type(e).__name__}: {e}"
    finally:
        stopped = m.stop()
        gc.enable()
        for sg, h in old.items():
            signal.signal(sg, h)
    meta.update(result=reason, stop_confirmed=stopped, samples=len(rows), lost_replies=sum(r[7] == "" for r in rows), host_stalls_s_ms=stalls,
                discarded_speed_reads=bad)
    if stopped:
        try:
            meta["bus_v_end"] = m.read(0x701C)
        except (RuntimeError, OSError):
            pass
    if out and rows:
        base = os.path.join(out, f"{a.test}_{a.id}_{a.cond}_{time.strftime('%Y%m%d-%H%M%S')}")
        with open(base + ".csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(FIELDS)
            w.writerows([f"{v:.6g}" if isinstance(v, float) else v for v in r] for r in rows)
        meta.update(notes=a.notes, firmware=a.firmware, load=a.load)
        with open(base + ".yaml", "w") as fh:
            fh.writelines(f"{k}: {json.dumps(v, ensure_ascii=False)}\n" for k, v in meta.items())
        meta["file"] = base + ".csv"
    return meta, rows


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("test", choices=TESTS)
    ap.add_argument("--execute", action="store_true", help="really drive the motor")
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--iface", default="can0")
    ap.add_argument("--id", type=int, default=127)
    for n in ("kp", "kd", "tau", "vmax", "amp", "velff", "duration", "vlim", "tlim", "xlim"):
        ap.add_argument("--" + n, type=float)
    ap.add_argument("--maxtemp", type=float, default=60)
    for n, d in (("cond", "noload"), ("notes", ""), ("firmware", ""), ("load", "none")):
        ap.add_argument("--" + n, default=d)
    return ap


def resolve(a):
    _, _, dflt, lim = TESTS[a.test]
    for n in ("kp", "kd", "tau", "vmax", "amp", "velff"):
        if getattr(a, n) is None:
            setattr(a, n, dflt.get(n, 0.0))
    for n, v in zip(("vlim", "tlim", "xlim"), lim):
        if getattr(a, n) is None:
            setattr(a, n, v)
    if a.tlim > 6 or a.tau > 6:
        sys.exit("torque above the 6 Nm rating")
    return a


def main():
    a = resolve(parser().parse_args())
    total, segs = TESTS[a.test][0](a)
    print(f"{a.test}: {TESTS[a.test][1]}\n  {'SIM' if a.sim else a.iface} id={a.id}  {total:.1f} s, {len(segs)} segments"
          f"\n  kp={a.kp} kd={a.kd} tau={a.tau} vmax={a.vmax} amp={a.amp}"
          f"\n  abort: speed>{a.vlim} rad/s, torque>{a.tlim} Nm, travel>{a.xlim} rad, temp>{a.maxtemp} C; motor watchdog {CAN_TIMEOUT_S} s")
    if not (a.execute or a.sim):
        return print("plan only (add --execute to run)")
    meta, _ = run(SimBus() if a.sim else CanBus(a.iface), a, out=None if a.sim else os.path.join(HERE, "data"))
    print(json.dumps(meta, indent=1, ensure_ascii=False))
    sys.exit(0 if meta["result"] == "completed" and meta["stop_confirmed"] else 1)


if __name__ == "__main__":
    main()
