"""RobStride EduLite 05: private CAN protocol (raw SocketCAN) and a simulated motor.

Ranges are from the EL05 manual, protocol tables of sections 4.1.2/4.1.3 (torque is +-6 Nm;
the English sample code says +-5.5 and a third-party wiki +-120, both contradict the tables).
"""
import math
import socket
import struct
import time

P, V, KP, KD, T = 12.57, 50.0, 500.0, 5.0, 6.0
HOST = 0xFD
FAULTS = {0: "undervoltage", 1: "overcurrent", 2: "overtemperature", 3: "encoder", 4: "stall", 5: "uncalibrated"}


def enc(x, lo, hi):
    return int(round((min(max(x, lo), hi) - lo) / (hi - lo) * 65535))


def dec(u, hi):
    return u / 65535 * 2 * hi - hi


def pack_cmd(mid, pos, vel, kp, kd, tau):
    d = struct.pack(">4H", enc(pos, -P, P), enc(vel, -V, V), enc(kp, 0, KP), enc(kd, 0, KD))
    return 1 << 24 | enc(tau, -T, T) << 8 | mid, d


def parse_fb(cid, d):
    p, v, t, temp = struct.unpack(">4H", d)
    return dict(pos=dec(p, P), vel=dec(v, V), tau=dec(t, T), temp=temp / 10,
                fault=cid >> 16 & 0x3F, mode=cid >> 22 & 3)


class CanBus:
    def __init__(self, ifname):
        self.s = socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
        self.s.bind((ifname,))

    now = staticmethod(time.perf_counter)

    def send(self, cid, data):
        self.s.send(struct.pack("=IB3x8s", cid | 0x80000000, 8, data))

    def recv(self, deadline):
        r = deadline - self.now()
        if r <= 0:
            return None
        self.s.settimeout(r)
        try:
            i, n, d = struct.unpack("=IB3x8s", self.s.recv(16))
        except (socket.timeout, BlockingIOError):
            return None
        return (i & 0x1FFFFFFF, d) if i & 0x80000000 and not i & 0x20000000 else (None, d)

    def wait_until(self, t):
        r = t - self.now()
        if r > 4e-4:
            time.sleep(r - 3e-4)
        while self.now() < t:
            pass


class SimBus:
    """Virtual clock, rigid rotor with Coulomb + viscous friction. For tests only."""

    def __init__(self, J=0.004, fc=0.15, b=0.01, fs=0.2, drop_after=None, runaway=False, stall=None):
        self.stall = stall  # (time, duration): host freeze
        self.J, self.fc, self.b, self.fs = J, fc, b, fs
        self.t = self.pos = self.vel = self.trq = 0.0
        self.busy = -1.0  # silent after a disable at speed, as the real motor
        self.cmd = (0, 0, 0, 0, 0)
        self.mode, self.q, self.par = 0, [], {}
        self.drop_after, self.runaway, self.log = drop_after, runaway, []

    def now(self):
        return self.t

    def step(self, t):
        while self.t < t - 1e-12:
            h = min(5e-5, t - self.t)
            p, v, kp, kd, ff = self.cmd
            u = kp * (p - self.pos) + kd * (v - self.vel) + ff if self.mode == 2 else 0.0
            if self.runaway and self.mode == 2:
                u = 3.0
            self.trq = u = min(max(u, -T), T)
            if self.vel == 0 and abs(u) <= self.fs:
                a = 0.0
            else:
                s = math.copysign(1, self.vel if self.vel else u)
                a = (u - s * self.fc - self.b * self.vel) / self.J
            nv = self.vel + a * h
            self.vel = 0.0 if self.vel * nv < 0 else nv
            self.pos += self.vel * h
            self.t += h

    def wait_until(self, t):
        if self.stall and t > self.stall[0]:
            t, self.stall = t + self.stall[1], None
        self.step(t)

    def send(self, cid, d):
        self.log.append(cid >> 24)
        k, mid = cid >> 24, cid & 0xFF
        if self.drop_after is not None and self.t > self.drop_after:
            if k == 4:
                self.mode = 0
            return
        if k == 1:
            p, v, kp, kd = struct.unpack(">4H", d)
            self.cmd = (dec(p, P), dec(v, V), kp / 65535 * KP, kd / 65535 * KD, dec(cid >> 8 & 0xFFFF, T))
        elif k == 3:
            self.mode = 2
        elif k == 4:
            if self.mode == 2 and abs(self.vel) > 1:
                self.busy = self.t + 0.05
            self.mode = 0
        elif k == 18:
            self.par[struct.unpack_from("<H", d)[0]] = d[4:]
        elif k == 17:
            i = struct.unpack_from("<H", d)[0]
            val = self.par.get(i, struct.pack("<f", 20.25) if i == 0x701C else bytes(4))
            if i in (0x701B, 0x7019):
                val = struct.pack("<f", self.vel if i == 0x701B else (self.pos + P) % (2 * P) - P)
            self.q.append((self.t + 4e-4, (17 << 24 | mid << 8 | HOST, d[:4] + val)))
            return
        if self.t < self.busy:
            return
        pw = (self.pos + P) % (2 * P) - P
        fb = struct.pack(">4H", enc(pw, -P, P), enc(self.vel, -V, V), enc(self.trq, -T, T), 280)
        self.q.append((self.t + 4e-4, (2 << 24 | self.mode << 22 | mid << 8 | HOST, fb)))

    def recv(self, deadline):
        if self.q and self.q[0][0] <= deadline:
            t, f = self.q.pop(0)
            self.step(t)
            return f
        self.step(deadline)
        return None


class Motor:
    def __init__(self, bus, mid=127):
        self.bus, self.id = bus, mid

    def _req(self, kind, data, want, to=0.05):
        self.bus.send(kind << 24 | HOST << 8 | self.id, data)
        end = self.bus.now() + to
        while (f := self.bus.recv(end)) is not None:
            if f[0] is not None and f[0] >> 24 == want and f[0] >> 8 & 0xFF == self.id:
                if want != 17 or f[1][:2] == data[:2]:
                    return f
        return None

    def read(self, idx, fmt="<f"):
        f = self._req(17, struct.pack("<HHI", idx, 0, 0), 17)
        if f is None or f[0] >> 16 & 0xFF:
            raise RuntimeError(f"read {idx:#x} failed")
        return struct.unpack_from(fmt, f[1], 4)[0]

    def write(self, idx, val, fmt="<f"):
        """RAM only (type 18); lost at power-off. Verified by reading back."""
        self._req(18, struct.pack("<HH", idx, 0) + struct.pack(fmt, val).ljust(4, b"\0"), 2)
        got = self.read(idx, fmt)
        if abs(got - val) > 1e-4 * max(1, abs(val)):
            raise RuntimeError(f"write {idx:#x}: wanted {val}, read {got}")

    def enable(self):
        return self._req(3, bytes(8), 2)

    def stop(self):
        """Repeat the stop frame until the motor reports reset mode."""
        for _ in range(20):
            try:
                f = self._req(4, bytes(8), 2, 0.02)
            except OSError:
                f = None
                time.sleep(0.01)
            if f and parse_fb(*f)["mode"] == 0:
                return True
        return False
