import struct
import unittest
from edulite import SimBus, pack_cmd, parse_fb, dec
from run import TESTS, parser, resolve, run


def go(test, bus=None, *extra):
    bus = bus or SimBus()
    meta, rows = run(bus, resolve(parser().parse_args([test, *extra])))
    return bus, meta, rows


class BadSpeed(SimBus):
    """The first n drive-off speed reads return garbage, as seen on the real motor (276.8 rad/s)."""
    def __init__(self, n):
        super().__init__()
        self.n = n

    def recv(self, deadline):
        f = super().recv(deadline)
        if f and self.n and f[0] >> 24 == 17 and f[1][:2] == b"\x1b\x70":
            self.n -= 1
            f = (f[0], f[1][:4] + struct.pack("<f", 276.8))
        return f


class T(unittest.TestCase):
    def test_encoding(self):
        cid, d = pack_cmd(127, 0, 0, 20, 0.5, 1.0)
        self.assertEqual((cid >> 24, cid & 255), (1, 127))
        self.assertAlmostEqual(dec(cid >> 8 & 0xFFFF, 6), 1.0, 3)
        self.assertAlmostEqual(struct.unpack(">4H", d)[2] / 65535 * 500, 20, 1)
        fb = parse_fb(0x2007FFD, bytes.fromhex("a6f17fff7fff0118"))  # frame captured from the motor
        self.assertAlmostEqual(fb["pos"], 3.8246, 3)
        self.assertEqual((fb["temp"], fb["mode"], fb["fault"]), (28.0, 0, 0))

    def test_all_complete_and_stop(self):
        for t in TESTS:
            bus, m, rows = go(t)
            print(t, m["result"], len(rows), "max|v|=%.1f max|tau|=%.2f" % (max(abs(r[8]) for r in rows if r[8] != ""), max(abs(r[9]) for r in rows if r[9] != "")))
            self.assertEqual(m["result"], "completed", t)
            self.assertTrue(m["stop_confirmed"]); self.assertEqual(bus.mode, 0)

    def test_aborts_stop_motor(self):
        for bus, word in ((SimBus(runaway=True), "Abort"), (SimBus(drop_after=1.0), "missing")):
            b, m, _ = go("T0", bus)
            self.assertIn(word, m["result"]); self.assertEqual(b.mode, 0); self.assertEqual(b.log[-1] in (4, 17), True)

    def test_host_stall(self):
        b, m, rows = go("T3L", SimBus(stall=(1.0, 0.012)))
        self.assertEqual((m["result"], len(m["host_stalls_s_ms"])), ("completed", 1)); self.assertEqual(b.mode, 0)
        self.assertTrue(all(y[0] - x[0] > 0.0015 for x, y in zip(rows, rows[1:])))
        b, m, _ = go("T3L", SimBus(stall=(1.0, 0.05)))
        self.assertIn("stalled", m["result"]); self.assertEqual(b.mode, 0)

    def test_bad_speed_reads_when_off(self):
        for n, word in ((1, "completed"), (3, "Abort: speed")):
            b, m, rows = go("T4C", BadSpeed(n))
            self.assertIn(word, m["result"]); self.assertEqual(b.mode, 0); self.assertEqual(len(m["discarded_speed_reads"]), min(n, 2))
        self.assertTrue(all(abs(r[8]) < 15 for r in rows[:-1] if r[8] != ""))

    def test_temperature_abort(self):
        _, m, _ = go("T0", None, "--maxtemp", "20")
        self.assertIn("temperature", m["result"])


unittest.main()
