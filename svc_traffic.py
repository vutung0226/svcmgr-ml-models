"""S3 / S4 models of svc-insights (0.8.0; standard models of svc_ml.py since 0.10.0), stdlib only.

S4 traffic trend per service / far end (records of svc_traffic, one per object every 300 s). Baseline = EWMA of the
total packets/s per slot (weekday / weekend x hour of day).
  silent service   Flatline: no packets for silent_n samples while this hour usually carries traffic, object not down
  traffic step     Page-Hinkley (two-sided) on r = log(packets/s / baseline): tolerated change
                   delta = 0.75 log(step_x), alarm at lambda = log(step_x); step_x 4: x10 found in 2 samples, x4 in 4,
                   x3 in ~24 (2 h) (0.10.0, was a fixed ratio step_x for 2 samples; simulated 300 services, held-out seed:
                   steps found 86/267 vs 76/267, false 15.0 vs 17.3 a day)
  one-way traffic  rx stopped while tx goes on (or the reverse); the object normally receives / sends (EWMA of the
                   rx share)
  errors high      CUSUM on the error ratio (error packets / packets) over its learned normal (EWMA)
  Per object: 48 slots x (float32 mean + uint16 count) + a few floats, ~0.5 KB in Python. An anomalous sample
  is not learned. Objects not seen for 7 days are dropped.

S3 svcCmm errors (records of svc_ts_error: ts, code, count, detail, object):
  new error        rare-state: a code never seen on this switch after the first day
  error burst      EWMA: count in the current hour above the hourly EWMA + k * sqrt(mean) (and >= err_min)
  Per code ~0.1 KB, at most MAX_CODES codes.
"""
import math
import time
from array import array

from svc_ml import cusum, ewma, flatline, page_hinkley

SLOTS = 48                 # weekday / weekend x 24 hours (UTC)
EVID = 9                   # last samples kept for the Evidence line
MAX_OBJECTS = 5000         # 0.9.3 (was 6000): same bound as svc_models.MAX_PROFILES, flash < 1 MB a day at any scale
DROP_AFTER = 7 * 86400
MAX_CODES = 64

TRAFFIC_ADVICE = {
    "silent": "check the SAP VLANs on the access side and the MAC table of the service; traffic may have moved",
    "step-up": "check for a loop, a broadcast storm or a new heavy user on this service",
    "step-down": "check the access ports and the far end of this service; users may have lost connectivity",
    "one-way-rx": "nothing received while sending: check the far end / return path of this service",
    "one-way-tx": "nothing sent while receiving: check the access side (SAP ports, VLAN) of this service",
    "errors-high": "check the ports and the tunnel path of this service for errors (CRC, MTU, drops)",
}
ERROR_ADVICE = {
    "grm-connect-retry": "svcCmm cannot reach the Global Route Manager: check the routing processes (EVPN / VRF)",
    "sap-duplicate": "a dynamic SAP request hit an existing SAP: check the UNP / dynamic service config for overlaps",
    "delete-refused": "a delete was refused because the object is in use: remove its users first",
    "": "svcCmm reported an internal error: keep 'show log swlog' and the tech-support for the service-manager team",
}


def error_advice(code, detail=""):
    """Named code, or a generic code (function#hash) whose message says what happened."""
    if code in ERROR_ADVICE:
        return ERROR_ADVICE[code]
    if (detail or "").lower().startswith("cannot delete"):
        return ERROR_ADVICE["delete-refused"]
    return ERROR_ADVICE[""]


def slot_of(ts):
    t = time.gmtime(int(ts))
    return (24 if t.tm_wday >= 5 else 0) + t.tm_hour


def sig3(v):
    """0.9.2: 3 significant digits on flash (0.5 % at most; the step factor is 4): about half the state size."""
    if v >= 100:
        return int(float("%.3g" % v))
    return float("%.3g" % v) if v > 0 else 0


class TObj(object):
    __slots__ = ("mean", "n", "rxs", "emu", "cus", "phu", "phd", "cnt", "alert", "last", "first", "ev")

    def __init__(self, ts):
        self.mean = array("f", bytes(4 * SLOTS))
        self.n = array("H", bytes(2 * SLOTS))
        self.rxs = -1.0            # EWMA of the rx share of packets (-1 = not learned yet)
        self.emu = -1.0            # EWMA of the error ratio
        self.cus = 0.0             # CUSUM of the error ratio
        self.phu = self.phd = 0.0  # Page-Hinkley sums (up / down) of the log ratio to the baseline
        self.cnt = array("B", bytes(5))   # persistence: silent, step, one-way, errors-clear, step-clear
        self.alert = {}            # insight -> {"since", ...}
        self.last = self.first = int(ts)
        self.ev = array("f")       # last EVID total packets/s

    def dump(self):
        d = {"m": [sig3(v) for v in self.mean], "n": self.n.tolist(), "r": round(self.rxs, 4),
             "e": round(self.emu, 6), "c": round(self.cus, 6), "a": self.alert, "l": self.last, "f": self.first,
             "v": [sig3(v) for v in self.ev]}
        if self.phu or self.phd:            # 0.10.0: only while a shift is being summed
            d["u"], d["d"] = round(self.phu, 3), round(self.phd, 3)
        return d

    @classmethod
    def load(cls, d):
        o = cls(d.get("f", 0))
        if len(d.get("m", [])) == SLOTS and len(d.get("n", [])) == SLOTS:
            o.mean, o.n = array("f", d["m"]), array("H", [min(65535, max(0, int(x))) for x in d["n"]])
        o.rxs, o.emu, o.cus = float(d.get("r", -1)), float(d.get("e", -1)), float(d.get("c", 0))
        o.phu, o.phd = float(d.get("u", 0)), float(d.get("d", 0))
        o.alert = d.get("a") or {}
        o.last = int(d.get("l", o.first))
        o.ev = array("f", d.get("v", [])[-EVID:])
        return o


def traffic_oid(r):
    if "service-id" in r:
        return "service %s" % r["service-id"]
    return "far-end %s%s" % (r.get("far-end"), (" bvlan %s" % r["bvlan"]) if "bvlan" in r else "")


class Traffic(object):
    """S4. step(ts, rec, down) -> [(insight, opened: bool, info dict)]"""

    def __init__(self, silent_min=10.0, silent_n=3, step_x=4.0, step_min=50.0, step_n=2, oneway_min=10.0,
                 oneway_n=3, err_min_ratio=0.005, err_h=0.02, min_days=2.0, ph_d=0.75, ph_l=1.0):
        self.silent_min, self.silent_n = silent_min, silent_n
        self.step_x, self.step_min, self.step_n = step_x, step_min, step_n   # step_n: unused since 0.10.0
        self.ph_delta, self.ph_lambda = ph_d * math.log(step_x), ph_l * math.log(step_x)
        self.oneway_min, self.oneway_n = oneway_min, oneway_n
        self.err_min_ratio, self.err_h = err_min_ratio, err_h
        self.min_days = min_days
        self.obj = {}
        self.period = 300.0
        self.last_ts = 0

    def min_n(self):
        return max(3, int(self.min_days * 3600 / max(self.period, 1)))

    def expect(self, o, ts):
        """(mean pps, source) of this hour, or None while not learned."""
        s = slot_of(ts)
        other = (s + 24) % SLOTS
        if o.n[s] >= self.min_n():
            return o.mean[s], "weekend" if s >= 24 else "weekday"
        if o.n[other] >= self.min_n():
            return o.mean[other], "weekend" if other >= 24 else "weekday"
        return None

    def _open(self, o, name, ts, out, info):
        if name not in o.alert:
            o.alert[name] = {"since": ts}
            if "normal" in info:
                o.alert[name]["normal"] = info["normal"]
            out.append((name, True, info))

    def _close(self, o, name, ts, out, info):
        if name in o.alert:
            info = dict(info, since=o.alert.pop(name)["since"])
            out.append((name, False, info))

    def step(self, ts, r, down=False):
        out = []
        period = float(r.get("period") or 0)
        if period <= 0 or r.get("reset"):
            return out
        self.period = period
        self.last_ts = max(self.last_ts, ts)
        oid = traffic_oid(r)
        o = self.obj.get(oid)
        if o is None:
            if len(self.obj) >= MAX_OBJECTS:
                return out
            o = self.obj[oid] = TObj(ts)
        o.last = ts
        rx, tx, err = int(r.get("rx-pkts", 0)), int(r.get("tx-pkts", 0)), int(r.get("err-pkts", 0))
        pk = rx + tx
        tot = pk / period
        o.ev = (o.ev + array("f", [tot]))[-EVID:]
        exp = self.expect(o, ts)
        if exp is None:
            # an open alert keeps the baseline it was raised against: learning stops while it is open, so an
            # hour without a learned baseline must not keep it open for ever
            ref = [v["normal"] for k, v in o.alert.items() if "normal" in v]
            if ref:
                exp = (ref[0], "alert")
        info = {"object": oid, "now": round(tot, 1), "rx": round(rx / period, 1), "tx": round(tx / period, 1),
                "evidence": [round(v, 1) for v in o.ev]}
        if exp:
            info.update(normal=round(exp[0], 1), baseline=exp[1])
        anomalous = False
        # silent service: nothing at all while this hour normally carries traffic, and the object is not down
        flat = pk == 0 and bool(exp) and exp[0] >= self.silent_min and not down
        o.cnt[0] = flatline(o.cnt[0], flat)                                     # Flatline
        if flat:
            anomalous = True
            if o.cnt[0] >= self.silent_n:
                self._open(o, "silent", ts, out, info)
        else:
            if pk > 0 or down:
                self._close(o, "silent", ts, out, info)
        # traffic step (up / down): Page-Hinkley on the log ratio to this hour's baseline (0.10.0)
        if exp and pk > 0:
            ratio = (tot + 1.0) / (exp[0] + 1.0)
            r = math.log(ratio) if abs(tot - exp[0]) >= self.step_min else 0.0     # tiny services: no step
            o.phu, o.phd = page_hinkley(o.phu, o.phd, r, self.ph_delta)
            if abs(r) > self.ph_delta:
                anomalous = True                     # beyond the tolerated change: not learned
            if o.phu >= self.ph_lambda or o.phd >= self.ph_lambda:
                o.cnt[4] = 0
                name = "step-up" if o.phu >= o.phd else "step-down"
                o.phu, o.phd = min(o.phu, self.ph_lambda), min(o.phd, self.ph_lambda)   # a long step: quick clear
                if "step-up" not in o.alert and "step-down" not in o.alert:
                    self._open(o, name, ts, out, dict(info, factor=round(ratio, 1)))
            else:
                near = 0.5 <= ratio <= 2.0
                o.cnt[4] = min(255, o.cnt[4] + 1) if near else 0
                if o.cnt[4] >= 2 and ("step-up" in o.alert or "step-down" in o.alert):
                    o.phu = o.phd = 0.0
                    for name in ("step-up", "step-down"):
                        self._close(o, name, ts, out, info)
        # one-way traffic: one direction stopped while the other goes on
        oneway = None
        if rx == 0 and tx / period >= self.oneway_min and o.rxs >= 0.1:
            oneway = "one-way-rx"
        elif tx == 0 and rx / period >= self.oneway_min and 0 <= o.rxs <= 0.9:
            oneway = "one-way-tx"
        if oneway and not down:
            anomalous = True
            o.cnt[2] = min(255, o.cnt[2] + 1)
            if o.cnt[2] >= self.oneway_n:
                self._open(o, oneway, ts, out, info)
        else:
            o.cnt[2] = 0
            if rx > 0 and tx > 0:
                for name in ("one-way-rx", "one-way-tx"):
                    self._close(o, name, ts, out, info)
        if pk > 0 and not oneway:
            share = rx / float(pk)
            o.rxs = ewma(o.rxs, share, 0.05)
        # errors: CUSUM of the error ratio over its learned normal
        if pk + err >= 100:
            e = err / float(pk + err)
            mu = 0.0 if o.emu < 0 else o.emu
            kk = max(mu, 0.001)
            o.cus = cusum(o.cus, e, mu, kk)
            if o.cus >= self.err_h and e >= self.err_min_ratio:
                o.cnt[3] = 0
                self._open(o, "errors-high", ts, out, dict(info, error_ratio=round(e, 4), normal_ratio=round(mu, 4)))
            elif "errors-high" in o.alert:
                o.cnt[3] = min(255, o.cnt[3] + 1) if e < mu + kk else 0
                if o.cnt[3] >= 3:
                    o.cus = 0.0
                    self._close(o, "errors-high", ts, out, dict(info, error_ratio=round(e, 4)))
            if "errors-high" not in o.alert and o.cus < self.err_h / 2:
                o.emu = ewma(o.emu, e, 0.05)
        # learn this hour's baseline only from a normal sample
        if not anomalous and not down and not any(k in o.alert for k in ("silent", "step-up", "step-down")):
            s = slot_of(ts)
            o.n[s] = min(65535, o.n[s] + 1)
            o.mean[s] = ewma(o.mean[s], tot, 1.0 / min(o.n[s], max(3, int(3 * 3600 / self.period))))   # EWMA ~3 days
        return out

    def gone(self, ts):
        """Close the alerts of objects missing from the last 2 samples (service deleted, stats disabled):
        svc_traffic holds every object with stats, so an object that is not there has nothing to alert on."""
        out = []
        if self.period <= 0:
            return out
        for oid, o in self.obj.items():
            if o.alert and ts - o.last > 1.5 * self.period:
                for name in list(o.alert):
                    self._close(o, name, ts, out, {"object": oid, "gone": 1})
        return out

    def cleanup(self, ts):
        for oid in [k for k, o in self.obj.items() if ts - o.last > DROP_AFTER]:
            del self.obj[oid]

    def active(self):
        """[(oid, insight, since, evidence)] of the open traffic alerts."""
        return [(oid, k, v["since"], o) for oid, o in self.obj.items() for k, v in o.alert.items()]

    def dump(self):
        return {"p": self.period, "o": dict((k, o.dump()) for k, o in self.obj.items())}

    def load(self, d):
        if isinstance(d, dict):
            self.period = float(d.get("p", 300.0))
            for k, v in (d.get("o") or {}).items():
                self.obj[k] = TObj.load(v)


class ECode(object):
    __slots__ = ("mean", "hours", "cur", "hour", "total", "first", "last", "detail", "objects", "alert")

    def __init__(self, ts):
        self.mean, self.hours, self.cur, self.hour = 0.0, 0, 0, int(ts) // 3600
        self.total, self.first, self.last = 0, int(ts), int(ts)
        self.detail, self.objects, self.alert = "", [], False

    def dump(self):
        return [round(self.mean, 4), self.hours, self.cur, self.hour, self.total, self.first, self.last, self.detail,
                self.objects, int(self.alert)]

    @classmethod
    def load(cls, v):
        c = cls(v[5])
        c.mean, c.hours, c.cur, c.hour, c.total, c.first, c.last, c.detail, c.objects = v[:9]
        c.alert = bool(v[9])
        return c


class Errors(object):
    """S3. add(ts, rec) / tick(ts) -> [(insight, opened, info)]"""

    def __init__(self, k=2.5, err_min=5, learn_s=86400):
        self.k, self.err_min, self.learn_s = k, err_min, learn_s
        self.codes = {}
        self.start = 0

    def _roll(self, c, hour, out, code):
        while c.hour < hour:
            c.mean = ewma(None if c.hours == 0 else c.mean, c.cur, 1.0 / min(c.hours + 1, 24))
            c.hours += 1
            c.cur = 0
            c.hour += 1
            if c.hour < hour - 168:          # long gap: skip empty hours in one go
                c.mean *= 0.5 ** ((hour - c.hour) / 24.0)
                c.hours += hour - c.hour
                c.hour = hour
            if c.alert:
                c.alert = False
                out.append(("error-normal", False, {"code": code, "normal": round(c.mean, 2)}))

    def limit(self, c):
        return c.mean + self.k * math.sqrt(max(c.mean, 1.0))

    def begin(self, ts):
        """Start the learning clock at the first detector sample, not at the first error: a switch that ran clean
        for days must report its first error code as new."""
        if not self.start:
            self.start = int(ts)

    def add(self, ts, r):
        out = []
        self.begin(ts)          # fallback when no sample was seen before (replay of an error dump)
        code = str(r.get("code") or "unknown")
        n = max(1, int(r.get("count", 1)))
        c = self.codes.get(code)
        if c is None:
            if len(self.codes) >= MAX_CODES:
                del self.codes[min(self.codes, key=lambda k: self.codes[k].last)]
            c = self.codes[code] = ECode(ts)
            if ts - self.start >= self.learn_s:
                out.append(("error-new", True, {"code": code, "count": n, "detail": r.get("detail", "")}))
        self._roll(c, int(ts) // 3600, out, code)
        c.cur += n
        c.total += n
        c.last = int(ts)
        if r.get("detail"):
            c.detail = str(r["detail"])[:64]
        if r.get("object") and r["object"] not in c.objects:
            c.objects = (c.objects + [r["object"]])[-5:]
        if not c.alert and c.hours >= 24 and c.cur >= self.err_min and c.cur > self.limit(c):
            c.alert = True
            out.append(("error-burst", True, {"code": code, "now": c.cur, "normal": round(c.mean, 2),
                                              "detail": c.detail, "objects": c.objects}))
        return out

    def tick(self, ts):
        out = []
        for code, c in self.codes.items():
            self._roll(c, int(ts) // 3600, out, code)
        return out

    def dump(self):
        return {"s": self.start, "c": dict((k, c.dump()) for k, c in self.codes.items())}

    def load(self, d):
        if isinstance(d, dict):
            self.start = int(d.get("s", 0))
            for k, v in (d.get("c") or {}).items():
                try:
                    self.codes[k] = ECode.load(v)
                except (TypeError, ValueError, IndexError):
                    pass
