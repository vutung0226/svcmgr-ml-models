"""Model v2 for the service detector: learn what is normal for each customer network (stdlib only, online).

M1  Profile   per-object behaviour profile: is THIS down normal for THIS object?
              Robust-Z of the down duration against the object's own past downs (median / MAD of the log
              duration, 0.10.0) + rare-state of the hour of day / hour of week of the down.
M2  Seasonal  EWMA of the event count per hour-of-week slot (168 slots) with an hour-of-day fallback:
              is THIS many objects down normal at THIS time?
M4  RareState rare-state of the switch-level count template.
Model functions: svc_ml.py.

Design: docs/svc_telemetry_ml_model.md, section "Model v2 proposal". Time slots use UTC (ts // 3600), the
weekday label does not matter, only that the same slot repeats every 168 h.
Both models only look at what the rules layer found; they decide "normal / abnormal" and explain why.

Memory: compact typed storage (array module, stdlib): durations in minutes as int16, hour counters int16,
hour-of-week occupancy uint8 (bytearray), seasonal means float32, counters int16 (period index kept modulo
2^15, only compared for equality). The state on flash is JSON + zlib (svc_detector.save_state).
"""
import math
from array import array

from svc_ml import ewma, ewma_alpha, norm_cdf, rare_state, robust_z

I16 = 32767


def _i16(v):
    return max(-I16, min(I16, int(v)))

# reason class prior: probability that a fault of this reason is a real problem, before the object has a history
OPERATIONAL = ("far-end-unreachable", "far-end-removed", "port-oper-down", "no-sap-up", "binds-down",
               "local-source-missing", "vrf-not-ready")
PRIOR_OPERATIONAL = 0.7     # starts as suspect
PRIOR_CONFIG = 0.3          # no-sap, no-bind:*, license ...: starts as likely normal (a design state)
PRIOR_GLOBAL = 0.75         # a switch-level flag is rarely normal (the rules layer already raises it as critical)
PRIOR_WEIGHT = 3.0          # episodes of own history that weigh as much as the prior
AGE_RAMP = 86400.0          # without history a configuration fault grows toward 1 over a day of being down
AGE_RAMP_OPER = 3600.0      # ... an operational / global fault in one hour (a stable far end down 90 min is abnormal)
OCC_MIN_WEEKS = 2           # weeks of history before "rarely down at this hour of the week" is used
OCC_USUAL_WEEKS = 1         # ... and before "usually down at this hour of the week" is used
OCC_RARE = 0.25             # down in fewer than this share of the past weeks at this hour = unusual hour
OCC_USUAL = 0.75            # down in at least this share of the past weeks at this hour = usual (duration ignored)
OCC_MIN_AGE = 600           # ... once the fault is 10 min old (short blips are judged by duration only)
MAX_EPISODES = 20           # durations kept per object
RZ_MIN_SCALE = 1.25         # Robust-Z: smallest scale of the log duration (x3.5): objects whose downs all last alike
RZ_SHRINK = 6.0             # Robust-Z: pseudo-downs at 0.5 while the object has few downs (0.10.0 pair test, tuned on 1-5)
MAX_PROFILES = 5000          # flash: full worst-case state (20 episodes each + 5000 traffic objects) 862 KB + faults 128 KB < 1 MB a day

ABNORMAL_AT = 0.8           # score to raise "abnormal"
NORMAL_AT = 0.6             # score below it clears it (hysteresis)
CHRONIC_DAYS = 7


def prior_of(reason, kind):
    if kind == "global":
        return PRIOR_GLOBAL
    return PRIOR_OPERATIONAL if reason in OPERATIONAL else PRIOR_CONFIG


def fmt_dur(s):
    s = int(s)
    if s >= 86400:
        return "%.1f d" % (s / 86400.0)
    if s >= 3600:
        return "%.1f h" % (s / 3600.0)
    if s >= 60:
        return "%d min" % (s // 60)
    return "%d s" % s


class Profile(object):
    """What is normal for one object: past down durations and the hours of day it goes down."""
    __slots__ = ("durs", "hours", "n", "normal", "last", "occ", "occ_h")

    def __init__(self):
        self.durs, self.hours = array("h"), array("h", bytes(48))   # durations in minutes (int16), onsets per hour
        self.n, self.normal, self.last = 0, False, 0
        self.occ, self.occ_h = bytearray(168), -1      # weeks in which the object was down at each hour of the week

    def add_episode(self, start_ts, dur, now):
        self.durs.append(_i16(max(1, -(-int(max(dur, 0)) // 60))))         # minutes, rounded up, >= 1
        if len(self.durs) > MAX_EPISODES:
            del self.durs[0]
        hh = (int(start_ts) // 3600) % 24
        self.hours[hh] = min(I16, self.hours[hh] + 1)
        self.n = min(I16, self.n + 1)
        self.last = now
        h0, h1 = int(start_ts) // 3600, int(start_ts + max(dur, 0)) // 3600
        for h in range(max(h0, self.occ_h + 1, h1 - 167), h1 + 1):     # each hour once, at most one week back
            self.occ[h % 168] = min(255, self.occ[h % 168] + 1)
        self.occ_h = max(self.occ_h, h1)

    def score(self, age, start_ts, reason, kind, weeks=0):
        """(score 0..1, why). 1 = very unusual for this object. A fault marked normal by the user scores 0.
        weeks = full weeks the models have been learning (for the hour-of-week occupancy)."""
        if self.normal:
            return 0.0, "marked normal by the user"
        prior = prior_of(reason, kind)
        oper = reason in OPERATIONAL or kind == "global"
        # longer down = more suspect; a configuration fault (design state) stays below the abnormal score
        base = prior + (1.0 - prior) * (1.0 if oper else 0.5) * min(1.0, age / (AGE_RAMP_OPER if oper else AGE_RAMP))
        if not self.n:
            return round(base, 2), "no history for this object yet (%s reason)" % (
                "operational" if reason in OPERATIONAL or kind == "global" else "configuration")
        # Robust-Z (0.10.0): log duration of this down against the median / MAD of the object's past downs;
        # Phi(z) is shrunk toward 0.5 while the object has few downs (k / (k + RZ_SHRINK), k = stored downs)
        age_m = max(age / 60.0, 0.5)
        z, _m, _sc = robust_z(math.log(age_m), [math.log(d) for d in self.durs], RZ_MIN_SCALE)
        k = len(self.durs)
        sd = (norm_cdf(z) * k + 0.5 * RZ_SHRINK) / (k + RZ_SHRINK)
        # rare-state: hour of day of the onset never seen (with its neighbours) after 3 downs
        h = (int(start_ts) // 3600) % 24
        unseen_hour = self.n >= 3 and not (self.hours[h] or self.hours[(h - 1) % 24] or self.hours[(h + 1) % 24])
        hist = min(1.0, sd + (0.3 if unseen_hour else 0.0))
        rare = usual = None
        if weeks >= OCC_USUAL_WEEKS and age >= OCC_MIN_AGE:
            now_h = int(start_ts + age) // 3600
            frac = min(1.0, self.occ[now_h % 168] / float(weeks))
            if weeks >= OCC_MIN_WEEKS and rare_state(self.occ[now_h % 168], weeks, OCC_RARE):   # rare-state
                rare = frac
                hist = max(hist, 1.0 - frac)
            elif frac >= OCC_USUAL:             # e.g. a user port that is down every weekend
                usual = frac
                hist = min(hist, 1.0 - frac)
        w = self.n / (self.n + PRIOR_WEIGHT)
        sc = w * hist + (1.0 - w) * base
        med = sorted(self.durs)[len(self.durs) // 2] * 60
        why = "down %s, %d earlier episode(s) (median %s, longest %s)" % (
            fmt_dur(age), self.n, fmt_dur(med), fmt_dur(max(self.durs) * 60))
        if unseen_hour:
            why += ", never went down at this hour of day (%02d UTC)" % h
        if usual is not None:
            why += ", usually down at this hour of the week (%d of %d weeks)" % (round(usual * weeks), weeks)
        if rare is not None:
            why += ", rarely down at this hour of the week (%d of %d weeks)" % (round(rare * weeks), weeks)
        return round(sc, 2), why

    def dump(self):
        return {"v": 2, "d": self.durs.tolist(), "h": self.hours.tolist(), "n": self.n, "m": int(self.normal),
                "t": self.last, "o": bytes(self.occ).hex(), "oh": self.occ_h}

    @classmethod
    def load(cls, d):
        p = cls()
        v1 = d.get("v", 1) < 2                                              # 0.6.2 and older: seconds
        p.durs = array("h", [_i16(max(1, -(-int(x) // 60)) if v1 else x) for x in d.get("d", [])][-MAX_EPISODES:])
        h = [_i16(x) for x in d.get("h", [])]
        if len(h) == 24:
            p.hours = array("h", h)
        p.n, p.normal, p.last = _i16(d.get("n", 0)), bool(d.get("m")), int(d.get("t", 0))
        try:
            o = bytearray.fromhex(d.get("o", ""))
            if len(o) == 168:
                p.occ, p.occ_h = o, int(d.get("oh", -1))
        except (ValueError, TypeError):
            pass
        return p


class Profiles(object):
    def __init__(self):
        self.p = {}

    def get(self, oid, create=False):
        pr = self.p.get(oid)
        if pr is None and create:
            if len(self.p) >= MAX_PROFILES:                  # drop the least recently seen, never a marked-normal one
                old = sorted((v.last, k) for k, v in self.p.items() if not v.normal)[:max(1, MAX_PROFILES // 20)]
                for _, k in old:
                    del self.p[k]
            pr = self.p[oid] = Profile()
        return pr

    def dump(self):
        return dict((k, v.dump()) for k, v in self.p.items())

    def load(self, d):
        for k, v in (d or {}).items():
            if isinstance(v, dict):
                self.p[k] = Profile.load(v)


class Table(object):
    """One seasonal table of one series: per slot running mean (float32), samples, distinct periods seen and the
    last period index (int16; the index is stored modulo 2^15, it is only compared for equality)."""
    __slots__ = ("mean", "n", "seen", "last")

    def __init__(self, size):
        self.mean = array("f", bytes(4 * size))
        self.n = array("h", bytes(2 * size))
        self.seen = array("h", bytes(2 * size))
        self.last = array("h", [-1] * size)

    def add(self, i, x, period_idx):
        p = period_idx % I16
        if p != self.last[i]:
            self.last[i] = p
            self.seen[i] = min(I16, self.seen[i] + 1)
        self.n[i] = min(I16, self.n[i] + 1)
        self.mean[i] = ewma(self.mean[i], x, ewma_alpha(self.n[i], 600))   # EWMA, alpha 1/600 after ~10 h

    def dump(self):
        return {"m": [round(v, 4) for v in self.mean], "n": self.n.tolist(), "s": self.seen.tolist(),
                "l": self.last.tolist()}

    @classmethod
    def load(cls, size, d):
        t = cls(size)
        if isinstance(d, dict) and "m" in d:
            t.mean, t.n = array("f", d["m"][:size]), array("h", [_i16(v) for v in d["n"][:size]])
            t.seen, t.last = array("h", [_i16(v) for v in d["s"][:size]]), array("h", [_i16(v) for v in d["l"][:size]])
            if len(t.mean) != size:
                return cls(size)
        else:                                       # 0.6.2: {"slot": [mean, n, seen, last]}
            for k, v in (d or {}).items():
                i = int(k)
                t.mean[i], t.n[i], t.seen[i], t.last[i] = float(v[0]), _i16(v[1]), _i16(v[2]), int(v[3]) % I16
        return t


class Seasonal(object):
    """M2: expected count per hour-of-week; falls back to hour-of-day until a slot has been seen in 2 weeks.
    ready = the slot has enough history. limit = mean + k * sqrt(max(mean, 1))  (Poisson-like, as the rate layer)."""
    MIN_WEEKS = 2
    MIN_DAYS = 3

    def __init__(self, k=2.5):
        self.k = k
        self.how = {}       # series -> Table(168)
        self.hod = {}       # series -> Table(24)

    @staticmethod
    def slots(ts):
        h = int(ts) // 3600
        return h % 168, h % 24, h // 168, h // 24

    def expect(self, ts, series):
        """(mean, limit, source) or None when not ready."""
        w, d, wk, dy = self.slots(ts)
        t, i, src = self.how.get(series), w, "hour-of-week"
        if t is None or t.seen[i] < self.MIN_WEEKS:
            t, i, src = self.hod.get(series), d, "hour-of-day"
            if t is None or t.seen[i] < self.MIN_DAYS:
                return None
        m = t.mean[i]
        return m, m + self.k * math.sqrt(max(m, 1.0)), src

    def learn(self, ts, series, x):
        w, d, wk, dy = self.slots(ts)
        t = self.how.get(series) or self.how.setdefault(series, Table(168))
        t.add(w, x, wk)
        t = self.hod.get(series) or self.hod.setdefault(series, Table(24))
        t.add(d, x, dy)

    def dump(self):
        return {"how": dict((s, t.dump()) for s, t in self.how.items()),
                "hod": dict((s, t.dump()) for s, t in self.hod.items())}

    def load(self, d):
        try:
            for name, tgt, size in (("how", self.how, 168), ("hod", self.hod, 24)):
                for s, t in (d or {}).get(name, {}).items():
                    tgt[s] = Table.load(size, t)
        except (ValueError, TypeError, IndexError, AttributeError):
            self.how, self.hod = {}, {}


# ------------------------------------------------------------------------------------------------------ M4
RARE_FEATURES = ("far-ends-down", "ports-down", "services-down", "saps-down", "far-end-changes-10", "port-changes-10")
RARE_EDGES = (0.2, 0.4, 0.6, 0.8)    # level of a feature scaled to 0.1 (1st pct) .. 0.9 (99th pct): 5 levels
HIST_CAP = 256                       # distinct values kept per feature while learning the scale


def _hkey(v):
    v = int(v)
    if v < HIST_CAP:
        return v
    d = len(str(v)) - 2               # large values: 2 significant digits
    return int(round(v, -d))


class RareState(object):
    """M4 (0.6.5; rare-state model, 0.10.0 name): rare / new switch pattern (the agent team's rare-template model, the best M1 partner in the
    held-out pair test). Each sample becomes a template = the level (0..4) of 6 switch-level counts; the model counts
    how often each template was seen (at most `cap`, least used dropped). Score = -log(frequency): a combination of
    counts never seen on this switch scores highest. Alarm: `k` of the last `n` samples above the threshold
    (the q quantile of the scores while learning), cleared after 10 samples below. A hot sample is not learned.
    Learning: day 1 = the scale of each count (1st / 99th percentile), day 2 = templates + threshold.
    Memory: <= cap templates (~40 KB as JSON), 6 histograms <= 256 entries while learning."""

    def __init__(self, k=10, n=15, q=0.995, cap=512, norm_days=1.0, learn_days=1.0):
        self.k, self.n, self.q, self.cap = k, n, q, cap
        self.norm_days, self.learn_days = norm_days, learn_days
        self.norm_n = self.learn_n = None      # samples, set at the first step from the sample period
        self.count = 0
        self.hist = [{} for _ in RARE_FEATURES]
        self.lo = self.span = self.hi = None
        self.seen, self.total = {}, 0
        self.scores = array("f")
        self.thr = None
        self.recent = []
        self.alert, self.below = False, 0
        self.last_score = None

    def phase(self):
        if self.norm_n is None or self.count < self.norm_n:
            return "scale"
        return "learn" if self.thr is None else "ready"

    def _key(self, x):
        out = []
        for j, v in enumerate(x):
            s = max(-1.0, min(2.0, 0.1 + 0.8 * (v - self.lo[j]) / self.span[j]))
            out.append(sum(1 for e in RARE_EDGES if s >= e))
        return "".join(str(c) for c in out)

    def _fix_scale(self):
        self.lo, self.span, self.hi = [], [], []
        for h in self.hist:
            xs = sorted(h.items())
            tot = sum(c for _v, c in xs) or 1

            def pct(p):
                want, acc = int(p * (tot - 1)), 0
                for v, c in xs:
                    acc += c
                    if acc - 1 >= want:
                        return float(v)
                return float(xs[-1][0]) if xs else 0.0
            lo, hi = pct(0.01), pct(0.99)
            self.lo.append(lo)
            self.hi.append(hi)
            self.span.append((hi - lo) or (abs(hi) * 0.1) or 1.0)
        self.hist = None

    def _learn(self, key):
        self.seen[key] = self.seen.get(key, 0) + 1
        self.total += 1
        if len(self.seen) > self.cap:
            drop = min(self.seen, key=self.seen.get)
            self.total -= self.seen.pop(drop)

    def step(self, x, period):
        """One sample (6 counts in RARE_FEATURES order). Returns "raise", "clear" or None."""
        if self.norm_n is None:
            if not period:
                return None
            per_day = max(1, int(86400 / period))
            self.norm_n, self.learn_n = int(self.norm_days * per_day), int(self.learn_days * per_day)
        self.count += 1
        if self.hist is not None:
            for j, v in enumerate(x):
                h, kk = self.hist[j], _hkey(v)
                if kk in h or len(h) < HIST_CAP:
                    h[kk] = h.get(kk, 0) + 1
            if self.count >= self.norm_n:
                self._fix_scale()
            return None
        key = self._key(x)
        score = -math.log((self.seen.get(key, 0) + 0.5) / (self.total + 1.0))
        self.last_score = score
        if self.thr is None:
            self.scores.append(score)
            self._learn(key)
            if len(self.scores) >= self.learn_n:
                s = sorted(self.scores)
                self.thr = s[min(len(s) - 1, int(self.q * (len(s) - 1)))]
                self.scores = array("f")
            return None
        hot = score > self.thr
        if not hot:
            self._learn(key)
        self.recent = (self.recent + [hot])[-self.n:]
        if not self.alert and sum(self.recent) >= self.k:
            self.alert, self.below = True, 0
            return "raise"
        if self.alert:
            self.below = 0 if hot else self.below + 1
            if self.below >= 10:
                self.alert = False
                return "clear"
        return None

    def why(self, x):
        """The counts above their usual range (99th percentile while learning)."""
        if self.hi is None:
            return ""
        out = ["%s %d (normal up to %d)" % (RARE_FEATURES[j], v, self.hi[j])
               for j, v in enumerate(x) if v > self.hi[j]]
        return "; ".join(out) or "an unusual mix of counts, each within its normal range"

    def dump(self):
        d = {"count": self.count, "norm_n": self.norm_n, "learn_n": self.learn_n, "thr": self.thr,
             "seen": self.seen, "total": self.total}
        if self.hist is not None:
            d["hist"] = [dict((str(k), c) for k, c in h.items()) for h in self.hist]
        else:
            d["lo"], d["span"], d["hi"] = self.lo, self.span, self.hi
        if self.thr is None and self.hist is None:
            d["scores"] = [round(s, 3) for s in self.scores]
        return d

    def load(self, d):
        if not isinstance(d, dict):
            return
        try:
            self.count, self.norm_n, self.learn_n = int(d["count"]), d.get("norm_n"), d.get("learn_n")
            self.thr = d.get("thr")
            self.seen = dict((str(k), int(v)) for k, v in d.get("seen", {}).items())
            self.total = int(d.get("total", sum(self.seen.values())))
            if "hist" in d:
                self.hist = [dict((int(k), int(c)) for k, c in h.items()) for h in d["hist"]]
            else:
                self.hist = None
                self.lo, self.span, self.hi = [float(v) for v in d["lo"]], [float(v) for v in d["span"]], \
                    [float(v) for v in d["hi"]]
            self.scores = array("f", d.get("scores", []))
        except (KeyError, ValueError, TypeError):
            self.__init__(self.k, self.n, self.q, self.cap, self.norm_days, self.learn_days)


RarePattern = RareState     # name before 0.10.0
