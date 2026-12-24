#!/usr/bin/env python3
"""Service Manager telemetry detector (prototype).

Reads the svcCmm records in Redis (svc_ts_far_end / service / port / global / summary) and produces findings:
  layer 1  rules        a record with a reason opens a fault finding, an up or cleared record closes it
  layer 2  flap score   EWMA (time-decay form) of the state changes per root-cause object:
                        score = score * 2^(-dt/H) + changes, raise >= RAISE, clear < CLEAR
  layer 3  event rate   EWMA baseline of 5 per-switch series from the summary (0.9.4: the shared EventRate model of
                        switch-agent-core >= 1.0.10, agent_core.ml_groups; without it a built-in copy)
  models   M1 per-object profile (Robust-Z + rare-state), M2 seasonal count baseline (EWMA per hour-of-week slot),
           M4 rare switch pattern (rare-state) (svc_models)
  0.8.0    S4 traffic per service / far end (HASH svc_traffic, every 300 s) and S3 svcCmm errors (ZSET svc_ts_error),
           svc_traffic.py: silent service (Flatline), traffic step (Page-Hinkley, 0.10.0), one-way traffic (EWMA of
           the rx share), errors high (CUSUM); new error (rare-state), error burst (EWMA)
  0.10.0   every learned layer is a standard model of the review list: svc_ml.py (EWMA, Robust-Z, rare-state,
           Flatline, Page-Hinkley, CUSUM)

Design: docs/svc_telemetry_ml_model.md. Stdlib only, Python 3.5+. The core (Detector.update) takes one
sample's records and returns findings, so it can be plugged into a shared Insights engine later.

usage:
  svc_detector.py replay <dump.json> [--warmup N]       dump = {"far_end": [records], ..., "summary": [...]}
  svc_detector.py live [--dut IP] [--samples N]          local redis-cli, or a lab DUT through svc-telemetry-tests
  svc_detector.py dump --dut IP <out.json>               save all records of a DUT (for replay)
  live --publish                                         also write the findings hash svc_insights (local redis-cli)

Output key (v0.2): HASH svc_insights, bounded (at most MAX_FAULTS open faults + MAX_RECENT findings, ~30 KB):
  status    {"ts", "health": ok|warning|critical, "samples", "period", "open-faults", "flapping", "rate-alerts",
             "learning": true while the rate baseline warms up, "version"}
  faults    [{"object", "kind", "reason", "action", "severity", "since", "service-ids"}], newest first
  flapping  [{"object", "score", "reason"}]
  rates     {"<series>": {"now", "normal", "alert"}}
  recent    [finding, ...] newest first (the last MAX_RECENT findings)
  baseline  {"<series>": {"mean", "n"}, "ts"}: reloaded at start so a detector restart does not lose what it learned
"""
import argparse
import json, zlib
import socket
import math
import os
import signal
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import svc_models  # noqa: E402
import svc_traffic  # noqa: E402
from svc_ml import ewma, ewma_decay  # noqa: E402

# 0.9.4: the event-rate model (layer 3) is the shared one in switch-agent-core (agent_core.ml_groups.EventRate,
# core >= 1.0.10; same rules and numbers as this detector's own Rate up to 0.9.3, checked finding for finding on the
# 10 simulated customers). Looked for in SWITCH_AGENT_CORE, /etc/switch-agent-core (the installed package) and the
# source tree (sw/afn/switch_insights/core). Not found: the built-in copy below runs layer 3 (same rules and numbers),
# so layer 3 never goes off on a platform without the core (the core is not built for every telemetry platform yet).
CORE_DIRS = (os.environ.get("SWITCH_AGENT_CORE"), "/etc/switch-agent-core",
             os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "afn",
                                           "switch_insights", "core")))


def _load_event_rate():
    """(EventRate class or None, where it came from / why not)."""
    for d in CORE_DIRS:
        if d and os.path.isfile(os.path.join(d, "agent_core", "ml_groups.py")):
            if d not in sys.path:
                sys.path.append(d)   # appended: never hides a module of this package or the standard library
            try:
                from agent_core.ml_groups import EventRate as cls
                return cls, d
            except (ImportError, SyntaxError) as error:
                return None, "switch-agent-core in %s has no EventRate (needs >= 1.0.10): %s" % (d, error)
    return None, "switch-agent-core (>= 1.0.10) not found"


class BuiltinEventRate(object):
    """Fallback for agent_core.ml_groups.EventRate (switch-agent-core 1.0.10) when the core is not installed: the
    0.9.3 layer-3 rules with the same calls. Keep it in step with the core until the core is on every platform."""
    EPS = 1e-6

    def __init__(self, n, alpha=0.05, k=2.5, min_excess=2.5, min_excess_frac=0.05, warm=1440, slow=10.0):
        self.n, self.alpha, self.k, self.slow = n, alpha, k, slow
        self.min_excess, self.min_excess_frac, self.warm = min_excess, min_excess_frac, warm
        self.mean = [0.0] * n
        self.count = [0] * n

    @staticmethod
    def _at(values, i):
        if values is None:
            return None
        return values[i] if isinstance(values, (list, tuple)) else values

    def width(self, i):
        return math.sqrt(max(self.mean[i], 1.0))

    def limit(self, i):
        return self.mean[i] + self.k * self.width(i)

    def band(self, i):
        return self.mean[i] + self.width(i)

    def ready(self, i):
        return self.count[i] >= self.warm

    def need(self, i, objects=None):
        return max(self.min_excess, self.min_excess_frac * (self._at(objects, i) or 0))

    def over(self, x, objects=None):
        return [self.ready(i) and x[i] >= self.limit(i) - self.EPS and x[i] - self.mean[i] >= self.need(i, objects) - self.EPS
                for i in range(self.n)]

    def hot(self, x, expected=None, objects=None):
        out = []
        for i, is_over in enumerate(self.over(x, objects)):
            exp = self._at(expected, i)
            if is_over and not (exp is not None and x[i] < exp - self.EPS):
                out.append(i)
        return out

    def update(self, x, learn=None, objects=None):
        skip = self.over(x, objects) if learn is None else None
        for i in range(self.n):
            if learn is None:
                if skip[i]:
                    continue
            elif not self._at(learn, i):
                continue
            a = self.alpha if (self.count[i] < self.warm or x[i] <= self.band(i)) else self.alpha / self.slow
            self.mean[i] = ewma(None if self.count[i] == 0 else self.mean[i], x[i], a)
            self.count[i] += 1


SharedEventRate, SHARED_FROM = _load_event_rate()
if SharedEventRate is not None:
    EventRate, EVENT_RATE_FROM = SharedEventRate, "shared EventRate from " + SHARED_FROM
else:
    EventRate, EVENT_RATE_FROM = BuiltinEventRate, "built-in (" + SHARED_FROM + ")"

KEYS = ("global", "far_end", "service", "port")
ADVICE = {
    "far-end-unreachable": "fix routing to the far end, or the far-end address (must be the peer loopback)",
    "far-end-unreachable/spb": "check the ISIS-SPB adjacency and BVLAN / ECT on both sides",
    "far-end-removed": "check the remote BEB and the network link to it",
    "local-source-missing": "configure Loopback0 / check the tunnel VRF",
    "port-oper-down": "check the link, cable, optic and the device on the other side",
    "vrf-not-ready": "check the VRF config",
    "no-sap": "add a SAP, or remove the unused service",
    "no-sap-up": "check the SAP ports and the SAP admin state",
    "no-bind:spb-admin-down": "enable ISIS-SPB",
    "no-bind:no-spb-peer": "check the network port and ISIS on the peer",
    "no-bind:no-remote-beb-isid": "create the service with this I-SID on the far BEB, or fix the I-SID",
    "no-bind:auto-discover-off": "enable L2GRE auto-discovery, or add a static SDP",
    "no-bind:no-far-end": "add a static SDP and bind (or one on a peer towards this switch)",
    "no-bind:head-end-no-static-sdp": "add a static SDP, or change the VXLAN multicast mode",
    "binds-down": "check the far ends of this service (their records give the cause)",
    "license-suppressed": "check the license",
    "vxlan-source-ip-missing": "configure Loopback0 (VXLAN tunnel source); all VXLAN services are affected",
    "l2gre-source-ip-missing": "configure the L2GRE tunnel source loopback; all L2GRE services are affected",
    "vxlan-vrf-not-ready": "check the VXLAN tunnel VRF; all VXLAN services are affected",
    "l2gre-vrf-not-ready": "check the L2GRE tunnel VRF; all L2GRE services are affected",
    "spb-admin-down": "enable ISIS-SPB; all SPB services are affected",
    "flapping": "find the unstable part: far-end route / underlay, access link, or a config being changed",
    "error": "see the error code",
    "rate-high": "look at the open faults first; many objects at once point to a shared cause (uplink, core, a peer switch)",
}
GLOBAL_FLAGS = ("vxlan-source-ip-missing", "l2gre-source-ip-missing", "vxlan-vrf-not-ready", "l2gre-vrf-not-ready",
                "spb-admin-down")
SERIES = ("far-ends-down", "saps-down", "ports-down", "services-down", "flap-events")
VERSION = "0.10.0"
BULK_MIN = 5              # recent: 5+ findings of the same kind in one sample -> one grouped entry
INSIGHTS_KEY = "svc_insights"
MAX_FAULTS = 30           # Redis budget 1 MB with svcCmm (0.9.0): svc_insights hash about 30 KB at most
MAX_RECENT = 15
MAX_IDS = 10              # service-ids shown per fault / finding (the count is in the record)
SEV_RANK = {"info": 0, "warning": 1, "critical": 2}
MAX_TRAFFIC = 20          # 0.8.0: traffic alerts in svc_insights (~250 B each)
MAX_ERRORS = 16           # 0.8.0: error codes seen in the last 24 h (~250 B each)
TRAFFIC_KEY = "svc_traffic"   # HASH, one field per object, overwritten every sample (S4)
ERROR_KEY = "svc_ts_error"    # ZSET, written when svcCmm reports an error (S3)


def obj_id(kind, r):
    if kind == "far_end":
        return "far-end %s%s" % (r.get("far-end"), (" bvlan %s" % r["bvlan"]) if "bvlan" in r else "")
    if kind == "service":
        return "service %s" % r.get("service-id")
    if kind == "port":
        return "port %s" % r.get("port")
    return "global %s" % r.get("flag")


class Flap(object):
    """L2 flap score: EWMA in time-decay form of the state changes, with hysteresis (fixed method, not learned)."""
    __slots__ = ("score", "ts", "alert")

    def __init__(self):
        self.score, self.ts, self.alert = 0.0, 0, False

    def decay(self, ts, half_life):
        if self.ts:
            self.score = ewma_decay(self.score, ts - self.ts, half_life)
        self.ts = ts


class Rate(object):
    """Alarm state of one event-rate series. 0.9.4: the learned count (mean, n) lives in the shared EventRate model
    (one model for all SERIES, index i): the shared one of switch-agent-core, or BuiltinEventRate without the core."""
    __slots__ = ("model", "i", "_mean", "_n", "above", "alert", "s_above", "s_alert")

    def __init__(self, model=None, i=0):
        self.model, self.i, self._mean, self._n = model, i, 0.0, 0
        self.above, self.alert = 0, False
        self.s_above, self.s_alert = 0, False       # M2 seasonal alert state

    @property
    def mean(self):
        return self.model.mean[self.i] if self.model is not None else self._mean

    @mean.setter
    def mean(self, value):
        if self.model is not None:
            self.model.mean[self.i] = float(value)
        else:
            self._mean = float(value)

    @property
    def n(self):
        return self.model.count[self.i] if self.model is not None else self._n

    @n.setter
    def n(self, value):
        if self.model is not None:
            self.model.count[self.i] = int(value)
        else:
            self._n = int(value)


class Detector(object):
    def __init__(self, raise_at=4.0, clear_at=1.0, half_life_min=1800, alpha=0.05, k=2.5, min_excess=2.5,
                 n_above=2, warmup=None, models=True, m2_n_above=3, m2_min_excess=6.0,
                 m4=True, m4_k=20, m4_n=30, m4_q=0.995, m2_alerts=False, min_excess_frac=0.05,
                 settle_samples=10, confirm_samples=5, save_min=60, s3=True, s4=True, flash_kb_day=512,
                 traffic_silent_min=10.0, traffic_step_x=4.0, traffic_step_min=50.0, err_min=5,
                 traffic_min_days=2.0, err_learn_s=86400):
        self.raise_at, self.clear_at, self.half_life_min = raise_at, clear_at, half_life_min
        self.alpha, self.k, self.min_excess, self.n_above, self.warmup = alpha, k, min_excess, n_above, warmup
        # M2 has its own persistence and minimum excess (0.6.4, tuned on held-out customers: 2 samples / 2.5 gave
        # ~2-3 false alarms a day; 3 samples / 6.0 gave ~0.4-0.6 with the same far-end / group finds)
        self.m2_n_above, self.m2_min_excess = m2_n_above, m2_min_excess
        # 0.7.0: M4 is the switch-level model; M2 keeps learning the normal count per hour of week (L3 uses it so an
        # expected count, e.g. a maintenance window, is not a rate alert) but raises no "seasonal-high" by default
        # (held-out pair test: M1 + M4 65/72 at 0.60/day; adding M2 alerts: 62/72, no gain). m2_alerts = yes turns them on.
        self.m2_alerts = m2_alerts
        # 0.7.0: L3 minimum excess relative to the size of the series: max(min_excess, min_excess_frac x total objects)
        # (held-out grid: L3 gave most false alarms; a small lab keeps 2.5, a large network needs more)
        self.min_excess_frac = min_excess_frac
        self.last_tot = {}
        # 0.7.1: after a gap in the data (VC takeover, svcCmm / detector restart) the first counts mix the event with
        # the restart itself: L3 / M2 / M4 neither alert nor learn for settle_samples summary samples (L1 / L2 still run)
        self.settle_samples, self.settle = settle_samples, 0
        # 0.7.1: faults loaded from a saved / synced state are kept quietly; one not reported again within
        # confirm_samples samples is closed (it recovered while no detector was reading)
        self.confirm_samples, self.confirm_left = confirm_samples, 0
        self.save_min = save_min  # shortest gap (minutes) between two saves of the learned models (flash)
        self.flash_kb_day = flash_kb_day  # 0.9.2: flash write budget per day; a big state is saved less often
        self.faults = {}          # object id -> {"reason", "kind", "service-ids", "since", "opened"}
        self.flaps = {}           # object id -> Flap
        self.rate_model = EventRate(len(SERIES), alpha=alpha, k=k, min_excess=min_excess,
                                    min_excess_frac=min_excess_frac) if EventRate is not None else None
        self.rates = dict((s, Rate(self.rate_model, i)) for i, s in enumerate(SERIES))
        self.period = None
        self.last_ts = 0
        self.samples = 0
        self.last_x = {}          # series -> last value
        self.recent = []          # newest last, at most MAX_RECENT
        self.models = models      # Model v2: M1 per-object profiles, M2 seasonal baseline
        self.learn_start = 0      # first sample learned by the models (hour-of-week occupancy needs full weeks)
        self.profiles = svc_models.Profiles()
        self.seasonal = svc_models.Seasonal(k=k)
        self.replaying = False    # True while rebuilding state from history at start: no learning, no rate alerts
        # M4 (0.6.5): rare switch pattern, the M1 partner of the held-out pair test (M1 + rare-template: 65/72 cases
        # at 0.55 false alarms a day; M1 + M2: 64/72 at 2.84)
        self.m4_on, self.m4_k, self.m4_n, self.m4_q = m4, m4_k, m4_n, m4_q
        self.rare = svc_models.RareState(k=m4_k, n=m4_n, q=m4_q)
        self.changes10 = []       # (far-end changes, port / service changes) of the last 10 samples
        # 0.8.0: S4 traffic trend per service / far end, S3 svcCmm errors (svc_traffic.py)
        self.s3, self.s4 = s3, s4
        self.traffic = svc_traffic.Traffic(silent_min=traffic_silent_min, step_x=traffic_step_x,
                                           step_min=traffic_step_min, min_days=traffic_min_days)
        self.errors = svc_traffic.Errors(err_min=err_min, learn_s=err_learn_s)
        self.traffic_ts = 0       # ts of the last svc_traffic sample used
        self.error_ts = 0         # ts of the last svc_ts_error record used

    # ---------------------------------------------------------------------------------------------------
    def half_life(self):
        return max(self.half_life_min, 3 * (self.period or 600))

    def warmup_samples(self):
        return self.warmup if self.warmup is not None else int(86400 / (self.period or 600))

    def update(self, ts, recs, summary):
        """One sample: recs = [(kind, record)] with this ts, summary = the summary record (or None)."""
        out = []
        if self.last_ts:
            gap = ts - self.last_ts
            if self.period and gap >= 2 * self.period:      # a gap: not a period sample, settle (0.7.1)
                if not self.replaying and self.settle_samples:
                    self.settle = self.settle_samples
            elif gap > 0:
                self.period = gap if self.period is None else self.period + 0.1 * (gap - self.period)
        self.last_ts = ts
        self.samples += 1
        if self.models and not self.replaying and not self.learn_start:
            self.learn_start = ts
        flap_events = 0
        ch_fe = ch_po = 0
        hl = self.half_life()
        recs = self._expand_global(recs)
        for kind, r in recs:
            oid = obj_id(kind, r)
            # layer 1: rules
            if r.get("cleared") or "reason" not in r:
                f = self.faults.pop(oid, None)
                if f:
                    if self.models and not self.replaying:
                        self.profiles.get(oid, create=True).add_episode(f["since"] or f["opened"],
                                                                        ts - (f["since"] or f["opened"]), ts)
                    if f.get("abn"):
                        out.append(self._f(ts, "abnormal-closed", oid, f["reason"], "fault closed",
                                           old_status="abnormal", new_status="normal"))
                    out.append(self._f(ts, "fault-closed", oid, f["reason"],
                                       "object removed (cleared)" if r.get("cleared") else "recovered",
                                       ids=r.get("service-ids") or f.get("service-ids"),
                                       old_status="down: " + f["reason"],
                                       new_status="removed" if r.get("cleared") else "up"))
            else:
                f = self.faults.get(oid)
                if not f or f["reason"] != r["reason"]:
                    key = r["reason"] + ("/spb" if kind == "far_end" and "bvlan" in r and r["reason"] == "far-end-unreachable" else "")
                    adv = ADVICE.get(key) or ADVICE.get(r["reason"], "see the reason")
                    sev = "warning" if (kind in ("far_end", "global") or r.get("service-ids")) else "info"
                    old = ("down: " + f["reason"]) if f else "up"
                    self.faults[oid] = {"reason": r["reason"], "kind": kind, "service-ids": r.get("service-ids"),
                                        "since": r.get("last-change", ts), "opened": ts, "action": adv, "severity": sev}
                    out.append(self._f(ts, "fault", oid, r["reason"], adv, sev=sev, ids=r.get("service-ids"),
                                       since=r.get("last-change"), old_status=old, new_status="down: " + r["reason"]))
                else:
                    f.pop("unconfirmed", None)
                    if r.get("service-ids"):
                        f["service-ids"] = r["service-ids"]
            # layer 2: flap score
            ch = int(r.get("changes", 0) or 0)
            if ch:
                flap_events += ch
                if kind == "far_end":
                    ch_fe += ch
                else:
                    ch_po += ch
                fl = self.flaps.setdefault(oid, Flap())
                fl.decay(ts, hl)
                fl.score += ch
                if not fl.alert and fl.score >= self.raise_at:
                    fl.alert = True
                    out.append(self._f(ts, "flapping", oid, r.get("reason"), ADVICE["flapping"],
                                       sev="warning", ids=r.get("service-ids"), score=round(fl.score, 2),
                                       changes=ch, down_seconds=r.get("down-seconds"),
                                       old_status="stable", new_status="flapping"))
        if self.confirm_left and not self.replaying:
            self.confirm_left -= 1
            if not self.confirm_left:
                out += self._close_unconfirmed(ts)
        if self.models and not self.replaying:
            out += self._score_faults(ts)
        for oid in list(self.flaps):
            fl = self.flaps[oid]
            if fl.ts != ts:
                fl.decay(ts, hl)
            if fl.alert and fl.score < self.clear_at:
                fl.alert = False
                out.append(self._f(ts, "flapping-closed", oid, None, "stable again", score=round(fl.score, 2),
                                   old_status="flapping", new_status="stable"))
            if not fl.alert and fl.score < 0.1:
                del self.flaps[oid]
        # layer 3: event-rate baseline on the summary
        if summary is not None:
            x = self._series(summary, flap_events)
            self.last_tot = self._totals(summary)
            self.last_x = x
            if self.settle and not self.replaying:
                self.settle -= 1            # settling after a gap: no L3 / M2 / M4 alert or learning
            elif not self.replaying:    # history at start rebuilds faults / flaps only: it may hold old test churn
                for s in SERIES:
                    exp = self.seasonal.expect(ts, s) if self.models else None
                    out += self._rate(ts, s, x[s], exp)
                    if self.models:
                        out += self._seasonal(ts, s, x[s], exp)
                if self.models and self.m4_on:
                    out += self._rare(ts, x, ch_fe, ch_po)
        if self.s3 and not self.replaying:
            self.errors.begin(ts)
            out += self._error_findings(ts, self.errors.tick(ts))
        if not self.replaying:
            self.recent = (self.recent + compact(out))[-MAX_RECENT:]
        return out

    # ------------------------------------------------------------------------------------------ 0.8.0 S4 / S3
    TRAFFIC_FINDING = {"silent": ("silent-service", "warning"), "step-up": ("traffic-step", "warning"),
                       "step-down": ("traffic-step", "warning"), "one-way-rx": ("one-way-traffic", "warning"),
                       "one-way-tx": ("one-way-traffic", "warning"), "errors-high": ("traffic-errors", "warning")}

    def down_objects(self):
        """Objects that are down now (open faults and the services behind them): no silent / one-way alert for them."""
        down = set(self.faults)
        for f in self.faults.values():
            for i in f.get("service-ids") or []:
                down.add("service %s" % i)
        return down

    def update_traffic(self, ts, recs):
        """One svc_traffic sample (all records of one ts). Returns findings."""
        out = []
        if not self.s4 or ts <= self.traffic_ts:
            return out
        self.traffic_ts = ts
        down = self.down_objects()
        for r in recs:
            oid = svc_traffic.traffic_oid(r)
            for name, opened, info in self.traffic.step(ts, r, down=oid in down):
                kind, sev = self.TRAFFIC_FINDING[name]
                extra = dict((k, v) for k, v in info.items() if k not in ("object", "evidence", "since"))
                if opened:
                    out.append(self._f(ts, kind, oid, name, svc_traffic.TRAFFIC_ADVICE[name], sev=sev,
                                       old_status="normal", new_status=name, **extra))
                else:
                    out.append(self._f(ts, kind + "-closed", oid, name, "traffic back to normal",
                                       since=info.get("since"), old_status=name, new_status="normal", **extra))
        for name, opened, info in self.traffic.gone(ts):
            kind = self.TRAFFIC_FINDING[name][0]
            out.append(self._f(ts, kind + "-closed", info["object"], name,
                               "object no longer reported (service deleted or stats disabled)",
                               since=info.get("since"), old_status=name, new_status="gone"))
        self.traffic.cleanup(ts)
        if not self.replaying:
            self.recent = (self.recent + compact(out))[-MAX_RECENT:]
        return out

    def _error_findings(self, ts, evs):
        out = []
        for name, opened, info in evs:
            code = info.get("code", "")
            adv = svc_traffic.error_advice(code, info.get("detail") or (self.errors.codes[code].detail
                                                                         if code in self.errors.codes else ""))
            extra = dict((k, v) for k, v in info.items() if k != "code")
            if name == "error-normal":
                out.append(self._f(ts, name, "svcCmm", code, "error count back to normal", old_status="burst",
                                   new_status="normal", **extra))
            else:
                out.append(self._f(ts, name, "svcCmm", code, adv, sev="warning",
                                   old_status="unseen" if name == "error-new" else "normal",
                                   new_status="new" if name == "error-new" else "burst", **extra))
        return out

    def update_errors(self, recs):
        """svc_ts_error records newer than the last one used. Returns findings."""
        out = []
        if not self.s3:
            return out
        for r in sorted(recs, key=lambda r: r.get("ts", 0)):
            ts = int(r.get("ts", 0))
            if ts <= self.error_ts:
                continue
            out += self._error_findings(ts, self.errors.add(ts, r))
        if recs:
            self.error_ts = max([self.error_ts] + [int(r.get("ts", 0)) for r in recs])
        if not self.replaying:
            self.recent = (self.recent + compact(out))[-MAX_RECENT:]
        return out

    def _expand_global(self, recs):
        """svc_ts_global holds the true flags of the switch (value 1); a cleared record ends all of them.
        Turn it into one pseudo record per flag (open) and an up record for each open flag that is gone."""
        out, glob = [], None
        for kind, r in recs:
            if kind == "global":
                glob = r
            else:
                out.append((kind, r))
        if glob is None:
            return out
        now = set() if glob.get("cleared") else set(f for f in GLOBAL_FLAGS if glob.get(f))
        for f in sorted(now):
            out.insert(0, ("global", {"ts": glob["ts"], "flag": f, "reason": f}))
        for oid in [o for o, f in self.faults.items() if f["kind"] == "global"]:
            flag = oid.split(" ", 1)[1]
            if flag not in now:
                out.insert(0, ("global", {"ts": glob["ts"], "flag": flag}))
        return out

    def _series(self, s, flap_events):
        def down(v):
            return v[1] if isinstance(v, list) and len(v) > 1 else 0
        return {"far-ends-down": down(s.get("far-ends")), "saps-down": down(s.get("saps")),
                "ports-down": s.get("ports-down", 0),
                "services-down": sum(down(v) for v in (s.get("services") or {}).values()),
                "flap-events": flap_events}

    @staticmethod
    def _totals(s):
        def tot(v):
            return v[0] if isinstance(v, list) and v else 0
        return {"far-ends-down": tot(s.get("far-ends")), "saps-down": tot(s.get("saps")),
                "services-down": sum(tot(v) for v in (s.get("services") or {}).values())}

    def _score_faults(self, ts):
        """M1: score every open fault against the profile of its object; raise / clear 'abnormal', flag chronic."""
        out = []
        for oid, f in self.faults.items():
            start = f["since"] or f["opened"]
            pr = self.profiles.get(oid) or svc_models.Profile()
            weeks = int((ts - self.learn_start) // 604800) if self.learn_start else 0
            f["score"], f["why"] = pr.score(max(0, ts - start), start, f["reason"], f["kind"], weeks=weeks)
            if not f.get("abn") and f["score"] >= svc_models.ABNORMAL_AT:
                f["abn"] = True
                out.append(self._f(ts, "abnormal", oid, f["reason"], f["action"], sev="warning", ids=f.get("service-ids"),
                                   score=f["score"], why=f["why"], old_status="down (expected)", new_status="abnormal"))
            elif f.get("abn") and f["score"] < svc_models.NORMAL_AT:
                f["abn"] = False
                out.append(self._f(ts, "abnormal-closed", oid, f["reason"], "back to normal for this object",
                                   score=f["score"], old_status="abnormal", new_status="down (expected)"))
            if not f.get("chronic") and ts - start >= svc_models.CHRONIC_DAYS * 86400:
                f["chronic"] = True
                out.append(self._f(ts, "chronic", oid, f["reason"], "open for %d days or more: fix it or remove the object"
                                   % svc_models.CHRONIC_DAYS, sev="warning", ids=f.get("service-ids"),
                                   old_status="down", new_status="chronic"))
        return out

    def _seasonal(self, ts, name, x, exp):
        """M2: compare the count with the expected count of this hour of the week (or day)."""
        r = self.rates[name]
        out = []
        if exp is not None:
            mean, lim, src = exp
            anom = x >= lim - 1e-6 and (x - mean) >= self.m2_min_excess - 1e-6
            if anom and not self.m2_alerts:
                return out           # not learned (as before), no alert
            if anom:
                r.s_above += 1
                if not r.s_alert and r.s_above >= self.m2_n_above:
                    r.s_alert = True
                    out.append(self._f(ts, "seasonal-high", "switch", name,
                                       "%s above what is normal at this time (%s): %s" % (name, src, ADVICE["rate-high"]),
                                       sev="warning", now=x, expected=round(mean, 2), limit=round(lim, 2), source=src,
                                       old_status="normal", new_status="high"))
            else:
                r.s_above = 0
                if r.s_alert and x <= mean + math.sqrt(max(mean, 1.0)):
                    r.s_alert = False
                    out.append(self._f(ts, "seasonal-normal", "switch", name, "back to what is normal at this time",
                                       now=x, expected=round(mean, 2), old_status="high", new_status="normal"))
            if anom:
                return out           # an anomalous sample is not learned
        self.seasonal.learn(ts, name, x)
        return out

    def _rare(self, ts, x, ch_fe, ch_po):
        """M4: is this mix of switch-level counts one this switch has (rarely or never) shown?"""
        self.changes10 = (self.changes10 + [(ch_fe, ch_po)])[-10:]
        v = [x["far-ends-down"], x["ports-down"], x["services-down"], x["saps-down"],
             sum(a for a, _b in self.changes10), sum(b for _a, b in self.changes10)]
        ev = self.rare.step(v, self.period)
        if ev == "raise":
            return [self._f(ts, "rare-pattern", "switch", "rare-pattern",
                            "a mix of down objects / changes not seen on this switch: %s" % ADVICE["rate-high"],
                            sev="warning", why=self.rare.why(v), score=round(self.rare.last_score, 2),
                            old_status="usual", new_status="rare")]
        if ev == "clear":
            return [self._f(ts, "rare-pattern-normal", "switch", "rare-pattern", "back to a usual pattern",
                            old_status="rare", new_status="usual")]
        return []

    def mark_normal(self, oid, normal=True):
        """User feedback: this object being down is normal here (fault is still listed, never abnormal)."""
        self.profiles.get(oid, create=True).normal = bool(normal)

    def models_state(self):
        return {"profiles": self.profiles.dump(), "seasonal": self.seasonal.dump(), "start": self.learn_start,
                "rare": self.rare.dump(), "traffic": self.traffic.dump(), "errors": self.errors.dump()}

    def load_models(self, st):
        if isinstance(st, dict):
            self.profiles.load(st.get("profiles"))
            self.seasonal.load(st.get("seasonal"))
            if st.get("rare"):
                self.rare.load(st["rare"])
            if st.get("start"):
                self.learn_start = int(st["start"])
            self.traffic.load(st.get("traffic"))
            self.errors.load(st.get("errors"))

    MAX_SAVED_FAULTS = 5000

    def faults_state(self):
        """Open faults for the state file (0.7.1): a restarted or new-master detector does not announce them again."""
        keep = ("reason", "kind", "service-ids", "since", "opened", "action", "severity", "abn", "chronic")
        items = sorted(self.faults.items(), key=lambda kv: -kv[1]["opened"])[:self.MAX_SAVED_FAULTS]
        return dict((o, dict((k, f[k]) for k in keep if f.get(k) is not None)) for o, f in items)

    def load_faults(self, saved):
        """Keep saved faults as open but unconfirmed; the next confirm_samples samples confirm or close them."""
        if not isinstance(saved, dict):
            return 0
        n = 0
        for oid, f in saved.items():
            if oid in self.faults or not isinstance(f, dict) or "reason" not in f:
                continue
            f = dict(f)
            f.setdefault("kind", "service")
            f.setdefault("opened", f.get("since") or 0)
            f.setdefault("action", ADVICE.get(f["reason"], "see the reason"))
            f.setdefault("severity", "info")
            f["unconfirmed"] = True
            self.faults[oid] = f
            n += 1
        if n:
            self.confirm_left = max(1, self.confirm_samples)
        return n

    def _close_unconfirmed(self, ts):
        out = []
        for oid in [o for o, f in self.faults.items() if f.get("unconfirmed")]:
            f = self.faults.pop(oid)
            out.append(self._f(ts, "fault-closed", oid, f["reason"], "not reported after the restart / takeover: recovered",
                               ids=f.get("service-ids"), old_status="down: " + f["reason"], new_status="up"))
        return out

    def _rate(self, ts, name, x, exp=None):
        """Layer 3 with the shared EventRate model (0.9.4): the model says whether the count is over the limit and
        learns it; this detector keeps the confirmation (n_above samples), the clear level and the findings."""
        m = self.rate_model
        if m is None:
            return []
        r = self.rates[name]
        i = r.i
        m.alpha, m.k, m.min_excess, m.min_excess_frac = self.alpha, self.k, self.min_excess, self.min_excess_frac
        m.warm = self.warmup_samples()            # 1 day of samples at the measured period
        xs, objects, expected = [0.0] * m.n, [0] * m.n, [None] * m.n
        xs[i], objects[i] = x, self.last_tot.get(name, 0)
        expected[i] = exp[1] if exp is not None else None   # M2: a count expected at this time is not an alert
        lim = m.limit(i)
        out = []
        raw = m.over(xs, objects)[i]
        anomalous = i in m.hot(xs, expected, objects)
        if anomalous:
            r.above += 1
            if not r.alert and r.above >= self.n_above:
                r.alert = True
                out.append(self._f(ts, "rate-high", "switch", name, "%s above normal for this switch: %s" % (name, ADVICE["rate-high"]),
                                   sev="warning", now=x, normal=round(r.mean, 2), limit=round(lim, 2),
                                   old_status="normal", new_status="high"))
        else:
            r.above = 0
            if r.alert and x <= m.band(i):
                r.alert = False
                out.append(self._f(ts, "rate-normal", "switch", name, "back to normal", now=x,
                                   normal=round(r.mean, 2), old_status="high", new_status="normal"))
        # an anomalous sample is not learned; one between the normal band (mean + sqrt) and the limit is learned 10x
        # slower, so an event just under the limit does not lift the baseline (9 Dec run: 3 of 4 far ends down for
        # 6 min raised the far-ends-down mean from 1.0 to 1.76). The model applies both rules.
        learn = [False] * m.n
        learn[i] = not raw
        m.update(xs, learn=learn)
        return out

    @staticmethod
    def _f(ts, kind, obj, reason, advice, sev="info", ids=None, **kw):
        f = {"ts": ts, "finding": kind, "object": obj, "severity": sev}
        if reason:
            f["reason"] = reason
        f["advice"] = advice
        if ids:
            f["service-ids"] = ids
        f.update(dict((k.replace("_", "-"), v) for k, v in kw.items() if v is not None))
        return f

    def status(self):
        return {"samples": self.samples, "period": round(self.period or 0, 1), "open-faults": len(self.faults),
                "flap-objects": len(self.flaps), "flapping": sorted(o for o, f in self.flaps.items() if f.alert),
                "rates": dict((s, {"mean": round(r.mean, 3), "n": r.n, "alert": r.alert})
                              for s, r in self.rates.items()),
                "event-rate": EVENT_RATE_FROM,
                "state-bytes-est": 16 * len(self.flaps) + 16 * len(SERIES) + 64 * len(self.faults) + 150 * len(self.profiles.p),
                "profiles": len(self.profiles.p),
                "config": self.config()}

    def config(self):
        return {"raise_at": self.raise_at, "clear_at": self.clear_at, "half_life_min": self.half_life_min,
                "alpha": self.alpha, "k": self.k, "min_excess": self.min_excess, "n_above": self.n_above,
                "m2_n_above": self.m2_n_above, "m2_min_excess": self.m2_min_excess,
                "min_excess_frac": self.min_excess_frac, "m4": self.m4_on, "m4_k": self.m4_k, "m4_n": self.m4_n, "m4_q": self.m4_q, "m2_alerts": self.m2_alerts,
                "settle_samples": self.settle_samples, "confirm_samples": self.confirm_samples, "save_min": self.save_min, "flash_kb_day": self.flash_kb_day,
                "s3": self.s3, "s4": self.s4, "traffic_silent_min": self.traffic.silent_min,
                "traffic_step_x": self.traffic.step_x, "traffic_step_min": self.traffic.step_min,
                "err_min": self.errors.err_min,
                "traffic_min_days": self.traffic.min_days, "err_learn_s": self.errors.learn_s,
                "warmup": self.warmup if self.warmup is not None else "auto (1 day, %d samples)" % self.warmup_samples()}


    # ---------------------------------------------------------------------------------------------- v0.2 output
    def health(self):
        """critical: a switch-level fault (global flag) or a rate alert (many objects at once);
        warning: a far-end fault, a fault with services behind it, or a flapping object; else ok."""
        if any(f["kind"] == "global" for f in self.faults.values()) or any(r.alert for r in self.rates.values()):
            return "critical"
        if any(f["severity"] == "warning" or f.get("abn") for f in self.faults.values()) \
                or any(f.alert for f in self.flaps.values()) or any(r.s_alert for r in self.rates.values()) \
                or self.rare.alert or self.traffic.active() or any(c.alert for c in self.errors.codes.values()):
            return "warning"
        return "ok"

    def snapshot(self):
        """Fields of the svc_insights hash (values are JSON text), bounded size."""
        faults = sorted(self.faults.items(), key=lambda kv: (-SEV_RANK.get(kv[1]["severity"], 0), -kv[1]["opened"]))
        fl = [{"object": o, "kind": f["kind"], "reason": f["reason"], "action": f["action"], "severity": f["severity"],
               "since": f["since"], "service-ids": (f.get("service-ids") or [])[:MAX_IDS]} for o, f in faults[:MAX_FAULTS]]
        for i, (d, (o, f)) in enumerate(zip(fl, faults)):
            if "score" in f:
                d["score"] = f["score"]
                if i < 5 or (f.get("abn") and i < 15):          # the explanation only where it is read (size bound)
                    d["why"] = f["why"]
                d["abnormal"] = bool(f.get("abn"))
                if f.get("chronic"):
                    d["chronic"] = True
        flapping = sorted(({"object": o, "score": round(f.score, 2)} for o, f in self.flaps.items() if f.alert),
                          key=lambda d: -d["score"])[:MAX_FAULTS]
        learning = any(r.n < self.warmup_samples() for r in self.rates.values())
        st = {"ts": self.last_ts, "health": self.health(), "samples": self.samples, "period": round(self.period or 0, 1),
              "open-faults": len(self.faults), "faults-shown": len(fl), "flapping": len(flapping),
              "rate-alerts": sorted(n for n, r in self.rates.items() if r.alert), "learning": learning,
              "abnormal": sum(1 for f in self.faults.values() if f.get("abn")),
              "seasonal-alerts": sorted(n for n, r in self.rates.items() if r.s_alert),
              "profiles": len(self.profiles.p),
              "rare-pattern": {"phase": self.rare.phase(), "alert": self.rare.alert, "templates": len(self.rare.seen)},
              "traffic-objects": len(self.traffic.obj), "traffic-alerts": len(self.traffic.active()),
              "traffic-ts": self.traffic_ts, "error-codes": len(self.errors.codes),
              "version": VERSION}
        rates = dict((n, {"now": self.last_x.get(n, 0), "normal": round(r.mean, 2), "alert": r.alert})
                     for n, r in self.rates.items())
        base = dict((n, {"mean": r.mean, "n": r.n}) for n, r in self.rates.items())
        base["ts"] = self.last_ts
        tr = []
        for oid, name, since, o in sorted(self.traffic.active(), key=lambda a: -a[2])[:MAX_TRAFFIC]:
            exp = self.traffic.expect(o, self.traffic_ts or self.last_ts)
            d = {"object": oid, "insight": self.TRAFFIC_FINDING[name][0], "reason": name, "since": since,
                 "now": round(o.ev[-1], 1) if len(o.ev) else 0, "evidence": [round(v, 1) for v in o.ev],
                 "action": svc_traffic.TRAFFIC_ADVICE[name]}
            if exp:
                d["normal"], d["baseline"] = round(exp[0], 1), exp[1]
            tr.append(d)
        now = self.last_ts or self.traffic_ts
        er = sorted(({"code": k, "hour": c.cur, "normal": round(c.mean, 2), "total": c.total, "first": c.first,
                      "last": c.last, "detail": c.detail, "objects": c.objects, "burst": c.alert,
                      "action": svc_traffic.error_advice(k, c.detail)}
                     for k, c in self.errors.codes.items() if now - c.last <= 86400),
                    key=lambda d: -d["last"])[:MAX_ERRORS]
        return {"status": st, "faults": fl, "flapping": flapping, "rates": rates, "traffic": tr, "errors": er,
                "recent": [dict(f, **{"service-ids": f["service-ids"][:MAX_IDS]}) if f.get("service-ids") else f
                           for f in reversed(self.recent)], "baseline": base}

    def load_baseline(self, base, now, max_age=86400):
        """Reuse a saved baseline (from svc_insights) if it is not older than max_age."""
        if not base or now - int(base.get("ts", 0)) > max_age:
            return False
        for n, r in self.rates.items():
            b = base.get(n)
            if isinstance(b, dict):
                r.mean, r.n = float(b.get("mean", 0)), int(b.get("n", 0))
        return True


def compact(findings, bulk=BULK_MIN):
    """Group BULK_MIN+ findings of one sample with the same finding / reason / object kind into one entry
    (e.g. 300 services no-sap closed), so a bulk change does not push everything else out of recent."""
    groups, order = {}, []
    for f in findings:
        key = (f["finding"], f.get("reason"), f["object"].split(" ")[0])
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(f)
    out = []
    for key in order:
        g = groups[key]
        if len(g) < bulk:
            out += g
            continue
        kind = key[2] + ("s" if not key[2].endswith("s") else "")
        e = {"ts": g[0]["ts"], "finding": key[0], "object": "%d %s" % (len(g), kind), "severity": g[0]["severity"],
             "count": len(g), "objects": [x["object"] for x in g[:5]]}
        if key[1]:
            e["reason"] = key[1]
        e["advice"] = g[0].get("advice")
        out.append(e)
    return out


# ------------------------------------------------------------------------------------------------- config file
# key = value lines, '#' comments. Unknown keys and bad values are reported and ignored (defaults kept).
CONFIG_KEYS = {             # key: (type, min, max)
    "raise_at": (float, 0.5, 100.0),       # flap score to raise "flapping"
    "clear_at": (float, 0.0, 50.0),        # flap score to clear it (must be < raise_at)
    "half_life_min": (int, 60, 86400),     # flap score half-life floor, seconds
    "alpha": (float, 0.001, 0.5),          # EWMA learning rate of the event-rate baseline
    "k": (float, 1.0, 10.0),               # rate alert: x > mean + k * sqrt(mean) ...
    "min_excess": (float, 0.5, 100.0),     # ... and x - mean >= min_excess
    "n_above": (int, 1, 10),               # samples in a row above the limit before rate-high
    "min_excess_frac": (float, 0.0, 1.0),  # ... and x - mean >= this share of all objects of the series (0.7.0)
    "warmup": (int, 0, 100000),            # samples before rate alerts (default: one day of samples)
    "m2_n_above": (int, 1, 30),            # M2 seasonal: samples in a row above the expected count
    "m2_min_excess": (float, 0.5, 100.0),  # M2 seasonal: minimum x - expected before seasonal-high
    "m4_k": (int, 1, 60),                  # M4 rare pattern: rare samples among the last m4_n ...
    "m4_n": (int, 1, 60),                  # ... window (samples)
    "m4_q": (float, 0.9, 0.9999),          # M4: threshold = this quantile of the scores while learning
    "settle_samples": (int, 0, 100),       # after a data gap: samples without L3 / M2 / M4 alerts or learning (0.7.1)
    "confirm_samples": (int, 1, 100),      # loaded faults not reported again within this many samples are closed
    "save_min": (int, 1, 1440),            # shortest gap in minutes between two saves of the learned models
    "flash_kb_day": (int, 64, 16384),      # flash writes per day for the state (0.9.2); sets the save gap
    "traffic_silent_min": (float, 0.0, 1e9),  # S4: a silent service needs this many packets/s normally
    "traffic_step_x": (float, 1.5, 1000.0),   # S4: traffic step = this factor above / below the baseline ...
    "traffic_step_min": (float, 0.0, 1e9),    # ... and at least this many packets/s of difference
    "err_min": (int, 1, 100000),           # S3: an error burst needs at least this many errors in the hour
    "traffic_min_days": (float, 0.0, 30.0),   # S4: days of samples of an hour before its baseline is used (test: 0)
    "err_learn_s": (int, 0, 30 * 86400),   # S3: seconds of learning before a new error code is reported
}
# use-case switches (Insights: enable per use case, advise or act mode, alerts as syslog)
CONFIG_CHOICES = {
    "enable": ("yes", "no"),               # no: the detector does not run
    "mode": ("advise",),                   # act is not used for Service Manager (no automatic action)
    "syslog": ("yes", "no"),               # one syslog line per raised / cleared finding
    "m4": ("yes", "no"),                   # M4 rare switch pattern on / off
    "m2_alerts": ("yes", "no"),            # M2 "seasonal-high" alerts (default no since 0.7.0; M2 still learns for L3)
    "sync": ("yes", "no"),                 # VC: a CMM without records learns from the master CMM's records (0.9.0)
    "s3": ("yes", "no"),                   # S3 svcCmm error insights (0.8.0)
    "s4": ("yes", "no"),                   # S4 traffic insights (0.8.0)
}
OPTION_DEFAULTS = {"enable": "yes", "mode": "advise", "syslog": "yes", "sync": "yes"}


def split_options(kw):
    """load_config result -> (Detector kwargs, use-case options with defaults)."""
    det = dict((k, v) for k, v in kw.items() if k not in CONFIG_CHOICES)
    opt = dict(OPTION_DEFAULTS)
    opt.update(dict((k, v) for k, v in kw.items() if k in CONFIG_CHOICES))
    for sw in ("m4", "m2_alerts", "s3", "s4"):          # model switches: go to the Detector as a bool
        if sw in opt:
            det[sw] = opt.pop(sw) == "yes"
    return det, opt


def load_config(path):
    """Return (kwargs for Detector, list of warnings)."""
    kw, warn = {}, []
    try:
        with open(path) as fh:
            lines = fh.read().splitlines()
    except (IOError, OSError) as e:
        return kw, ["config %s not read: %s" % (path, e)]
    for i, line in enumerate(lines, 1):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        if "=" not in line:
            warn.append("config line %d ignored: no '='" % i)
            continue
        key, val = [x.strip() for x in line.split("=", 1)]
        if key in CONFIG_CHOICES:
            if val not in CONFIG_CHOICES[key]:
                warn.append("config line %d ignored: %s=%s not one of %s" % (i, key, val, "/".join(CONFIG_CHOICES[key])))
            else:
                kw[key] = val
            continue
        if key not in CONFIG_KEYS:
            warn.append("config line %d ignored: unknown key %s" % (i, key))
            continue
        typ, lo, hi = CONFIG_KEYS[key]
        try:
            v = typ(val)
        except ValueError:
            warn.append("config line %d ignored: %s=%s is not a %s" % (i, key, val, typ.__name__))
            continue
        if not lo <= v <= hi:
            warn.append("config line %d ignored: %s=%s outside %s..%s" % (i, key, val, lo, hi))
            continue
        kw[key] = v
    if kw.get("clear_at", 1.0) >= kw.get("raise_at", 4.0):
        warn.append("config ignored: clear_at must be below raise_at")
        kw.pop("clear_at", None)
        kw.pop("raise_at", None)
    return kw, warn


# ------------------------------------------------------------------------------------------------- syslog / state
SYSLOG_LEVEL = {"critical": "crit", "warning": "warning", "info": "info"}
SYSLOG_KINDS = ("fault", "fault-closed", "flapping", "flapping-closed", "rate-high", "rate-normal",
                "abnormal", "abnormal-closed", "chronic", "seasonal-high", "seasonal-normal",
                "rare-pattern", "rare-pattern-normal", "silent-service", "silent-service-closed", "traffic-step",
                "traffic-step-closed", "one-way-traffic", "one-way-traffic-closed", "traffic-errors",
                "traffic-errors-closed", "error-new", "error-burst", "error-normal")


def syslog_line(f):
    """One readable line per finding: object, old -> new status, reason, advice."""
    ids = f.get("service-ids")
    svc = " services %s%s" % (",".join(str(i) for i in ids[:10]), "..." if len(ids) > 10 else "") if ids else ""
    st = " %s -> %s" % (f["old-status"], f["new-status"]) if "old-status" in f else ""
    return "%s %s%s%s: %s" % (f["finding"], f["object"], st, svc, f.get("advice", ""))


def send_syslog(f, run=subprocess.call):
    if f["finding"] not in SYSLOG_KINDS:
        return False
    lvl = SYSLOG_LEVEL.get(f.get("severity"), "info")
    try:
        run(["logger", "-t", "svc-insights", "-p", "user." + lvl, syslog_line(f)])
    except OSError:
        return False
    return True


SYSLOG_MAX = 20             # lines per sample; bulk changes are grouped like recent ("300 services no-sap")


def syslog_findings(findings, run=subprocess.call):
    sent = 0
    for f in compact([f for f in findings if f["finding"] in SYSLOG_KINDS]):
        if sent >= SYSLOG_MAX:
            break
        sent += send_syslog(f, run=run)
    return sent


def state_blob(det):
    st = det.snapshot()["baseline"]
    st["models"] = det.models_state()           # profiles + seasonal tables: flash only, not in the Redis hash
    st["faults"] = det.faults_state()           # 0.7.1: open faults, not announced again after restart / takeover
    st["version"] = VERSION
    return zlib.compress(json.dumps(st, separators=(",", ":")).encode(), 6)


def write_blob(blob, path):
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        fh.write(blob)
    os.rename(tmp, path)


def save_state(det, path):
    """Learned state on flash (Redis has no persistence): compact JSON + zlib, written atomically. Returns the blob."""
    blob = state_blob(det)
    write_blob(blob, path)
    return blob


def blob_ts(blob):
    try:
        return int(json.loads(zlib.decompress(blob).decode()).get("ts", 0))
    except (zlib.error, ValueError, UnicodeDecodeError, AttributeError):
        return -1


# ------------------------------------------------------------------------------------------------- VC standby
# 0.9.0. Each CMM of a VC has its own flash and Redis; svcCmm writes svc_ts_* / svc_traffic only on the master. The
# detector on every other CMM (standby: no fresh records in its own Redis) reads the master's records over the VC
# internal network (127.10.<chassis>.65/.66) and learns from them exactly like the master, into its own state file;
# it does not publish, so no syslog twice and nothing in its own Redis. After a takeover it is already up to date.
# Before 0.9.0 the master copied its whole state into Redis (svc_insights_state, up to 4 MB): too big for the 1 MB
# Redis budget of Service Manager, so the copy is gone and old copies are deleted at start.
OLD_STATE_KEYS = ("svc_insights_state", "svc_insights_state_ts")
REDIS_TIMEOUT = 10
# 0.7.2: findings that change the open faults kept in the state: saved right after them (at most every SAVE_GAP s)
STATE_KINDS = frozenset(("fault", "fault-closed", "abnormal", "abnormal-closed", "chronic"))
SAVE_GAP = 60
FIND_GAP = 900             # VC standby: seconds between two looks for the master


def save_due(now, last_save, save_min, dirty):
    """Periodic save every save_min minutes, or soon after an open fault changed."""
    return now - last_save >= 60 * save_min or (dirty and now - last_save >= SAVE_GAP)


# 0.9.2 flash budget. 0.9.1 wrote the whole state every 15 min: 131 KB with 2000 profiles, 236 KB with 900 traffic
# objects, 649 KB with 2000 + 2000 = 12-61 MB a day. Now two files:
#   <state>         learned models + baseline + faults, saved every model_gap() (save_min .. 24 h), and at SIGTERM;
#   <state>.faults  open faults only (small), saved soon after they change (FaultsBudget: >= 60 s apart).
# The models share is 3/4 of flash_kb_day, the faults share 1/4. Losing a few hours of learning at a power cut or a
# reload (no SIGTERM) costs little: the models learn over days, and a VC standby learns from the master's records.
FAULTS_SUFFIX = ".faults"
MODEL_SHARE = 0.75


def model_gap(size, save_min, kb_day):
    """Seconds between two model saves of `size` bytes so the day stays within MODEL_SHARE of kb_day."""
    return int(min(86400, max(60 * save_min, size * 86400.0 / (kb_day * 1024 * MODEL_SHARE))))


class FaultsBudget(object):
    """Open-fault saves: at most every SAVE_GAP s and at most (1 - MODEL_SHARE) of kb_day in any 24 h; when the
    budget is used up (a flapping network), the next save waits until older saves leave the 24 h window."""
    def __init__(self, kb_day):
        self.limit = kb_day * 1024 * (1 - MODEL_SHARE)
        self.done = []                       # (time, bytes) of the saves of the last 24 h

    def ok(self, now, size):
        self.done = [d for d in self.done if now - d[0] < 86400]
        if self.done and now - self.done[-1][0] < SAVE_GAP:
            return False
        return sum(d[1] for d in self.done) + size <= self.limit

    def add(self, now, size):
        self.done.append((now, size))


def faults_blob(det, ts):
    return zlib.compress(json.dumps({"ts": int(ts), "faults": det.faults_state(), "version": VERSION},
                                    separators=(",", ":")).encode(), 6)


def save_faults(det, path, ts):
    blob = faults_blob(det, ts)
    write_blob(blob, path + FAULTS_SUFFIX)
    return blob


def newer_faults(saved, path):
    """Open faults from <state>.faults when that file is newer than the main state, else from the main state."""
    fs = load_state(path + FAULTS_SUFFIX)
    if fs and isinstance(fs.get("faults"), dict) and int(fs.get("ts", 0)) >= int((saved or {}).get("ts", 0)):
        return fs["faults"], int(fs.get("ts", 0))
    return (saved or {}).get("faults"), int((saved or {}).get("ts", 0))


def redis(args, host=None, run=subprocess.check_output, timeout=REDIS_TIMEOUT):
    cmd = ["redis-cli"] + (["-h", host] if host else []) + args
    return run(cmd, timeout=timeout)


def local_addrs():
    out = set()
    for n in range(1, 9):
        for c in (65, 66):
            ip = "127.10.%d.%d" % (n, c)
            s = socket.socket()
            try:
                s.bind((ip, 0))
                out.add(ip)
            except OSError:
                pass
            finally:
                s.close()
    return out


def peer_addrs(local=None):
    local = local_addrs() if local is None else local
    if not local:                               # not a VC CMM (standalone, simulator without mcipc): nothing to do
        return []
    return ["127.10.%d.%d" % (n, c) for n in range(1, 9) for c in (65, 66) if "127.10.%d.%d" % (n, c) not in local]


def newest_summary(host=None, run=subprocess.check_output, timeout=REDIS_TIMEOUT):
    """Score (ts) of the newest svc_ts_summary record, 0 if none / no answer."""
    try:
        out = redis(["--raw", "zrevrange", "svc_ts_summary", "0", "0", "withscores"], host, run, timeout).decode().split()
        return int(float(out[-1])) if len(out) >= 2 else 0
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError, ValueError):
        return 0


def find_master(now, peers, fresh=600, run=subprocess.check_output):
    """The peer whose Redis has fresh svc_ts records (the master's primary CMM), or None."""
    for ip in peers:
        if newest_summary(ip, run, timeout=2) >= now - fresh:
            return ip
    return None


def load_state(path):
    """JSON + zlib (0.6.3+) or plain JSON (0.6.2 and older)."""
    try:
        with open(path, "rb") as fh:
            raw = fh.read()
    except (IOError, OSError):
        return None
    try:
        raw = zlib.decompress(raw)
    except zlib.error:
        pass
    try:
        return json.loads(raw.decode())
    except (ValueError, UnicodeDecodeError):
        return None


class Log(object):
    """stdout, or a file rotated at max_bytes (one .1 backup) so /flash never fills."""
    def __init__(self, path=None, max_bytes=1 << 20):
        self.path, self.max = path, max_bytes

    def __call__(self, line):
        if not self.path:
            print(line, flush=True)
            return
        try:
            if os.path.getsize(self.path) > self.max:
                os.rename(self.path, self.path + ".1")
        except OSError:
            pass
        with open(self.path, "a") as f:
            f.write(line + "\n")


def publish(snap, run=subprocess.check_output):
    """HSET svc_insights <field> <json> ... in one redis-cli call (arguments, no shell quoting)."""
    args = ["redis-cli", "hset", INSIGHTS_KEY]
    for k in sorted(snap):
        args += [k, json.dumps(snap[k], separators=(",", ":"))]
    run(args, timeout=REDIS_TIMEOUT)
    return sum(len(a) for a in args[3:])


def resp(args, host="127.0.0.1", port=6379, timeout=REDIS_TIMEOUT):
    """Minimal Redis client (RESP over TCP), for the AOS CLI context: the CLI runs in /vroot where redis-cli is
    missing. Returns str / int / None / list (nested lists for arrays)."""
    s = socket.create_connection((host, port), timeout)
    f = None
    try:
        s.sendall(("*%d\r\n" % len(args) + "".join("$%d\r\n%s\r\n" % (len(a.encode()), a) for a in args)).encode())
        f = s.makefile("rb")

        def read():
            line = f.readline()
            if not line:
                raise OSError("redis: connection closed")
            t, v = line[:1], line[1:-2]
            if t == b"+":
                return v.decode()
            if t == b"-":
                raise OSError("redis: " + v.decode())
            if t == b":":
                return int(v)
            if t == b"$":
                n = int(v)
                if n < 0:
                    return None
                d = f.read(n + 2)
                return d[:-2].decode()
            if t == b"*":
                n = int(v)
                return None if n < 0 else [read() for _ in range(n)]
            raise OSError("redis: bad reply %r" % line[:40])
        return read()
    finally:
        if f is not None:
            f.close()                           # the makefile holds a reference: close it too, or the socket stays open
        s.close()


def read_insights(run=subprocess.check_output):
    try:
        out = run(["redis-cli", "--raw", "hgetall", INSIGHTS_KEY], timeout=REDIS_TIMEOUT).decode().splitlines()
    except (FileNotFoundError, PermissionError):     # AOS CLI (/vroot): no redis-cli, talk RESP directly
        out = resp(["HGETALL", INSIGHTS_KEY]) or []
    return dict((out[i], json.loads(out[i + 1])) for i in range(0, len(out) - 1, 2))


# ------------------------------------------------------------------------------------------------------------
def group_samples(data, since=0):
    """dump dict -> [(ts, [(kind, rec)], summary)] in ts order."""
    by = {}
    for kind in KEYS:
        for r in data.get(kind, []):
            if r.get("ts", 0) > since:
                by.setdefault(r["ts"], [[], None])[0].append((kind, r))
    for r in data.get("summary", []):
        if r.get("ts", 0) > since:
            by.setdefault(r["ts"], [[], None])[1] = r
    return [(ts, v[0], v[1]) for ts, v in sorted(by.items())]


def run_samples(det, samples, emit):
    t0 = time.process_time()
    for ts, recs, summ in samples:
        for f in det.update(ts, recs, summ):
            emit(f)
    return time.process_time() - t0


def traffic_samples(recs):
    """svc_traffic records -> [(ts, [records])] in ts order (a live read is one sample; a dump may hold many)."""
    by = {}
    for r in recs:
        by.setdefault(int(r.get("ts", 0)), []).append(r)
    return sorted(by.items())


def run_s34(det, traffic, errors, emit):
    """0.8.0: errors first (they carry their own ts), then each traffic sample not used yet."""
    for f in det.update_errors(errors or []):
        emit(f)
    for ts, recs in traffic_samples(traffic or []):
        for f in det.update_traffic(ts, recs):
            emit(f)


def fetch_s34(src, det):
    """(traffic records, error records) from Redis; missing keys / old svcCmm give empty lists."""
    tr, er = [], []
    try:
        if det.s4:
            tr = [r for r in src.fetch_hash(TRAFFIC_KEY) if int(r.get("ts", 0)) > det.traffic_ts]
        if det.s3:
            er = src.fetch(ERROR_KEY, det.error_ts)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError, ValueError):
        pass
    return tr, er


TRAFFIC_FIELDS = ("ts", "rx-pkts", "tx-pkts", "rx-bytes", "tx-bytes", "period", "reset")


def traffic_rec(a):
    """0.9.0 svc_traffic value: [ts, rx-pkts, tx-pkts, rx-bytes, tx-bytes, period, reset, service-id] or
    [..., reset, "far-end", bvlan (SPB only)] -> the record dict used before (JSON objects still accepted)."""
    if isinstance(a, dict):
        return a
    r = dict(zip(TRAFFIC_FIELDS, a[:7]))
    if r.pop("reset", 0):
        r["reset"] = 1                           # same as the JSON object form: the key only when set
    if len(a) > 7:
        if isinstance(a[7], str):
            r["far-end"] = a[7]
            if len(a) > 8:
                r["bvlan"] = a[8]
        else:
            r["service-id"] = a[7]
    return r


def json_lines(text):
    out = []
    for l in text.splitlines():
        l = l.strip()
        if l.startswith("{") or l.startswith("["):
            try:
                v = json.loads(l)
            except ValueError:
                continue
            out.append(traffic_rec(v) if isinstance(v, list) else v)
    return out


class LocalRedis(object):
    """Redis of this CMM, or (host) of the VC master's CMM for a standby (0.9.0)."""
    def __init__(self, host=None):
        self.host = host

    def _cli(self, args):
        return subprocess.check_output(["redis-cli"] + (["-h", self.host] if self.host else []) + args,
                                       timeout=REDIS_TIMEOUT)

    def fetch(self, key, since):
        return json_lines(self._cli(["--raw", "zrangebyscore", key, "(%d" % since, "+inf"]).decode())

    def fetch_hash(self, key):
        """Values of a hash of JSON records (svc_traffic: one field per object, overwritten each sample)."""
        return json_lines(self._cli(["--raw", "hvals", key]).decode())

    def now(self):
        return int(time.time())


class DutRedis(object):
    def __init__(self, ip):
        tests = os.environ.get("SVC_TESTS", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                         "..", "..", "svc-telemetry-tests"))
        sys.path.insert(0, os.path.join(tests, "lib"))
        from dutlib import Dut
        self.d = Dut(ip)

    def fetch(self, key, since):
        return self.d.records(key, since + 1)

    def fetch_hash(self, key):
        return json_lines(self.d.root("redis-cli --raw hvals %s" % key))

    def now(self):
        return self.d.now()


def fetch_all(src, since):
    return dict((k, src.fetch("svc_ts_" + k, since)) for k in KEYS + ("summary",))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("replay")
    p.add_argument("dump")
    p.add_argument("--warmup", type=int)
    p = sub.add_parser("live")
    p.add_argument("--dut")
    p.add_argument("--samples", type=int, default=0)
    p.add_argument("--warmup", type=int)
    p.add_argument("--publish", action="store_true", help="write the svc_insights hash (local redis-cli only)")
    p.add_argument("--log", help="write findings and STATUS lines to this file (rotated at 1 MB) instead of stdout")
    p.add_argument("--config", help="key = value file with thresholds (see CONFIG_KEYS); --warmup overrides")
    p.add_argument("--state", help="learned state file on flash (saved hourly and at stop, loaded at start)")
    p = sub.add_parser("dump")
    p.add_argument("--dut", required=True)
    p.add_argument("out")
    a = ap.parse_args()
    out = Log(getattr(a, "log", None))
    emit = lambda f: out(json.dumps(f))
    if a.cmd == "replay":
        det = Detector(warmup=a.warmup)
        data = json.load(open(a.dump))
        samples = group_samples(data)
        cpu = run_samples(det, samples, emit)
        run_s34(det, data.get("traffic"), data.get("error"), emit)
        st = det.status()
        st["cpu-ms-total"] = round(cpu * 1000, 1)
        st["cpu-ms-per-sample"] = round(cpu * 1000 / max(len(samples), 1), 3)
        print("STATUS " + json.dumps(st))
    elif a.cmd == "dump":
        src = DutRedis(a.dut)
        data = fetch_all(src, 0)
        data["traffic"], data["error"] = src.fetch_hash(TRAFFIC_KEY), src.fetch(ERROR_KEY, 0)
        json.dump(data, open(a.out, "w"))
    elif a.cmd == "live":
        src = DutRedis(a.dut) if a.dut else LocalRedis()
        kw = {}
        if a.config:
            kw, warn = load_config(a.config)
            for w in warn:
                out("STATUS " + w)
        kw, opt = split_options(kw)
        if opt["enable"] != "yes":
            out("STATUS disabled in the config (enable = no): not running")
            return
        if a.warmup is not None:
            kw["warmup"] = a.warmup
        use_syslog = a.publish and opt["syslog"] == "yes"
        use_sync = a.publish and a.state and opt["sync"] == "yes"
        if a.publish and a.dut:
            ap.error("--publish needs local redis-cli (run on the switch)")

        def make_det(announce=True):
            det = Detector(**kw)
            if announce:
                out("STATUS start v%s config %s options %s" % (VERSION, json.dumps(det.config(), sort_keys=True),
                                                               json.dumps(opt, sort_keys=True)))
                out("STATUS event-rate model: %s" % EVENT_RATE_FROM)
            loaded = False
            if a.publish:
                try:
                    loaded = det.load_baseline(read_insights().get("baseline"), src.now())
                    if loaded:
                        out("STATUS baseline reloaded from " + INSIGHTS_KEY)
                except (subprocess.CalledProcessError, subprocess.TimeoutExpired, ValueError, OSError):
                    pass
            saved = load_state(a.state) if a.state else None
            if not loaded and a.state and det.load_baseline(saved, src.now(), max_age=7 * 86400):
                loaded = True
                out("STATUS baseline reloaded from " + a.state)
            if saved and saved.get("models") and src.now() - int(saved.get("ts", 0)) <= 30 * 86400:
                det.load_models(saved["models"])
                out("STATUS models reloaded from %s (%d profiles)" % (a.state, len(det.profiles.p)))
            faults, fts = newer_faults(saved, a.state) if a.state else (None, 0)
            if faults and src.now() - fts <= 86400:
                n = det.load_faults(faults)
                if n:
                    out("STATUS %d open faults reloaded from %s (closed if not reported within %d samples)"
                        % (n, a.state, det.confirm_samples))
            if loaded:
                det.settle = det.settle_samples     # restart / takeover: the first samples follow a gap
            return det

        det = make_det()
        state = {"det": det}
        standby = False                          # VC: the records are in the master CMM's Redis; we learn from them
        if a.state:
            def _stop(signum, frame):
                try:
                    save_state(state["det"], a.state)
                finally:
                    sys.exit(0)
            signal.signal(signal.SIGTERM, _stop)
        old_keys = bool(a.publish)               # 0.9.0: state copies of older versions (up to 4 MB) out of Redis

        def del_old_keys():
            try:
                redis(["del"] + list(OLD_STATE_KEYS))
                return False
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
                return True                      # Redis not up yet: again when it answers
        if old_keys:
            old_keys = del_old_keys()
        last_save = time.time()
        mgap, fbud = 60 * det.save_min, FaultsBudget(det.flash_kb_day)
        since = src.now() - 3600 - 700          # rebuild state from the last hour (hourly repeat)
        n = 0
        first = True
        cur = src                                # where the records are read: our Redis, or the master's (standby)
        last_new = time.time()                   # last time cur had new records
        next_find = 0
        dirty = False                            # an open fault changed since the last save
        peers = peer_addrs() if use_sync else []
        redis_down = False
        while True:
            if standby and newest_summary() >= src.now() - 3 * max(60, int(det.period or 60)):
                standby = False                  # takeover: svcCmm writes into our Redis now; learned state kept
                cur = src
                last_new = time.time()
                out("STATUS records in the local Redis again: active (learned as standby, no re-learning)")
            try:
                samples = group_samples(fetch_all(cur, since))
                if redis_down:
                    redis_down = False
                    out("STATUS Redis answers again")
                if old_keys and cur is src:
                    old_keys = del_old_keys()
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError, ValueError):
                samples = []                     # master unreachable: found again below
                if not redis_down:               # 0.9.1: Redis not up yet (boot) or restarted: keep waiting
                    redis_down = True
                    out("STATUS %s Redis not answering: waiting for it" % (cur.host or "local"))
            if first and len(samples) > 1:      # history: rebuild open faults and flap scores, do not learn rates
                det.replaying = True
                run_samples(det, samples[:-1], lambda f: None)
                det.replaying = False
                samples = samples[-1:]
            first = False
            buf = []
            # a standby only logs (findings.log): syslog and svc_insights come from the master
            sink = (lambda f: (emit(f), buf.append(f))) if not standby else emit
            run_samples(det, samples, sink)
            if samples:                          # 0.8.0: S3 errors and S4 traffic, from the same Redis
                tr, er = fetch_s34(cur, det)
                run_s34(det, tr, er, sink)
            if use_syslog:
                syslog_findings(buf)
            dirty = dirty or any(f.get("finding") in STATE_KINDS for f in buf)
            if samples:
                last_new = time.time()
                since = samples[-1][0]
                n += len(samples)
                out("STATUS " + json.dumps(det.status()))
                if a.publish and not standby:
                    try:
                        publish(det.snapshot())
                    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
                        out("STATUS svc_insights not written: Redis not answering")
                now = time.time()
                if a.state and now - last_save >= mgap:
                    dirty = False
                    try:
                        blob = save_state(det, a.state)
                        g = model_gap(len(blob), det.save_min, det.flash_kb_day)
                        if g != mgap:
                            out("STATUS state %d KB: saved every %d min (flash %d KB a day)"
                                % (len(blob) // 1024, g // 60, det.flash_kb_day))
                        mgap = g
                    except (IOError, OSError) as e:
                        out("STATUS state not saved: %s" % e)
                    last_save = now
                elif a.state and dirty:
                    blob = faults_blob(det, det.last_ts or src.now())
                    if fbud.ok(now, len(blob)):
                        dirty = False
                        try:
                            write_blob(blob, a.state + FAULTS_SUFFIX)
                            fbud.add(now, len(blob))
                        except (IOError, OSError) as e:
                            out("STATUS faults not saved: %s" % e)
            elif peers and time.time() - last_new >= 600 and time.time() >= next_find:
                next_find = time.time() + FIND_GAP               # (re)find the master every 15 min
                master = find_master(src.now(), peers)
                if master and (not standby or master != cur.host):
                    out("STATUS standby: no new records here, %s has them (VC master); learning from its records"
                        % master)
                    standby, cur, first = True, LocalRedis(master), True
                    since = min(since, src.now() - 3600 - 700)
                    last_new = time.time()
            if a.samples and n >= a.samples:
                break
            time.sleep(max(10, min(60, int(det.period or 60))))
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
