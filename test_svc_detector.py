#!/usr/bin/env python3
"""Unit tests for svc_detector (stdlib unittest): python3 -m unittest test_svc_detector -v"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json  # noqa: E402
import svc_detector  # noqa: E402
import svc_models  # noqa: E402
import tempfile  # noqa: E402
from svc_detector import Detector, group_samples  # noqa: E402


class SharedEventRate(unittest.TestCase):
    """0.9.4: layer 3 runs on the shared EventRate model of switch-agent-core (>= 1.0.10), or on the built-in copy
    when the core is not installed (it is not built for every telemetry platform yet)."""

    @unittest.skipUnless(svc_detector.SharedEventRate, "switch-agent-core not found: " + svc_detector.SHARED_FROM)
    def test_layer3_uses_the_shared_model(self):
        self.assertIs(svc_detector.EventRate, svc_detector.SharedEventRate)
        self.assertEqual(svc_detector.EventRate.__module__, "agent_core.ml_groups")
        det = Detector()
        r = det.rates["far-ends-down"]
        self.assertIs(r.model, det.rate_model)
        r.mean, r.n = 1.5, 7                       # load_baseline writes these: they land in the model
        self.assertEqual((det.rate_model.mean[r.i], det.rate_model.count[r.i]), (1.5, 7))
        self.assertTrue(det.status()["event-rate"].startswith("shared EventRate from "))

    def outage(self):
        det = Detector(warmup=5)
        out = []
        for i in range(8):
            out += det.update(T0 + i * P, [], {"ts": T0 + i * P, "far-ends": [4, 0], "services": {"spb": [0, 0]}})
        for i in range(8, 11):
            out += det.update(T0 + i * P, [], {"ts": T0 + i * P, "far-ends": [4, 4], "services": {"spb": [0, 0]}})
        return det, [f["finding"] for f in out]

    def test_without_the_core_the_builtin_runs_layer3(self):
        saved = svc_detector.EventRate
        try:
            svc_detector.EventRate = svc_detector.BuiltinEventRate
            det, names = self.outage()
            self.assertIsInstance(det.rate_model, svc_detector.BuiltinEventRate)
            self.assertIn("rate-high", names, "layer 3 still runs without switch-agent-core")
            r = det.rates["far-ends-down"]
            r.mean, r.n = 2.0, 4                   # a saved baseline loads into the built-in model
            self.assertEqual((det.rate_model.mean[r.i], det.rate_model.count[r.i]), (2.0, 4))
        finally:
            svc_detector.EventRate = saved

    @unittest.skipUnless(svc_detector.SharedEventRate, "switch-agent-core not found: " + svc_detector.SHARED_FROM)
    def test_builtin_same_as_shared(self):
        """Random counts, objects, expected counts and learn flags: same hot / over / limits / means, sample by sample."""
        import random
        rnd = random.Random(7)
        a = svc_detector.SharedEventRate(5, warm=20)
        b = svc_detector.BuiltinEventRate(5, warm=20)
        for t in range(3000):
            x = [float(rnd.choice([0, 0, 0, 1, 2, 3, 5, 9, 20])) for _ in range(5)]
            objs = [rnd.randint(0, 200) for _ in range(5)]
            exp = [rnd.choice([None, None, 4.0, 30.0]) for _ in range(5)]
            learn = None if t % 7 else [rnd.random() < 0.5 for _ in range(5)]
            self.assertEqual(a.over(x, objs), b.over(x, objs))
            self.assertEqual(a.hot(x, exp, objs), b.hot(x, exp, objs))
            self.assertEqual([(a.limit(i), a.band(i)) for i in range(5)], [(b.limit(i), b.band(i)) for i in range(5)])
            a.update(x, learn=learn, objects=objs)
            b.update(x, learn=learn, objects=objs)
            self.assertEqual((list(a.mean), list(a.count)), (list(b.mean), list(b.count)))

HERE = os.path.dirname(os.path.abspath(__file__))
T0 = 1796700000
P = 600


def summ(i, **kw):
    r = {"ts": T0 + i * P, "services": {"vxlan": [8, 0]}, "far-ends": [4, 0]}
    r.update(kw)
    return r


def run(det, samples):
    """samples: list of (i, [(kind, rec)], summary or None) -> list of findings."""
    out = []
    for i, recs, s in samples:
        ts = T0 + i * P
        recs = [(k, dict(r, ts=ts)) for k, r in recs]
        out += det.update(ts, recs, s if s is not None else summ(i))
    return out


def kinds(fs, kind):
    return [f for f in fs if f["finding"] == kind]


class StandardModels(unittest.TestCase):
    """0.10.0: svc_ml.py, the standard models every learned layer is built on."""

    def test_ewma(self):
        import svc_ml
        self.assertEqual(svc_ml.ewma(-1.0, 7, 0.1), 7.0)
        self.assertAlmostEqual(svc_ml.ewma(10.0, 20, 0.1), 11.0)
        self.assertAlmostEqual(svc_ml.ewma_decay(8.0, 60, 60), 4.0)
        self.assertEqual(svc_ml.ewma_decay(8.0, 0, 60), 8.0)

    def test_robust_z_ignores_one_outlier(self):
        import svc_ml
        z, m, sc = svc_ml.robust_z(10.0, [1, 2, 3, 2, 1000], 0.1)
        self.assertEqual(m, 2.0)
        self.assertAlmostEqual(sc, 1.4826)
        self.assertAlmostEqual(z, 8.0 / 1.4826)
        self.assertEqual(svc_ml.robust_z(5.0, [5, 5, 5], 0.5)[2], 0.5)       # MAD 0: the minimum scale

    def test_page_hinkley_and_cusum(self):
        import svc_ml
        up = dn = 0.0
        for r in (1.0, 1.0, 1.0):
            up, dn = svc_ml.page_hinkley(up, dn, r, 0.5)
        self.assertAlmostEqual(up, 1.5)
        self.assertEqual(dn, 0.0)
        self.assertEqual(svc_ml.cusum(0.0, 0.01, 0.02, 0.001), 0.0)
        self.assertAlmostEqual(svc_ml.cusum(0.0, 0.05, 0.02, 0.001), 0.029)
        self.assertEqual(svc_ml.flatline(2, True), 3)
        self.assertEqual(svc_ml.flatline(2, False), 0)
        self.assertTrue(svc_ml.rare_state(1, 10, 0.25))
        self.assertFalse(svc_ml.rare_state(5, 10, 0.25))

    def test_m1_robust_z(self):
        """M1: a down as long as the object's usual ones is normal, one 20x longer is abnormal."""
        p = svc_models.Profile()
        for i in range(10):
            p.add_episode(1797400000 + 86400 * i, 300 + 30 * (i % 3), 1797400000 + 86400 * i + 400)
        usual, _ = p.score(300, 1797400000 + 86400 * 11, "far-end-unreachable", "far_end")
        long_, why = p.score(6000, 1797400000 + 86400 * 11, "far-end-unreachable", "far_end")
        self.assertLess(usual, svc_models.NORMAL_AT)
        self.assertGreaterEqual(long_, svc_models.ABNORMAL_AT, why)

    def test_s4_page_hinkley_finds_lasting_x3(self):
        """S4: a x3 step that lasts is found by Page-Hinkley (the 0.9.4 x4 rule never found it); a single x3
        burst is not."""
        import svc_traffic
        t = svc_traffic.Traffic(min_days=0)
        ts = 1797400000 - 1797400000 % 3600
        rec = lambda n: {"service-id": 1, "rx-pkts": n, "tx-pkts": n, "period": 60}     # one hour slot
        for i in range(10):
            t.step(ts + 60 * i, rec(30000))
        burst = t.step(ts + 60 * 10, rec(90000)) + t.step(ts + 60 * 11, rec(30000))
        self.assertEqual(burst, [])
        got = [x[:2] for i in range(12, 50) for x in t.step(ts + 60 * i, rec(90000))]
        self.assertEqual(got, [("step-up", True)])


class Layer1Rules(unittest.TestCase):
    def test_fault_open_hourly_repeat_close(self):
        det = Detector(warmup=1000)
        fe_down = ("far_end", {"far-end": "2.2.2.2", "reason": "far-end-unreachable", "service-ids": [104],
                               "changes": 1, "down-seconds": 300, "last-change": T0 - 300})
        fe_rep = ("far_end", {"far-end": "2.2.2.2", "reason": "far-end-unreachable", "service-ids": [104]})
        fe_up = ("far_end", {"far-end": "2.2.2.2", "changes": 1, "down-seconds": 100})
        fs = run(det, [(0, [fe_down], None), (1, [], None), (6, [fe_rep], None), (7, [fe_up], None)])
        self.assertEqual(len(kinds(fs, "fault")), 1, "hourly repeat must not open a second finding")
        f = kinds(fs, "fault")[0]
        self.assertEqual(f["severity"], "warning")
        self.assertIn("routing", f["advice"])
        self.assertEqual(f["service-ids"], [104])
        c = kinds(fs, "fault-closed")
        self.assertEqual(len(c), 1)
        self.assertEqual(c[0]["advice"], "recovered")
        self.assertEqual(c[0]["service-ids"], [104], "recovery record has no service-ids: keep the ones of the fault")

    def test_spb_far_end_advice(self):
        det = Detector(warmup=1000)
        fs = run(det, [(0, [("far_end", {"far-end": "00:e0:b1:aa:bb:01", "bvlan": 4000,
                                         "reason": "far-end-unreachable"})], None)])
        self.assertIn("ISIS-SPB", kinds(fs, "fault")[0]["advice"])

    def test_reason_change_and_cleared(self):
        det = Detector(warmup=1000)
        s1 = ("service", {"service-id": 7, "reason": "no-sap"})
        s2 = ("service", {"service-id": 7, "reason": "no-sap-up", "saps-total": 2})
        s3 = ("service", {"service-id": 7, "cleared": 1})
        fs = run(det, [(0, [s1], None), (1, [s2], None), (2, [s3], None)])
        self.assertEqual([f["reason"] for f in kinds(fs, "fault")], ["no-sap", "no-sap-up"])
        self.assertEqual(kinds(fs, "fault")[0]["severity"], "info")
        self.assertIn("removed", kinds(fs, "fault-closed")[0]["advice"])

    def test_every_reason_has_an_action(self):
        det = Detector(warmup=1000)
        reasons = ["vrf-not-ready", "no-sap", "no-sap-up", "no-bind:spb-admin-down", "no-bind:no-spb-peer",
                   "no-bind:no-remote-beb-isid", "no-bind:auto-discover-off", "no-bind:no-far-end",
                   "no-bind:head-end-no-static-sdp", "binds-down", "license-suppressed"]
        recs = [("service", {"service-id": i, "reason": r}) for i, r in enumerate(reasons)]
        recs += [("port", {"port": "1/1/3", "reason": "port-oper-down", "saps-down": 1, "service-ids": [1]}),
                 ("far_end", {"far-end": "1.1.1.1", "reason": "local-source-missing"}),
                 ("far_end", {"far-end": "00:e0:b1:00:00:01", "reason": "far-end-removed"})]
        fs = kinds(run(det, [(0, recs, None)]), "fault")
        self.assertEqual(len(fs), len(recs))
        for f in fs:
            self.assertNotEqual(f["advice"], "see the reason", f["reason"])

    def test_global_flags(self):
        det = Detector(warmup=1000)
        g1 = ("global", {"vxlan-source-ip-missing": 1, "spb-admin-down": 1})
        g2 = ("global", {"spb-admin-down": 1})
        g3 = ("global", {"cleared": 1})
        fs = run(det, [(0, [g1], None), (1, [], None), (2, [g2], None), (3, [g3], None)])
        opened = sorted(f["object"] for f in kinds(fs, "fault"))
        self.assertEqual(opened, ["global spb-admin-down", "global vxlan-source-ip-missing"])
        closed = [(f["ts"] - T0) // P for f in kinds(fs, "fault-closed")]
        self.assertEqual(sorted(closed), [2, 3])
        self.assertTrue(all("affected" in f["advice"] for f in kinds(fs, "fault")))


class Layer2Flap(unittest.TestCase):
    def test_raise_and_clear(self):
        det = Detector(warmup=1000)
        flap = ("far_end", {"far-end": "3.3.3.3", "service-ids": [105], "changes": 4, "down-seconds": 31})
        fs = run(det, [(0, [flap], None)] + [(i, [], None) for i in range(1, 20)])
        r = kinds(fs, "flapping")
        self.assertEqual(len(r), 1)
        self.assertEqual(r[0]["service-ids"], [105])
        c = kinds(fs, "flapping-closed")
        self.assertEqual(len(c), 1)
        # H = 30 min = 3 samples: 4 -> below 1 after 2 half-lives + 1 sample
        self.assertEqual((c[0]["ts"] - T0) // P, 7)

    def test_slow_flap_accumulates(self):
        det = Detector(warmup=1000)
        one = ("port", {"port": "1/1/5", "service-ids": [1], "changes": 1})
        fs = run(det, [(i, [one], None) for i in range(10)])
        self.assertEqual(len(kinds(fs, "flapping")), 1, "1 change per sample must raise after a few samples")

    def test_single_change_does_not_raise(self):
        det = Detector(warmup=1000)
        one = ("port", {"port": "1/1/5", "reason": "port-oper-down", "changes": 1})
        self.assertEqual(kinds(run(det, [(0, [one], None)]), "flapping"), [])


class Layer3Rate(unittest.TestCase):
    def test_outage_raises_once_and_clears(self):
        det = Detector(warmup=10)
        samples = [(i, [], None) for i in range(20)]
        samples += [(20 + i, [], summ(20 + i, **{"far-ends": [4, 3]})) for i in range(3)]
        samples += [(23 + i, [], None) for i in range(3)]
        fs = run(det, samples)
        hi = kinds(fs, "rate-high")
        self.assertEqual([f["reason"] for f in hi], ["far-ends-down"])
        self.assertEqual((hi[0]["ts"] - T0) // P, 21, "needs 2 samples in a row")
        self.assertEqual(len(kinds(fs, "rate-normal")), 1)
        self.assertLess(det.rates["far-ends-down"].mean, 0.5, "anomalous samples are not learned")

    def test_no_alarm_during_warmup_or_on_one_sample(self):
        det = Detector(warmup=10)
        samples = [(0, [], summ(0, **{"far-ends": [4, 4]}))] + [(i, [], None) for i in range(1, 20)]
        samples += [(20, [], summ(20, **{"far-ends": [4, 4]}))] + [(21, [], None)]
        self.assertEqual(kinds(run(det, samples), "rate-high"), [])

    def test_stable_high_level_is_normal(self):
        det = Detector(warmup=10)
        samples = [(i, [], summ(i, services={"vxlan": [8, 3]})) for i in range(40)]
        self.assertEqual(kinds(run(det, samples), "rate-high"), [])


class Plumbing(unittest.TestCase):
    def test_group_samples_and_period(self):
        data = {"far_end": [{"ts": T0 + P, "far-end": "1.1.1.1", "reason": "far-end-unreachable"}],
                "summary": [{"ts": T0}, {"ts": T0 + P}]}
        g = group_samples(data)
        self.assertEqual([x[0] for x in g], [T0, T0 + P])
        self.assertEqual(len(g[1][1]), 1)
        det = Detector()
        for ts, recs, s in g:
            det.update(ts, recs, s)
        self.assertEqual(round(det.period), P)
        self.assertEqual(det.warmup_samples(), 144)


class Output(unittest.TestCase):
    FE = {"far-end": "20.20.20.2", "reason": "far-end-unreachable", "service-ids": [102], "last-change": T0}

    def test_snapshot_health_and_fields(self):
        det = Detector(warmup=5)
        run(det, [(0, [], None)])
        self.assertEqual(det.snapshot()["status"]["health"], "ok")
        run(det, [(1, [("service", {"service-id": 7, "reason": "no-sap"})], None)])
        self.assertEqual(det.snapshot()["status"]["health"], "ok", "info fault only")
        run(det, [(2, [("far_end", self.FE)], None)])
        sn = det.snapshot()
        self.assertEqual(sn["status"]["health"], "warning")
        self.assertEqual(sn["faults"][0]["object"], "far-end 20.20.20.2", "warning first")
        self.assertIn("routing", sn["faults"][0]["action"])
        self.assertEqual(set(sn), {"status", "faults", "flapping", "rates", "recent", "baseline", "traffic", "errors"})
        run(det, [(3, [("global", {"spb-admin-down": 1})], None)])
        self.assertEqual(det.snapshot()["status"]["health"], "critical")
        self.assertEqual(det.snapshot()["recent"][0]["finding"], "fault", "newest first")

    def test_bounded_size(self):
        det = Detector(warmup=5)
        recs = [("service", {"service-id": i, "reason": "no-sap", "service-ids": list(range(50))}) for i in range(3000)]
        run(det, [(0, recs, None)])
        sn = det.snapshot()
        self.assertEqual(len(sn["faults"]), svc_detector.MAX_FAULTS)
        self.assertEqual(sn["status"]["open-faults"], 3000)
        self.assertLessEqual(len(sn["recent"]), svc_detector.MAX_RECENT)
        size = sum(len(json.dumps(v)) for v in sn.values())
        self.assertLess(size, 64 * 1024, size)

    def test_publish_args_and_baseline_reload(self):
        det = Detector(warmup=3)
        run(det, [(i, [], summ(i, **{"far-ends": [4, 1]})) for i in range(6)])
        got = []
        svc_detector.publish(det.snapshot(), run=lambda a, timeout: got.append(a))
        args = got[0]
        self.assertEqual(args[:3], ["redis-cli", "hset", "svc_insights"])
        h = dict(zip(args[3::2], (json.loads(v) for v in args[4::2])))
        det2 = Detector(warmup=3)
        self.assertTrue(det2.load_baseline(h["baseline"], now=T0 + 6 * P))
        self.assertEqual(det2.rates["far-ends-down"].n, 6)
        self.assertAlmostEqual(det2.rates["far-ends-down"].mean, 1.0)
        self.assertFalse(Detector().load_baseline(h["baseline"], now=T0 + 3 * 86400), "too old")


class V03(unittest.TestCase):
    def test_replay_rebuilds_faults_but_does_not_learn(self):
        det = Detector(warmup=3)
        det.replaying = True
        fs = run(det, [(0, [("service", {"service-id": 7, "reason": "no-sap"})], summ(0, saps=[2000, 2000]))]
                 + [(i, [], summ(i, saps=[2000, 2000])) for i in range(1, 10)])
        det.replaying = False
        self.assertIn("service 7", det.faults, "open fault rebuilt")
        self.assertEqual(det.rates["saps-down"].n, 0, "history not learned")
        self.assertEqual(kinds(fs, "rate-high"), [])
        self.assertEqual(det.recent, [], "history not in recent")
        run(det, [(10, [], summ(10, saps=[2000, 0]))])
        self.assertEqual(det.rates["saps-down"].n, 1)
        self.assertEqual(det.rates["saps-down"].mean, 0)

    def test_bulk_close_is_one_recent_entry(self):
        det = Detector(warmup=3)
        run(det, [(0, [("service", {"service-id": i, "reason": "no-sap"}) for i in range(300)]
                   + [("far_end", Output.FE)], None)])
        self.assertEqual(len(det.recent), 2)
        bulk = [f for f in det.recent if f.get("count")][0]
        self.assertEqual((bulk["object"], bulk["count"], bulk["reason"]), ("300 services", 300, "no-sap"))
        self.assertEqual(len(bulk["objects"]), 5)
        fs = run(det, [(1, [("service", {"service-id": i, "cleared": 1}) for i in range(300)], None)])
        self.assertEqual(len(fs), 300, "emitted findings stay one per object")
        self.assertEqual(det.recent[-1]["finding"], "fault-closed")
        self.assertEqual(det.recent[-1]["count"], 300)

    def test_small_groups_stay_individual(self):
        out = svc_detector.compact([{"ts": 1, "finding": "fault", "object": "service %d" % i, "severity": "info",
                                     "reason": "no-sap", "advice": "x"} for i in range(4)])
        self.assertEqual(len(out), 4)


class Tuning(unittest.TestCase):
    def test_lab_outage_3_of_4_far_ends_with_one_always_down(self):
        """9 Dec 24 h run: far end 9.9.9.9 always down (mean ~1.04), port down -> 4 of 4 for 6 samples."""
        det = Detector(warmup=10)
        base = [(i, [], summ(i, **{"far-ends": [4, 1]})) for i in range(30)]
        base[5] = (5, [], summ(5, **{"far-ends": [4, 2]}))           # a little noise -> mean slightly above 1
        out = [(30 + i, [], summ(30 + i, **{"far-ends": [4, 4]})) for i in range(6)]
        back = [(36 + i, [], summ(36 + i, **{"far-ends": [4, 1]})) for i in range(3)]
        fs = run(det, base + out + back)
        hi = kinds(fs, "rate-high")
        self.assertEqual([f["reason"] for f in hi], ["far-ends-down"])
        self.assertEqual((hi[0]["ts"] - T0) // P, 31)
        self.assertEqual(len(kinds(fs, "rate-normal")), 1)
        self.assertLess(det.rates["far-ends-down"].mean, 1.1, "outage not learned")

    def test_two_extra_objects_at_low_level_do_not_alarm(self):
        det = Detector(warmup=10)
        fs = run(det, [(i, [], summ(i, **{"far-ends": [4, 1]})) for i in range(30)]
                 + [(30 + i, [], summ(30 + i, **{"far-ends": [4, 3]})) for i in range(6)])
        self.assertEqual(kinds(fs, "rate-high"), [])

    def test_just_under_limit_is_learned_slowly(self):
        det = Detector(warmup=10)
        run(det, [(i, [], summ(i, **{"far-ends": [4, 1]})) for i in range(30)]
            + [(30 + i, [], summ(30 + i, **{"far-ends": [4, 3]})) for i in range(6)])
        self.assertLess(det.rates["far-ends-down"].mean, 1.2)


class Config(unittest.TestCase):
    def _load(self, text):
        import tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".conf", delete=False) as f:
            f.write(text)
        try:
            return svc_detector.load_config(f.name)
        finally:
            os.unlink(f.name)

    def test_shipped_file_gives_the_defaults(self):
        kw, warn = svc_detector.load_config(os.path.join(HERE, "pkg", "etc", "svc-insights.conf"))
        self.assertEqual(warn, [])
        det_kw, opt = svc_detector.split_options(kw)
        self.assertEqual(Detector(**det_kw).config(), Detector().config())
        self.assertEqual(opt, svc_detector.OPTION_DEFAULTS)

    def test_values_applied(self):
        kw, warn = self._load("k = 3\nmin_excess=4 # comment\nn_above = 3\nwarmup = 50\n")
        self.assertEqual(warn, [])
        c = Detector(**kw).config()
        self.assertEqual((c["k"], c["min_excess"], c["n_above"], c["warmup"]), (3.0, 4.0, 3, 50))

    def test_m2_values_applied_and_l3_kept(self):
        kw, warn = self._load("m2_n_above = 4\nm2_min_excess = 8\n")
        self.assertEqual(warn, [])
        c = Detector(**kw).config()
        self.assertEqual((c["m2_n_above"], c["m2_min_excess"], c["n_above"], c["min_excess"]), (4, 8.0, 2, 2.5))

    def test_bad_lines_ignored_with_warning(self):
        kw, warn = self._load("bogus = 1\nk = abc\nalpha = 9\nno equals here\nn_above = 2\nmode = act\n")
        self.assertEqual(kw, {"n_above": 2})
        self.assertEqual(len(warn), 5)

    def test_clear_must_be_below_raise(self):
        kw, warn = self._load("raise_at = 2\nclear_at = 3\n")
        self.assertEqual(kw, {})
        self.assertEqual(len(warn), 1)

    def test_missing_file(self):
        kw, warn = svc_detector.load_config("/nonexistent/svc.conf")
        self.assertEqual((kw, len(warn)), ({}, 1))

    def test_status_shows_config(self):
        self.assertEqual(Detector(k=3.0).status()["config"]["k"], 3.0)


class V05(unittest.TestCase):
    def _fault_cycle(self):
        det = Detector(warmup=1000)
        down = {"far-end": "2.2.2.2", "reason": "far-end-unreachable", "service-ids": [104], "changes": 1}
        up = {"far-end": "2.2.2.2", "changes": 1}
        return run(det, [(0, [("far_end", down)], None), (1, [("far_end", up)], None)])

    def test_old_new_status(self):
        fs = self._fault_cycle()
        f = [x for x in fs if x["finding"] == "fault"][0]
        c = [x for x in fs if x["finding"] == "fault-closed"][0]
        self.assertEqual((f["old-status"], f["new-status"]), ("up", "down: far-end-unreachable"))
        self.assertEqual((c["old-status"], c["new-status"]), ("down: far-end-unreachable", "up"))

    def test_syslog_line_and_level(self):
        calls = []
        f = self._fault_cycle()[0]
        self.assertTrue(svc_detector.send_syslog(f, run=calls.append))
        cmd = calls[0]
        self.assertEqual(cmd[:4], ["logger", "-t", "svc-insights", "-p"])
        self.assertEqual(cmd[4], "user.warning")
        self.assertIn("far-end 2.2.2.2 up -> down: far-end-unreachable services 104", cmd[5])
        self.assertFalse(svc_detector.send_syslog({"finding": "status", "object": "x"}, run=calls.append))

    def test_syslog_bulk_grouped_and_capped(self):
        calls = []
        many = [{"ts": 1, "finding": "fault", "object": "service %d" % i, "severity": "info", "reason": "no-sap",
                 "advice": "x"} for i in range(300)]
        many += [{"ts": 1, "finding": "fault", "object": "far-end 10.0.0.%d" % i, "severity": "warning",
                  "reason": "far-end-unreachable", "advice": "y"} for i in range(3)]
        n = svc_detector.syslog_findings(many, run=calls.append)
        self.assertEqual(n, 4)                     # 1 grouped line + 3 far ends
        self.assertIn("300 services", calls[0][5])

    def test_state_file_round_trip(self):
        import tempfile
        det = Detector(warmup=5)
        run(det, [(i, [], summ(i, **{"far-ends": [4, 1]})) for i in range(20)])
        path = os.path.join(tempfile.mkdtemp(), "state.json")
        svc_detector.save_state(det, path)
        det2 = Detector(warmup=5)
        self.assertTrue(det2.load_baseline(svc_detector.load_state(path), T0 + 19 * P, max_age=7 * 86400))
        self.assertAlmostEqual(det2.rates["far-ends-down"].mean, det.rates["far-ends-down"].mean)
        self.assertEqual(det2.rates["far-ends-down"].n, det.rates["far-ends-down"].n)
        self.assertIsNone(svc_detector.load_state(path + ".missing"))

    def test_options_parsed(self):
        import tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".conf", delete=False) as fh:
            fh.write("enable = no\nsyslog = no\nk = 3\n")
        kw, warn = svc_detector.load_config(fh.name)
        os.unlink(fh.name)
        det_kw, opt = svc_detector.split_options(kw)
        self.assertEqual((warn, det_kw), ([], {"k": 3.0}))
        self.assertEqual(opt, {"enable": "no", "mode": "advise", "syslog": "no", "sync": "yes"})


class ModelV2(unittest.TestCase):
    """M1 per-object profile, M2 seasonal baseline (svc_models)."""
    SAP = ("port", {"port": "1/1/3", "reason": "port-oper-down", "service-ids": [7]})
    UP = ("port", {"port": "1/1/3"})

    def episode(self, det, start, minutes):
        """port 1/1/3 down for `minutes`, sample every 60 s; returns findings."""
        out = []
        for i in range(minutes + 1):
            ts = start + i * 60
            r = dict(self.SAP[1], ts=ts, **{"last-change": start})
            out += det.update(ts, [("port", r)], None)
        ts = start + (minutes + 1) * 60
        out += det.update(ts, [("port", {"port": "1/1/3", "ts": ts})], None)
        return out

    def test_short_down_is_normal_after_history_long_down_is_abnormal(self):
        det = Detector(warmup=10 ** 6)
        base = T0 + 2 * 3600
        for d in range(8):                       # 8 nights: down 2-3 min
            fs = self.episode(det, base + d * 86400, 2 + d % 2)
            self.assertFalse(kinds(fs, "abnormal"), "short usual outage is not abnormal")
        self.assertEqual(det.profiles.get("port 1/1/3").n, 8)
        fs = self.episode(det, base + 9 * 86400 + 8 * 3600, 3 * 60)        # 3 h at another hour of day
        ab = kinds(fs, "abnormal")
        self.assertEqual(len(ab), 1, "raised once")
        self.assertIn("earlier episode", ab[0]["why"])
        self.assertIn("never went down at this hour", ab[0]["why"])
        self.assertEqual(len(kinds(fs, "abnormal-closed")), 1, "closed with the fault")
        self.assertEqual(det.snapshot()["status"]["abnormal"], 0)

    def test_prior_operational_vs_config(self):
        det = Detector(warmup=10 ** 6)
        det.update(T0, [("service", {"service-id": 9, "reason": "no-sap", "last-change": T0}),
                        ("port", {"port": "1/1/9", "reason": "port-oper-down", "last-change": T0})], None)
        det.update(T0 + 2 * 86400, [], None)
        sc = dict((o, f["score"]) for o, f in det.faults.items())
        self.assertLess(sc["service 9"], svc_detector.svc_models.ABNORMAL_AT, "config reason starts as likely normal")
        self.assertGreater(sc["port 1/1/9"], sc["service 9"], "operational reason is more suspect")

    def test_mark_normal_suppresses_abnormal(self):
        det = Detector(warmup=10 ** 6)
        det.mark_normal("port 1/1/3")
        fs = self.episode(det, T0, 3 * 60 * 24)
        self.assertFalse(kinds(fs, "abnormal"))
        self.assertEqual(det.snapshot()["faults"], [], "closed")

    def test_chronic_fault_flagged_once(self):
        det = Detector(warmup=10 ** 6)
        r = {"port": "1/1/4", "reason": "no-sap-up", "last-change": T0}
        fs = []
        for day in (0, 3, 7, 8):
            fs += det.update(T0 + day * 86400, [("port", dict(r, ts=T0 + day * 86400))], None)
        self.assertEqual(len(kinds(fs, "chronic")), 1)
        self.assertTrue(det.snapshot()["faults"][0]["chronic"])

    def test_profiles_state_round_trip_and_bound(self):
        det = Detector(warmup=10 ** 6)
        self.episode(det, T0, 3)
        det.mark_normal("service 5")
        st = json.loads(json.dumps(det.models_state()))
        d2 = Detector(warmup=10 ** 6)
        d2.load_models(st)
        self.assertEqual(d2.profiles.get("port 1/1/3").durs, det.profiles.get("port 1/1/3").durs)
        self.assertTrue(d2.profiles.get("service 5").normal)
        d2.load_models({"profiles": {"x": "bad"}, "seasonal": {"how": {"a": {"x": [1]}}}})   # garbage: no crash
        sm = svc_detector.svc_models
        for i in range(sm.MAX_PROFILES + 10):
            det.profiles.get("o%d" % i, create=True).last = i
        self.assertLessEqual(len(det.profiles.p), sm.MAX_PROFILES)

    def seasonal_days(self, det, days, spike=None, per=600):
        """days of samples every `per` s, count 0 except spike=(hour_of_day, count) every day; summary far-ends down."""
        out = []
        start = (T0 // 86400 + 1) * 86400                  # midnight UTC
        for d in range(days):
            for k in range(86400 // per):
                ts = start + d * 86400 + k * per
                n = spike[1] if spike and (ts // 3600) % 24 == spike[0] else 0
                out += det.update(ts, [], {"ts": ts, "services": {}, "far-ends": [10, n], "saps": [4, 0],
                                           "ports-down": 0})
        return out

    def test_seasonal_expected_burst_is_not_alert_after_learning(self):
        det = Detector(warmup=100, m2_alerts=True)
        fs = self.seasonal_days(det, 2, spike=(3, 8))
        self.assertTrue(kinds(fs, "rate-high"), "first days: the burst at 03 UTC is a surprise for the rate layer")
        fs = self.seasonal_days(det, 4, spike=(3, 8))
        # day 3 is already known by hour-of-day (3 distinct days needed): from day 4 on no alert at all
        late = [f for f in fs if f["ts"] >= (T0 // 86400 + 1) * 86400 + 3 * 86400]
        self.assertFalse(kinds(late, "rate-high"), "expected burst: rate layer suppressed")
        self.assertFalse(kinds(late, "seasonal-high"), "expected burst: no seasonal alert")

    def burst(self, det):
        self.seasonal_days(det, 4, spike=(3, 8))
        start = (T0 // 86400 + 1) * 86400 + 4 * 86400
        fs = []
        for k in range(48):                                # 00:00 .. 07:50 quiet, no gap (a gap settles L3, 0.7.1)
            ts = start + k * 600
            det.update(ts, [], {"ts": ts, "services": {}, "far-ends": [10, 0], "saps": [4, 0], "ports-down": 0})
        for k in range(18):                                # 08:00 ... burst at an hour the switch never has one
            ts = start + 8 * 3600 + k * 600
            n = 9 if 2 <= k <= 6 else 0
            fs += det.update(ts, [], {"ts": ts, "services": {}, "far-ends": [10, n], "saps": [4, 0], "ports-down": 0})
        return fs

    def test_m2_alerts_off_by_default_since_070(self):
        det = Detector(warmup=100)
        fs = self.burst(det)
        self.assertFalse(kinds(fs, "seasonal-high"), "0.7.0: M2 raises no alert by default")
        self.assertTrue(kinds(fs, "rate-high"), "rate layer still alerts at an unexpected time")
        self.assertIsNotNone(det.seasonal.expect((T0 // 86400 + 1) * 86400 + 4 * 86400 + 3 * 3600, "far-ends-down"),
                             "M2 still learns (L3 uses it)")
        self.assertFalse(det.config()["m2_alerts"])
        kw, _w = svc_detector.load_config(self.conf("m2_alerts = yes\n"))
        self.assertTrue(svc_detector.split_options(kw)[0]["m2_alerts"])

    def conf(self, text):
        fh = tempfile.NamedTemporaryFile("w", suffix=".conf", delete=False)
        fh.write(text)
        fh.close()
        self.addCleanup(os.unlink, fh.name)
        return fh.name

    def test_seasonal_unexpected_burst_alerts_and_clears(self):
        det = Detector(warmup=100, m2_alerts=True)
        fs = self.burst(det)
        sh = kinds(fs, "seasonal-high")
        self.assertEqual(len(sh), 1)
        self.assertEqual(sh[0]["source"], "hour-of-day")
        self.assertEqual(len(kinds(fs, "seasonal-normal")), 1)
        self.assertTrue(kinds(fs, "rate-high"), "rate layer still alerts at an unexpected time")

    def test_seasonal_state_round_trip(self):
        det = Detector(warmup=100)
        self.seasonal_days(det, 3, spike=(3, 8))
        d2 = Detector(warmup=100)
        d2.load_models(json.loads(json.dumps(det.models_state())))
        ts = (T0 // 86400 + 1) * 86400 + 5 * 86400 + 3 * 3600
        self.assertEqual(d2.seasonal.expect(ts, "far-ends-down"), det.seasonal.expect(ts, "far-ends-down"))
        self.assertIsNotNone(d2.seasonal.expect(ts, "far-ends-down"))

    def test_models_off_gives_v05_behaviour(self):
        det = Detector(warmup=100, models=False)
        fs = self.episode(det, T0, 3 * 60)
        self.assertFalse(kinds(fs, "abnormal"))


class ModelV2Occupancy(unittest.TestCase):
    """v0.6.2: hour-of-week occupancy and the one-hour ramp for operational faults (ml_eval/simnet.py findings)."""
    def test_operational_without_history_abnormal_within_an_hour(self):
        p = svc_detector.svc_models.Profile()
        self.assertLess(p.score(5 * 60, T0, "far-end-unreachable", "far_end")[0], 0.8)
        self.assertGreaterEqual(p.score(60 * 60, T0, "far-end-unreachable", "far_end")[0], 0.8)
        self.assertLess(p.score(7 * 86400, T0, "no-sap", "service")[0], 0.8, "config fault never abnormal by age")

    def _weekly(self, hours_down):
        p = svc_detector.svc_models.Profile()
        for w in range(3):                       # 3 weeks: down Saturday 00:00 for hours_down hours
            st = T0 + w * 604800 + 5 * 86400
            p.add_episode(st, hours_down * 3600, st + hours_down * 3600)
            for d in range(5):                   # and 12 h every weekday night
                st = T0 + w * 604800 + d * 86400 + 19 * 3600
                p.add_episode(st, 12 * 3600, st + 12 * 3600)
        return p

    def test_usual_hour_of_week_is_not_abnormal(self):
        p = self._weekly(48)
        st = T0 + 3 * 604800 + 4 * 86400 + 19 * 3600            # Friday 19:00, now Saturday 10:00 (15 h, longer than usual)
        sc, why = p.score(15 * 3600, st, "port-oper-down", "port", weeks=3)
        self.assertLess(sc, 0.6)
        self.assertIn("usually down at this hour of the week", why)

    def test_rare_hour_of_week_is_abnormal(self):
        p = self._weekly(48)
        st = T0 + 3 * 604800 + 2 * 86400 + 10 * 3600            # Wednesday 10:00: never down then
        sc, why = p.score(30 * 60, st, "port-oper-down", "port", weeks=3)
        self.assertGreaterEqual(sc, 0.8)
        self.assertIn("rarely down at this hour of the week", why)

    def test_occupancy_saved_and_loaded(self):
        p = self._weekly(48)
        q = svc_detector.svc_models.Profile.load(json.loads(json.dumps(p.dump())))
        self.assertEqual(q.occ, p.occ)



class V073(unittest.TestCase):
    """0.7.3: show from the AOS CLI (/vroot, no redis-cli): minimal RESP client."""
    def test_resp_hgetall_fallback(self):
        import socket, threading
        srv = socket.socket(); srv.bind(("127.0.0.1", 0)); srv.listen(1)
        port = srv.getsockname()[1]
        body = json.dumps({"health": "ok"})
        reply = ("*2\r\n$6\r\nstatus\r\n$%d\r\n%s\r\n" % (len(body), body)).encode()

        def serve():
            c, _ = srv.accept(); c.recv(1000); c.sendall(reply); c.close()
        threading.Thread(target=serve, daemon=True).start()
        orig = svc_detector.resp
        svc_detector.resp = lambda args: orig(args, port=port, timeout=2)

        def no_cli(cmd, timeout):
            raise FileNotFoundError("redis-cli")
        try:
            self.assertEqual(svc_detector.read_insights(run=no_cli), {"status": {"health": "ok"}})
        finally:
            svc_detector.resp = orig
            srv.close()


import svc_traffic  # noqa: E402

T0 = 1796515200          # Mon 2026-12-07 00:00 UTC


def trec(ts, sid=101, rx=150, tx=150, err=0, period=300, **kw):
    r = {"ts": ts, "service-id": sid, "rx-pkts": rx * period, "tx-pkts": tx * period, "err-pkts": err,
         "period": period}
    r.update(kw)
    return r


class V080Traffic(unittest.TestCase):
    """S4: silent service, traffic step, one-way, errors high (svc_traffic.Traffic through the Detector)."""

    def learned(self, days=3, **kw):
        det = Detector(warmup=5, **kw)
        ts = T0
        for i in range(int(days * 288)):
            det.update_traffic(ts, [trec(ts)])
            ts += 300
        return det, ts

    def kinds(self, out):
        return [(f["finding"], f.get("reason")) for f in out]

    def test_alert_closed_when_object_gone(self):
        """HW 12-16: silent service 1003 deleted -> its alert must close, not stay open for 7 days."""
        t = svc_traffic.Traffic(min_days=0)
        ts = 1797400000
        rec = lambda i, n: {"service-id": i, "rx-pkts": n, "tx-pkts": n, "period": 60}
        for i in range(10):
            t.step(ts + 60 * i, rec(1, 2400)); t.step(ts + 60 * i, rec(2, 2400))
        ev = [x for i in range(10, 14) for x in t.step(ts + 60 * i, rec(2, 0))]
        self.assertEqual([x[:2] for x in ev], [("silent", True)])
        for i in range(10, 14):
            t.step(ts + 60 * i, rec(1, 2400))
        self.assertEqual(t.gone(ts + 60 * 14), [])                      # missing 1 sample: keep
        t.step(ts + 60 * 15, rec(1, 2400))
        closed = t.gone(ts + 60 * 15)                                    # missing 2 samples: close
        self.assertEqual([x[:2] for x in closed], [("silent", False)])
        self.assertEqual(closed[0][2]["object"], "service 2")
        self.assertEqual(t.active(), [])

    def test_step_closes_in_unlearned_hour(self):
        """HW 12-15: an open step alert stops learning; in an hour without a baseline it must still close."""
        t = svc_traffic.Traffic(min_days=0)
        ts = 1797400000 - 1797400000 % 3600 + 2400          # 20 min before the next hour
        rec = lambda n: {"service-id": 1, "rx-pkts": n, "tx-pkts": n, "period": 60}
        for i in range(10):
            t.step(ts + 60 * i, rec(24000))
        opened = [x for i in range(10, 14) for x in t.step(ts + 60 * i, rec(144000))]
        self.assertEqual([x[:2] for x in opened], [("step-up", True)])
        closed = [x for i in range(14, 30) for x in t.step(ts + 60 * i, rec(24000))]   # crosses into a new hour
        self.assertEqual([x[:2] for x in closed], [("step-up", False)])
        self.assertEqual(t.active(), [])

    def test_silent_after_3_samples_and_resume(self):
        det, ts = self.learned()
        got = []
        for i in range(3):
            got += det.update_traffic(ts, [trec(ts, rx=0, tx=0)])
            ts += 300
        self.assertEqual(self.kinds(got), [("silent-service", "silent")])
        self.assertEqual(got[0]["object"], "service 101")
        self.assertAlmostEqual(got[0]["normal"], 300.0, delta=1)
        o = det.traffic.obj["service 101"]
        base = list(o.mean)
        out = det.update_traffic(ts, [trec(ts)])
        self.assertIn(("silent-service-closed", "silent"), self.kinds(out))
        self.assertEqual(base, list(o.mean)[:], "the silent samples were not learned")

    def test_no_silent_when_service_down(self):
        det, ts = self.learned()
        det.faults["far-end 9.9.9.9"] = {"reason": "far-end-unreachable", "kind": "far_end", "service-ids": [101],
                                         "since": ts, "opened": ts, "action": "", "severity": "warning"}
        got = []
        for i in range(5):
            got += det.update_traffic(ts, [trec(ts, rx=0, tx=0)])
            ts += 300
        self.assertEqual(got, [], "a service behind a down far end is down, not silent")

    def test_not_ready_no_alert(self):
        det, ts = self.learned(days=1)          # min 2 days of this hour
        got = []
        for i in range(5):
            got += det.update_traffic(ts, [trec(ts, rx=0, tx=0)])
            ts += 300
        self.assertEqual(got, [])

    def test_step_up_and_clear(self):
        det, ts = self.learned()
        got = []
        for i in range(2):
            got += det.update_traffic(ts, [trec(ts, rx=1500, tx=1500)])
            ts += 300
        self.assertEqual(self.kinds(got), [("traffic-step", "step-up")])
        self.assertGreaterEqual(got[0]["factor"], 9)
        got = []
        for i in range(2):
            got += det.update_traffic(ts, [trec(ts)])
            ts += 300
        self.assertEqual(self.kinds(got), [("traffic-step-closed", "step-up")])

    def test_small_step_ignored(self):
        det, ts = self.learned(days=3)
        det2 = Detector(warmup=5)
        ts2 = T0
        for i in range(3 * 288):                # 2 pps service: 5x is only 8 pps more, below step_min
            det2.update_traffic(ts2, [trec(ts2, rx=1, tx=1)])
            ts2 += 300
        got = []
        for i in range(3):
            got += det2.update_traffic(ts2, [trec(ts2, rx=5, tx=5)])
            ts2 += 300
        self.assertEqual(got, [])

    def test_one_way_rx(self):
        det, ts = self.learned()
        got = []
        for i in range(3):
            got += det.update_traffic(ts, [trec(ts, rx=0, tx=150)])
            ts += 300
        self.assertIn(("one-way-traffic", "one-way-rx"), self.kinds(got))
        got = det.update_traffic(ts, [trec(ts)])
        self.assertIn(("one-way-traffic-closed", "one-way-rx"), self.kinds(got))

    def test_errors_high(self):
        det, ts = self.learned()
        got = []
        for i in range(2):
            got += det.update_traffic(ts, [trec(ts, err=5000)])     # ~5 % of 90000 packets
            ts += 300
        self.assertIn(("traffic-errors", "errors-high"), self.kinds(got))
        got = []
        for i in range(3):
            got += det.update_traffic(ts, [trec(ts)])
            ts += 300
        self.assertIn(("traffic-errors-closed", "errors-high"), self.kinds(got))

    def test_reset_and_old_sample_ignored(self):
        det, ts = self.learned(days=0.1)
        n = det.traffic.obj["service 101"].n[svc_traffic.slot_of(ts)]
        self.assertEqual(det.update_traffic(ts, [trec(ts, reset=1)]), [])
        self.assertEqual(det.update_traffic(ts - 600, [trec(ts - 600)]), [], "older than the last sample")
        self.assertEqual(det.traffic.obj["service 101"].n[svc_traffic.slot_of(ts)], n)

    def test_weekend_falls_back_to_weekday(self):
        det, ts = self.learned(days=3)
        sat = T0 + 5 * 86400 + 10 * 3600        # Saturday 10:00, weekend slots empty
        o = det.traffic.obj["service 101"]
        self.assertEqual(det.traffic.expect(o, sat)[1], "weekday")

    def test_far_end_object_and_state_roundtrip(self):
        det, ts = self.learned(days=2.5)
        det.update_traffic(ts, [{"ts": ts, "far-end": "10.1.1.2", "rx-pkts": 3000, "tx-pkts": 3000, "period": 300}])
        self.assertIn("far-end 10.1.1.2", det.traffic.obj)
        st = json.loads(json.dumps(det.models_state()))
        d2 = Detector(warmup=5)
        d2.load_models(st)
        o1, o2 = det.traffic.obj["service 101"], d2.traffic.obj["service 101"]
        self.assertEqual(list(o1.n), list(o2.n))
        self.assertAlmostEqual(o1.mean[5], o2.mean[5], places=1)

    def test_snapshot_and_size(self):
        det = Detector(warmup=5)
        ts = T0
        recs = lambda t, z: [trec(t, sid=s, rx=0 if z else 150, tx=0 if z else 150) for s in range(1, 81)]
        for i in range(3 * 288):
            det.update_traffic(ts, recs(ts, False))
            ts += 300
        for i in range(3):
            det.update_traffic(ts, recs(ts, True))
            ts += 300
        sn = det.snapshot()
        self.assertEqual(len(sn["traffic"]), svc_detector.MAX_TRAFFIC)
        self.assertEqual(sn["status"]["traffic-alerts"], 80)
        self.assertEqual(sn["status"]["health"], "warning")
        self.assertLess(len(json.dumps(sn["traffic"])), 20000)
        per_obj = len(json.dumps(det.traffic.obj["service 1"].dump()))
        self.assertLess(per_obj, 1200)

    def test_s4_off(self):
        det = Detector(warmup=5, s4=False)
        self.assertEqual(det.update_traffic(T0, [trec(T0)]), [])
        self.assertEqual(det.traffic.obj, {})


class V080Errors(unittest.TestCase):
    """S3: new error code after the first day, error burst over the hourly baseline."""

    def erec(self, ts, code="grm-connect-retry", count=1, **kw):
        r = {"ts": ts, "code": code, "count": count, "detail": "smgrGrmReconnect retry"}
        r.update(kw)
        return r

    def test_new_code_only_after_learning(self):
        det = Detector(warmup=5)
        out = det.update_errors([self.erec(T0)])
        self.assertEqual(out, [], "first day: codes are learned quietly")
        out = det.update_errors([self.erec(T0 + 90000, code="smgrFoo@123", object="service 5")])
        self.assertEqual([f["finding"] for f in out], ["error-new"])
        self.assertEqual(out[0]["reason"], "smgrFoo@123")
        self.assertIn("service-manager team", out[0]["advice"])

    def test_learning_clock_starts_at_detector_start(self):
        """The first error after a clean day is new: learning counts from the first sample, not the first error."""
        det = Detector(warmup=5)
        det.update(T0, [], None)
        det.update(T0 + 86400, [], None)                   # one day of samples, no error
        out = det.update_errors([self.erec(T0 + 86400 + 60)])
        self.assertEqual([f["finding"] for f in out], ["error-new"])
        det = Detector(warmup=5)
        det.update(T0, [], None)
        out = det.update_errors([self.erec(T0 + 3600)])    # still learning
        self.assertEqual(out, [])
        st = json.loads(json.dumps(det.models_state()))
        d2 = Detector(warmup=5)
        d2.load_models(st)
        self.assertEqual(d2.errors.start, T0, "the clock survives a restart")

    def test_burst_and_normal(self):
        det = Detector(warmup=5)
        recs = [self.erec(T0 + h * 3600 + 60) for h in range(30)]       # 1 per hour for 30 h
        self.assertEqual(det.update_errors(recs), [])
        t = T0 + 30 * 3600 + 60
        out = det.update_errors([self.erec(t + i, count=2) for i in range(5)])   # 10 in one hour
        self.assertEqual([f["finding"] for f in out], ["error-burst"])
        self.assertEqual(out[0]["now"], 6, "raised at the first count over the limit (mean 1 -> limit 3.5, min 5)")
        self.assertIn("Global Route Manager", out[0]["advice"])
        out = det.update(t + 3600, [], None)              # next hour: the hourly roll clears the burst
        self.assertIn("error-normal", [f["finding"] for f in out])

    def test_old_records_skipped_and_state(self):
        det = Detector(warmup=5)
        det.update_errors([self.erec(T0 + 100)])
        self.assertEqual(det.update_errors([self.erec(T0 + 50)]), [])
        self.assertEqual(det.errors.codes["grm-connect-retry"].total, 1)
        st = json.loads(json.dumps(det.models_state()))
        d2 = Detector(warmup=5)
        d2.load_models(st)
        self.assertEqual(d2.errors.codes["grm-connect-retry"].total, 1)
        sn = det.snapshot()
        self.assertEqual(sn["errors"][0]["code"], "grm-connect-retry")

    def test_config_switches(self):
        fh = tempfile.NamedTemporaryFile("w", suffix=".conf", delete=False)
        fh.write("s3 = no\ns4 = yes\ntraffic_step_x = 3\nerr_min = 8\n")
        fh.close()
        kw, warn = svc_detector.load_config(fh.name)
        os.unlink(fh.name)
        det_kw, opt = svc_detector.split_options(kw)
        self.assertEqual(warn, [])
        d = Detector(**det_kw)
        self.assertEqual((d.s3, d.s4, d.traffic.step_x, d.errors.err_min), (False, True, 3.0, 8))

    def test_replay_dump_with_traffic_and_errors(self):
        data = {"summary": [{"ts": T0}], "traffic": [trec(T0 + 300 * i) for i in range(5)],
                "error": [self.erec(T0)]}
        det = Detector(warmup=5)
        svc_detector.run_s34(det, data["traffic"], data["error"], lambda f: None)
        self.assertEqual(det.traffic_ts, T0 + 1200)
        self.assertEqual(det.errors.codes["grm-connect-retry"].total, 1)


class RedisLate(unittest.TestCase):
    def test_live_waits_for_redis(self):
        """0.9.1: the detector starts before Redis (boot) and keeps waiting; old keys deleted once Redis answers."""
        import io, contextlib, subprocess
        calls, up = [], {"n": 0}
        rec = b'{"services":{"spb":[2,0]}}\n1797481000\n'

        def fake(cmd, timeout=None):
            calls.append(cmd)
            if "zrangebyscore" in cmd:
                up["n"] += 1
            if up["n"] <= 3 * 6:                 # Redis down for the first 3 loops (6 keys read per loop)
                raise subprocess.CalledProcessError(1, cmd)
            if "zrangebyscore" in cmd and cmd[-3] == "svc_ts_summary":
                return rec if "withscores" in cmd else b'{"ts":1797481000,"services":{"spb":[2,0]}}\n'
            return b""
        orig, sleep, argv = svc_detector.subprocess.check_output, svc_detector.time.sleep, sys.argv
        orig_redis, orig_pub = svc_detector.redis, svc_detector.publish
        svc_detector.subprocess.check_output = fake
        svc_detector.redis = lambda args, host=None, run=None, timeout=None: fake(["redis-cli"] + args)
        svc_detector.publish = lambda snap: fake(["redis-cli", "hset", "svc_insights"])
        svc_detector.time.sleep = lambda s: None
        sys.argv = ["svc_detector.py", "live", "--publish", "--samples", "1"]
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                svc_detector.main()
        finally:
            svc_detector.subprocess.check_output, svc_detector.time.sleep, sys.argv = orig, sleep, argv
            svc_detector.redis, svc_detector.publish = orig_redis, orig_pub
        o = buf.getvalue()
        self.assertEqual(o.count("Redis not answering: waiting"), 1, o)
        self.assertIn("Redis answers again", o)
        dels = [c for c in calls if "del" in c]
        self.assertGreaterEqual(len(dels), 2, "delete tried at start (down) and again once Redis answers")
        self.assertTrue(any("hset" in c for c in calls), "svc_insights written once records come")

class ShowSince(unittest.TestCase):
    def test_traffic_since_after_summary_ts(self):
        """0.9.0: a traffic alert opened after the last summary sample shows its real age, not 00:00:00."""
        import io, contextlib
        import svc_insights
        h = {"status": {"ts": 1000, "traffic-ts": 1300},
             "traffic": [{"object": "service 1003", "insight": "silent-service", "reason": "silent", "since": 1180,
                          "now": 0, "normal": 26.7}]}
        orig, argv = svc_insights.load, sys.argv
        svc_insights.load = lambda dut: h
        sys.argv = ["svc_insights.py", "traffic"]
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                svc_insights.main()
        finally:
            svc_insights.load, sys.argv = orig, argv
        self.assertIn("00:02:00", buf.getvalue())

class V093Caps(unittest.TestCase):
    """0.9.3: object caps sized so a full state (worst case) + the faults budget stays under 1 MB of flash a day."""

    def test_caps(self):
        self.assertEqual(svc_models.MAX_PROFILES, 5000)
        self.assertEqual(svc_traffic.MAX_OBJECTS, svc_models.MAX_PROFILES)

    def test_full_state_under_1mb_a_day(self):
        import math
        import random
        rnd, t0 = random.Random(1), 1797033600
        det = Detector(models=True)
        for i in range(svc_models.MAX_PROFILES):
            p = det.profiles.get("service %d" % i, create=True)
            for _ in range(svc_models.MAX_EPISODES):
                st = t0 + rnd.randint(0, 27 * 86400)
                p.add_episode(st, rnd.randint(60, 7200), st + 7200)
        for i in range(svc_traffic.MAX_OBJECTS):
            o = svc_traffic.TObj(t0)
            o.n = svc_traffic.array("H", [84] * 48)
            o.mean = svc_traffic.array("f", [rnd.uniform(10, 5000) * (1 + math.sin(s)) for s in range(48)])
            o.ev = svc_traffic.array("f", [rnd.uniform(10, 5000)] * svc_traffic.EVID)
            det.traffic.obj["service %d" % i] = o
        size = len(svc_detector.state_blob(det))
        gap = svc_detector.model_gap(size, 60, 512)
        model_day = size * 86400.0 / gap
        faults_day = 512 * 1024 * (1 - svc_detector.MODEL_SHARE)
        self.assertLess(model_day + faults_day, 1024 * 1024, "model %d B/day + faults %d B/day" % (model_day, faults_day))


if __name__ == "__main__":
    unittest.main()


class V063Memory(unittest.TestCase):
    """0.6.3: compact storage (int16 / float32 arrays) and JSON + zlib state, old state still loads."""

    def test_profile_int16_minutes(self):
        p = svc_models.Profile()
        p.add_episode(T0, 90, T0 + 90)                 # 1.5 min -> 2 min (rounded up)
        p.add_episode(T0, 10 ** 9, T0 + 10 ** 9)       # clamped to int16
        self.assertEqual(p.durs.typecode, "h")
        self.assertEqual(p.durs.tolist(), [2, 32767])
        self.assertEqual(p.hours.typecode, "h")

    def test_seasonal_float32(self):
        s = svc_models.Seasonal()
        for w in range(3):
            s.learn(T0 + w * 7 * 86400, "far-ends-down", 3)
        t = s.how["far-ends-down"]
        self.assertEqual((t.mean.typecode, t.n.typecode, t.seen.typecode), ("f", "h", "h"))
        self.assertEqual(s.expect(T0 + 21 * 86400, "far-ends-down")[2], "hour-of-week")

    def test_state_zlib_and_old_format(self):
        det = svc_detector.Detector(models=True)
        p = det.profiles.get("port 1/1/3", create=True)
        p.add_episode(T0, 600, T0 + 600)
        det.seasonal.learn(T0, "ports-down", 2)
        path = os.path.join(tempfile.mkdtemp(), "state.json")
        svc_detector.save_state(det, path)
        with open(path, "rb") as fh:
            raw = fh.read()
        self.assertEqual(raw[:1], b"x", "zlib stream")
        st = svc_detector.load_state(path)
        self.assertEqual(st["models"]["profiles"]["port 1/1/3"]["d"], [10])
        old = {"profiles": {"port 1/1/9": {"d": [600, 90], "h": [0] * 24, "n": 2, "m": 0, "t": T0}},
               "seasonal": {"how": {"ports-down": {"5": [1.5, 10, 2, 100]}}, "hod": {}}}
        with open(path, "w") as fh:
            json.dump({"models": old}, fh)
        st = svc_detector.load_state(path)
        prof = svc_models.Profiles()
        prof.load(st["models"]["profiles"])
        self.assertEqual(prof.get("port 1/1/9").durs.tolist(), [10, 2], "0.6.2 seconds converted to minutes")
        sea = svc_models.Seasonal()
        sea.load(st["models"]["seasonal"])
        self.assertAlmostEqual(sea.how["ports-down"].mean[5], 1.5)
        self.assertEqual(sea.how["ports-down"].seen[5], 2)


class M4Rare(unittest.TestCase):
    """0.6.5: rare switch pattern (rare-template) as the M1 partner."""

    def learned(self):
        m = svc_models.RarePattern(k=3, n=5, q=0.995)
        usual = ([0, 1, 4, 2, 0, 1], [1, 2, 6, 3, 0, 2], [0, 0, 2, 1, 0, 0])
        for i in range(2 * 1440):                       # day 1 scale, day 2 templates (60 s samples)
            self.assertIsNone(m.step(usual[i % 3], 60))
        self.assertEqual(m.phase(), "ready")
        return m

    def test_learn_then_raise_on_new_pattern_and_clear(self):
        m = self.learned()
        ev = [m.step([9, 0, 45, 0, 9, 0], 60) for _ in range(5)]
        self.assertIn("raise", ev, "far ends down + changes never seen: rare")
        self.assertIn("far-ends-down 9", m.why([9, 0, 45, 0, 9, 0]))
        ev = [m.step([0, 1, 4, 2, 0, 1], 60) for _ in range(12)]
        self.assertIn("clear", ev)

    def test_hot_sample_not_learned_and_state_roundtrip(self):
        m = self.learned()
        n0 = m.total
        m.step([9, 0, 45, 0, 9, 0], 60)
        self.assertEqual(m.total, n0, "a hot sample is not learned")
        m2 = svc_models.RarePattern(k=3, n=5)
        m2.load(json.loads(json.dumps(m.dump())))
        self.assertEqual((m2.thr, m2.total, m2.lo, m2.phase()), (m.thr, m.total, m.lo, "ready"))
        half = svc_models.RarePattern()
        half.step([1, 2, 3, 4, 5, 6], 60)
        h2 = svc_models.RarePattern()
        h2.load(json.loads(json.dumps(half.dump())))
        self.assertEqual((h2.count, h2.phase(), h2.hist[0]), (1, "scale", {1: 1}))

    def test_detector_finding_config_and_switch_off(self):
        det = svc_detector.Detector()
        self.assertEqual((det.config()["m4_k"], det.config()["m4_n"]), (20, 30), "0.9.2 default")
        det.rare = self.learned()
        out = []
        for i in range(6):
            summ = {"ts": 1000 + 60 * i, "far-ends": [10, 9], "saps": [10, 0], "ports-down": 0, "services": {"vxlan": [50, 45]}}
            out += det.update(1000 + 60 * i, [], summ)
        self.assertTrue(any(f["finding"] == "rare-pattern" for f in out))
        self.assertEqual(det.health(), "critical" if any(r.alert for r in det.rates.values()) else "warning")
        self.assertEqual(det.snapshot()["status"]["rare-pattern"]["alert"], True)
        kw, warn = {}, []
        with tempfile.NamedTemporaryFile("w", suffix=".conf", delete=False) as fh:
            fh.write("m4 = no\nm4_k = 8\nm4_q = 0.5\n")
        kw, warn = svc_detector.load_config(fh.name)
        os.unlink(fh.name)
        det_kw, opt = svc_detector.split_options(kw)
        self.assertEqual((det_kw.get("m4"), det_kw.get("m4_k"), "m4" in opt), (False, 8, False))
        self.assertTrue(any("m4_q" in w for w in warn), "q outside 0.9..0.9999 ignored")
        off = svc_detector.Detector(**det_kw)
        off.update(1000, [], {"ts": 1000, "far-ends": [1, 0]})
        self.assertEqual(off.rare.count, 0, "m4 = no: M4 not fed")


class V071(unittest.TestCase):
    """0.7.1: settle after a data gap, open faults kept across restart / takeover, VC state copy."""
    FE = ("far_end", {"far-end": "9.9.9.9", "reason": "far-end-unreachable", "service-ids": [101]})
    FE2 = ("far_end", {"far-end": "9.9.9.10", "reason": "far-end-unreachable", "service-ids": [102]})

    def test_gap_settles_l3_then_alerts_again(self):
        det = Detector(warmup=10)
        run(det, [(i, [], None) for i in range(20)])
        # takeover: 3 periods without data, then the outage-like first samples
        fs = run(det, [(23 + i, [], summ(23 + i, **{"far-ends": [4, 3]})) for i in range(5)])
        self.assertFalse(kinds(fs, "rate-high"), "first samples after a gap do not alert")
        self.assertLess(det.rates["far-ends-down"].mean, 0.5, "and are not learned")
        self.assertAlmostEqual(det.period, P, msg="the gap is not a period sample")
        fs = run(det, [(28 + i, [], None) for i in range(10)])
        fs = run(det, [(38 + i, [], summ(38 + i, **{"far-ends": [4, 3]})) for i in range(3)])
        self.assertEqual(len(kinds(fs, "rate-high")), 1, "after settling, L3 alerts as before")

    def test_saved_faults_not_announced_again_and_stale_ones_closed(self):
        det = Detector(warmup=1000)
        run(det, [(0, [self.FE, self.FE2], None), (1, [], None)])
        blob = svc_detector.state_blob(det)
        saved = json.loads(svc_detector.zlib.decompress(blob).decode())
        self.assertEqual(sorted(saved["faults"]), sorted(det.faults))
        new = Detector(warmup=1000)            # the new master after a takeover
        self.assertEqual(new.load_faults(saved["faults"]), 2)
        fs = run(new, [(10, [self.FE], None)])  # svcCmm on the new master writes the faults it sees: only 9.9.9.9
        self.assertFalse(kinds(fs, "fault"), "known fault, same reason: not announced again")
        fs = run(new, [(11 + i, [], None) for i in range(5)])
        closed = kinds(fs, "fault-closed")
        self.assertEqual([f["object"] for f in closed], [svc_detector.obj_id(*self.FE2)], "not reported again: closed")
        self.assertEqual(list(new.faults), [svc_detector.obj_id(*self.FE)])
        fe_new = ("far_end", {"far-end": "9.9.9.9", "reason": "far-end-removed", "service-ids": [101]})
        fs = run(new, [(20, [fe_new], None)])
        self.assertEqual(len(kinds(fs, "fault")), 1, "a reason change is still announced")

    def test_state_file_keeps_faults_and_loads_old_format(self):
        det = Detector(warmup=5)
        run(det, [(0, [self.FE], None)])
        path = os.path.join(tempfile.mkdtemp(), "state.json")
        svc_detector.save_state(det, path)
        st = svc_detector.load_state(path)
        self.assertIn(svc_detector.obj_id(*self.FE), st["faults"])
        self.assertEqual(st["version"], svc_detector.VERSION)
        self.assertEqual(Detector().load_faults(None), 0, "0.7.0 state has no faults")

    def test_find_master(self):
        def fake(cmd, timeout):
            self.assertEqual(cmd[1:3], ["-h", "127.10.1.65"])
            return b"{}\n%d\n" % (T0 + 2 * P)
        self.assertEqual(svc_detector.find_master(T0 + 3 * P, ["127.10.1.65"], run=fake), "127.10.1.65")
        self.assertIsNone(svc_detector.find_master(T0 + 30 * P, ["127.10.1.65"], run=fake), "stale records: not master")

    def test_peers_and_no_answer(self):
        self.assertEqual(svc_detector.peer_addrs(local=set()), [], "standalone / simulator without mcipc: no sync")
        peers = svc_detector.peer_addrs(local={"127.10.1.65", "127.10.1.1"})
        self.assertNotIn("127.10.1.65", peers)
        self.assertIn("127.10.2.65", peers)

        def dead(cmd, timeout):
            raise svc_detector.subprocess.TimeoutExpired(cmd, timeout)
        self.assertEqual(svc_detector.newest_summary("127.10.2.65", run=dead), 0)

    def test_standby_reads_master_redis(self):
        """0.9.0: a standby reads the records from the master's Redis (no state copy in Redis)."""
        calls = []
        orig = svc_detector.subprocess.check_output
        svc_detector.subprocess.check_output = lambda cmd, timeout: calls.append(cmd) or b""
        try:
            svc_detector.LocalRedis("127.10.1.65").fetch("svc_ts_summary", 5)
            svc_detector.LocalRedis().fetch_hash("svc_traffic")
        finally:
            svc_detector.subprocess.check_output = orig
        self.assertEqual(calls[0][:3], ["redis-cli", "-h", "127.10.1.65"])
        self.assertEqual(calls[1][:2], ["redis-cli", "--raw"], "own Redis: no -h")
        self.assertFalse(hasattr(svc_detector, "STATE_KEY"), "no state copy in Redis any more")

    def test_traffic_array_format(self):
        """0.9.0 svc_traffic values are arrays; JSON objects of 0.8.0 still read."""
        txt = ('[1797420651,144096,144096,20605728,23487648,60,0,1001]\n'
               '[1797420651,10,12,1000,1200,60,1,"94:24:e1:58:b7:55",4010]\n'
               '[1797420651,1,2,3,4,60,0,"10.1.1.1"]\n'
               '{"ts":1797420651,"service-id":1003,"rx-pkts":0,"tx-pkts":0,"rx-bytes":0,"tx-bytes":0,"period":60}\n')
        s, f, v, old = svc_detector.json_lines(txt)
        self.assertEqual(s, {"ts": 1797420651, "rx-pkts": 144096, "tx-pkts": 144096, "rx-bytes": 20605728,
                             "tx-bytes": 23487648, "period": 60, "service-id": 1001})
        self.assertEqual(f["far-end"], "94:24:e1:58:b7:55")
        self.assertEqual(f["bvlan"], 4010)
        self.assertEqual(f["reset"], 1)
        self.assertNotIn("bvlan", v)
        self.assertEqual(svc_traffic.traffic_oid(s), "service 1001")
        self.assertEqual(svc_traffic.traffic_oid(f), "far-end 94:24:e1:58:b7:55 bvlan 4010")
        self.assertEqual(svc_traffic.traffic_oid(v), "far-end 10.1.1.1")
        self.assertEqual(old["service-id"], 1003)

    def test_save_due(self):
        due = svc_detector.save_due
        self.assertFalse(due(1000 + 59, 1000, 15, True), "fault changed: not before SAVE_GAP")
        self.assertTrue(due(1000 + 60, 1000, 15, True), "fault changed: saved after SAVE_GAP, not after 15 min")
        self.assertFalse(due(1000 + 600, 1000, 15, False))
        self.assertTrue(due(1000 + 900, 1000, 15, False), "periodic")

    def test_state_kinds_cover_saved_fault_fields(self):
        det = Detector(warmup=5)
        out = run(det, [(i, [self.FE], None) for i in range(3)])
        self.assertIn("fault", {f["finding"] for f in out})
        for k in ("fault", "fault-closed", "abnormal", "abnormal-closed", "chronic"):
            self.assertIn(k, svc_detector.STATE_KINDS)
        self.assertNotIn("rate-high", svc_detector.STATE_KINDS, "not in the saved fault fields")

    def test_new_config_keys(self):
        fh = tempfile.NamedTemporaryFile("w", suffix=".conf", delete=False)
        fh.write("settle_samples = 0\nconfirm_samples = 3\nsave_min = 5\nsync = no\n")
        fh.close()
        kw, warn = svc_detector.load_config(fh.name)
        os.unlink(fh.name)
        det_kw, opt = svc_detector.split_options(kw)
        self.assertEqual(warn, [])
        self.assertEqual(opt["sync"], "no")
        d = Detector(**det_kw)
        self.assertEqual((d.settle_samples, d.confirm_samples, d.save_min), (0, 3, 5))


class V092Flash(unittest.TestCase):
    """0.9.2: flash budget. Models saved every model_gap(), open faults in <state>.faults every faults_gap()."""

    def test_gaps_keep_budget(self):
        kb = 512
        for size in (2300, 131 * 1024, 236 * 1024, 649 * 1024, 1615 * 1024):
            g = svc_detector.model_gap(size, 60, kb)
            self.assertGreaterEqual(g, 3600)
            self.assertLessEqual(g, 86400)
            if g < 86400:
                self.assertLessEqual(size * 86400.0 / g, kb * 1024 * svc_detector.MODEL_SHARE + 1, size)
        self.assertEqual(svc_detector.model_gap(2300, 60, kb), 3600, "small state: every save_min")
        self.assertEqual(svc_detector.model_gap(10 << 20, 60, kb), 86400, "capped at one save a day")

    def test_faults_file_newer_wins(self):
        d = tempfile.mkdtemp()
        path = os.path.join(d, "state.json")
        det = Detector(warmup=5)
        run(det, [(i, [V071.FE], None) for i in range(3)])
        svc_detector.write_blob(svc_detector.zlib.compress(json.dumps({"ts": 100, "faults": {}}).encode()), path)
        self.assertEqual(svc_detector.newer_faults(svc_detector.load_state(path), path), ({}, 100))
        svc_detector.save_faults(det, path, 200)
        faults, ts = svc_detector.newer_faults(svc_detector.load_state(path), path)
        self.assertEqual(ts, 200)
        self.assertEqual(set(faults), set(det.faults))
        self.assertTrue(faults)
        svc_detector.write_blob(svc_detector.zlib.compress(json.dumps({"ts": 300, "faults": {}}).encode()), path)
        self.assertEqual(svc_detector.newer_faults(svc_detector.load_state(path), path), ({}, 300), "older faults file")
        self.assertEqual(svc_detector.newer_faults(None, os.path.join(d, "none")), (None, 0))

    def test_config_key(self):
        fh = tempfile.NamedTemporaryFile("w", suffix=".conf", delete=False)
        fh.write("flash_kb_day = 256\n")
        fh.close()
        kw, warn = svc_detector.load_config(fh.name)
        os.unlink(fh.name)
        self.assertEqual(warn, [])
        det_kw, _ = svc_detector.split_options(kw)
        d = Detector(**det_kw)
        self.assertEqual((d.flash_kb_day, d.save_min), (256, 60))
        self.assertEqual(d.config()["flash_kb_day"], 256)

    def test_faults_budget(self):
        fb = svc_detector.FaultsBudget(512)              # 128 KB a day for fault saves
        self.assertTrue(fb.ok(0, 1000))
        fb.add(0, 1000)
        self.assertFalse(fb.ok(59, 1000), "SAVE_GAP")
        self.assertTrue(fb.ok(60, 1000), "small file: saved a minute later")
        t, n = 60, 1
        while fb.ok(t, 1000):                            # flapping: a fault change every minute
            fb.add(t, 1000)
            t, n = t + 60, n + 1
        self.assertLessEqual(n * 1000, 128 * 1024)
        self.assertGreater(n, 100)
        self.assertFalse(fb.ok(t + 3600, 1000), "budget used up")
        self.assertTrue(fb.ok(86400 + 1, 1000), "the oldest saves left the 24 h window")

    def test_traffic_sig3_roundtrip(self):
        o = svc_traffic.TObj(0)
        o.mean[0], o.mean[1], o.mean[2], o.ev = 123456.7, 78.94, 0.01234, svc_traffic.array("f", [4321.9])
        d = json.loads(json.dumps(o.dump()))
        self.assertEqual(d["m"][:3], [123000, 78.9, 0.0123])
        p = svc_traffic.TObj.load(d)
        for a, b in zip(o.mean[:3], p.mean[:3]):
            self.assertLess(abs(a - b) / a, 0.005)
        self.assertEqual(d["v"], [4320])
