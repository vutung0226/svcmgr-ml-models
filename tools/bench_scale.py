#!/usr/bin/env python3
"""Scale bench of the svc-insights detector: N services (+ far ends) fed as svcCmm would.

Feeds per object: fault episodes (profiles), 7 days of traffic baselines (svc_traffic every 300 s),
then measures in steady state:
  - memory of the learned state (tracemalloc) and process RSS
  - state.json size and flash KB/day with the 0.9.2 budget (model_gap, flash_kb_day)
  - CPU per 60 s fault sample (n_down objects, a few changing) and per 300 s traffic sample (all services)
  - how many objects the detector keeps (MAX_PROFILES / svc_traffic.MAX_OBJECTS caps)
usage: python3 bench_scale.py [n_services=24000] [n_far=2000] [n_down=500] [caps=default|N]
Runs on the host or on a switch (pure Python, same as the package)."""
import json, math, os, random, sys, tempfile, time, tracemalloc
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import svc_detector, svc_models, svc_traffic

N_SVC = int(sys.argv[1]) if len(sys.argv) > 1 else 24000
N_FAR = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
N_DOWN = int(sys.argv[3]) if len(sys.argv) > 3 else 500
CAPS = sys.argv[4] if len(sys.argv) > 4 else "default"
SVC_EPIS = int(os.environ.get("SVC_EPIS", "5"))      # episodes per service (worst case: svc_models.MAX_EPISODES)
if CAPS != "default":
    svc_models.MAX_PROFILES = int(CAPS)
    svc_traffic.MAX_OBJECTS = int(CAPS)
T0 = 1797033600
NOW = T0 + 28 * 86400


def rss_kb():
    try:
        for l in open("/proc/self/status"):
            if l.startswith("VmRSS"):
                return int(l.split()[1])
    except IOError:
        pass
    return 0


def fe(i):
    return "10.%d.%d.1" % (i // 250, i % 250)


def traffic_rec(ts, i, rnd, base):
    hour = (ts // 3600) % 24
    rate = base * (0.4 + 0.6 * math.sin(math.pi * hour / 24) ** 2) * rnd.uniform(0.9, 1.1)
    n = int(rate * 300)
    return {"ts": ts, "service-id": i, "rx-pkts": n // 2, "tx-pkts": n - n // 2, "rx-bytes": n * 300,
            "tx-bytes": n * 300, "period": 300, "reset": 0}


def main():
    rnd = random.Random(1)
    r0 = rss_kb()
    tracemalloc.start()
    det = svc_detector.Detector(models=True)
    det.traffic.min_days = 0
    a = tracemalloc.get_traced_memory()[0]
    t_fill = time.time()
    # fault history: SVC_EPIS episodes per service and 20 per far end over 4 weeks
    for i in range(N_SVC):
        p = det.profiles.get("service %d" % i, create=True)
        for k in range(SVC_EPIS):
            st = T0 + rnd.randint(0, 27 * 86400)
            p.add_episode(st, rnd.randint(60, 7200), st + 7200)
    for i in range(N_FAR):
        p = det.profiles.get("far-end " + fe(i), create=True)
        for k in range(20):
            st = T0 + rnd.randint(0, 27 * 86400)
            p.add_episode(st, rnd.randint(60, 7200), st + 7200)
    for h in range(4 * 168):
        for s in svc_detector.SERIES:
            for m in range(0, 60, 10):
                det.seasonal.learn(T0 + h * 3600 + m * 60, s, rnd.randint(0, 20))
    # traffic baselines: one week of 300 s samples, written directly (as learned) for speed
    bases = [rnd.uniform(10, 5000) for _ in range(N_SVC)]
    for i in range(N_SVC):
        if len(det.traffic.obj) >= svc_traffic.MAX_OBJECTS:
            break
        o = svc_traffic.TObj(NOW - 7 * 86400)
        o.n = svc_traffic.array("H", [84 if s < 24 else 24 for s in range(48)])
        o.mean = svc_traffic.array("f", [bases[i] * (0.4 + 0.6 * math.sin(math.pi * (s % 24) / 24) ** 2)
                                         for s in range(48)])
        o.rxs, o.emu = 0.5, 0.0
        o.ev = svc_traffic.array("f", [bases[i]] * 9)
        o.last = NOW - 300
        det.traffic.obj["service %d" % i] = o
    fill_s = time.time() - t_fill
    b = tracemalloc.get_traced_memory()[0]
    tracemalloc.stop()
    path = os.path.join(tempfile.mkdtemp(), "state.json")
    blob = svc_detector.state_blob(det)
    size = len(blob)
    gap = svc_detector.model_gap(size, 60, 512)
    t = time.time()
    svc_detector.save_state(det, path)
    save_ms = (time.time() - t) * 1e3
    t = time.time()
    svc_detector.load_state(path) if hasattr(svc_detector, "load_state") else None
    load_ms = (time.time() - t) * 1e3

    # 60 s fault samples: N_DOWN objects down (services + far ends), 10 change per sample
    down = set(range(N_DOWN))

    def frec(i, ts, isdown):
        if i < N_FAR:
            o = {"far-end": fe(i), "ts": ts, "changes": 1, "last-change": ts, "service-ids": [i]}
            kind = "far_end"
            if isdown:
                o["reason"] = "far-end-unreachable"
        else:
            o = {"service-id": i, "ts": ts, "changes": 1, "last-change": ts}
            kind = "service"
            if isdown:
                o["reason"] = "oper-down"
        return kind, o

    summ = lambda ts: {"ts": ts, "services": {"spb": [N_SVC, len(down)]}, "far-ends": [N_FAR, 0],
                       "saps": [N_SVC, 0], "ports-down": 0}
    det.update(NOW - 60, [frec(i, NOW - 60, True) for i in sorted(down)], summ(NOW - 60))
    fms = []
    for k in range(60):
        ts = NOW + k * 60
        recs = []
        for _ in range(10):
            i = rnd.randrange(N_SVC)
            if i in down:
                down.discard(i)
                recs.append(frec(i, ts, False))
            else:
                down.add(i)
                recs.append(frec(i, ts, True))
        t = time.process_time()
        det.update(ts, recs, summ(ts))
        fms.append((time.process_time() - t) * 1e3)
    # 300 s traffic samples: every service reports
    tms = []
    for k in range(3):
        ts = NOW + k * 300
        recs = [traffic_rec(ts, i, rnd, bases[i]) for i in range(N_SVC)]
        t = time.process_time()
        det.update_traffic(ts, recs)
        tms.append((time.process_time() - t) * 1e3)
    fblob = len(svc_detector.faults_blob(det, NOW)) if hasattr(svc_detector, "faults_blob") else 0
    print(json.dumps({
        "version": svc_detector.VERSION, "services": N_SVC, "far_ends": N_FAR, "down": N_DOWN, "caps": CAPS, "svc_episodes": SVC_EPIS,
        "profiles_kept": len(det.profiles.p), "traffic_kept": len(det.traffic.obj),
        "model_mem_mb": round((b - a) / 1048576.0, 1), "rss_mb": round(rss_kb() / 1024.0, 1),
        "rss_start_mb": round(r0 / 1024.0, 1),
        "state_kb": round(size / 1024.0, 1), "save_every_h": round(gap / 3600.0, 2),
        "flash_model_kb_day": round(size * 86400.0 / gap / 1024, 0), "faults_blob_kb": round(fblob / 1024.0, 1),
        "save_ms": round(save_ms), "load_ms": round(load_ms),
        "fault_sample_ms_avg": round(sum(fms) / len(fms), 1), "fault_sample_ms_max": round(max(fms), 1),
        "traffic_sample_ms": [round(x) for x in tms], "fill_s": round(fill_s, 1)}))


if __name__ == "__main__":
    main()
