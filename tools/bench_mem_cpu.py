#!/usr/bin/env python3
"""Memory and CPU of the svc-insights models at a given scale (server; scale to HW with a factor).
Memory: tracemalloc of the learned state (profiles + seasonal + rates) and the size of the state file on flash.
CPU: detector update() per 60 s sample with n_obj objects of which n_down are down, faults changing.
usage: python3 bench_mem_cpu.py [n_profiles=2000] [n_down=200]"""
import json, os, random, sys, tempfile, time, tracemalloc
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import svc_detector, svc_models

N_PROF = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
N_DOWN = int(sys.argv[2]) if len(sys.argv) > 2 else 200
T0 = 1797033600


def fill(det, rnd):
    """N_PROF objects with 20 past episodes each and 4 weeks of seasonal history on every series."""
    for i in range(N_PROF):
        p = det.profiles.get("far-end 10.%d.%d.1" % (i // 250, i % 250), create=True)
        for k in range(20):
            st = T0 + rnd.randint(0, 27 * 86400)
            p.add_episode(st, rnd.randint(60, 7200), st + 7200)
    for h in range(4 * 168):
        for s in svc_detector.SERIES:
            for m in range(0, 60, 10):
                det.seasonal.learn(T0 + h * 3600 + m * 60, s, rnd.randint(0, 20))


def main():
    rnd = random.Random(1)
    tracemalloc.start()
    det = svc_detector.Detector(models=True)
    a = tracemalloc.get_traced_memory()[0]
    fill(det, rnd)
    b = tracemalloc.get_traced_memory()[0]
    tracemalloc.stop()
    path = os.path.join(tempfile.mkdtemp(), "state.json")
    svc_detector.save_state(det, path)
    size = os.path.getsize(path)
    # CPU: n_down far ends down, a few change every sample
    down = set(range(N_DOWN))
    samples = []
    for k in range(120):
        ts = T0 + 28 * 86400 + k * 60
        recs = []
        for _ in range(5):
            i = rnd.randrange(N_PROF)
            o = {"far-end": "10.%d.%d.1" % (i // 250, i % 250), "ts": ts, "changes": 1, "last-change": ts,
                 "service-ids": [i]}
            if i in down:
                down.discard(i)
            else:
                down.add(i)
                o["reason"] = "far-end-unreachable"
            recs.append(("far_end", o))
        summ = {"ts": ts, "services": {"vxlan": [N_PROF * 5, len(down) * 5]}, "far-ends": [N_PROF, len(down)],
                "saps": [0, 0], "ports-down": 0}
        samples.append((ts, recs, summ))
    for i in list(down):                          # open faults at start
        det.update(T0 + 28 * 86400 - 60, [("far_end", {"far-end": "10.%d.%d.1" % (i // 250, i % 250), "ts": 0,
                   "changes": 1, "last-change": T0, "reason": "far-end-unreachable", "service-ids": [i]})],
                   {"ts": 0, "services": {"vxlan": [1, 1]}, "far-ends": [N_PROF, len(down)], "saps": [0, 0],
                    "ports-down": 0})
    t0 = time.process_time()
    for ts, recs, summ in samples:
        det.update(ts, recs, summ)
    ms = (time.process_time() - t0) / len(samples) * 1e3
    print(json.dumps({"version": svc_detector.VERSION, "profiles": N_PROF, "down": N_DOWN,
                      "model_mem_kb": round((b - a) / 1024.0, 1), "state_file_kb": round(size / 1024.0, 1),
                      "update_ms_per_sample": round(ms, 2)}))


if __name__ == "__main__":
    main()
