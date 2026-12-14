#!/usr/bin/env python3
"""24 h detector run on a lab DUT with fault injection (plan W3 Wed 23).

Starts svc_detector.py live --publish on the DUT (background, HUP ignored, log /flash/svcins/findings.log), then repeats a 3 h cycle:
  +0:05  far-end outage   port 1/1/1 down 6 min    -> far-end faults (3), rate-high far-ends-down after warm-up
  +0:30  far-end flap     port 1/1/1 down/up x5     -> flapping on the far ends
  +1:10  access port down port 1/1/3 down 6 min     -> port fault (if SAPs on 1/1/3)
  +1:40  no-SAP service   service 2000 without SAP 10 min -> info fault, then cleared
Every 30 min: detector RSS, CPU time, svc_insights size. Injections and checks go to run24h.jsonl (host).
usage: run24h.py --dut IP [--hours 24] [--warmup 120] [--out DIR]
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "svc-telemetry-tests", "lib"))
sys.path.insert(0, os.path.join(HERE, ".."))
from dutlib import Dut  # noqa: E402

DIR = "/flash/svcins"


class Run(object):
    def __init__(self, ip, out):
        self.ip, self.out = ip, out
        self.d = Dut(ip)

    def log(self, ev, **kw):
        kw.update({"t": int(time.time()), "ev": ev})
        with open(self.out, "a") as f:
            f.write(json.dumps(kw) + "\n")
        print(json.dumps(kw), flush=True)

    def cli(self, cmd):
        for i in range(3):
            try:
                return self.d.cli(cmd)
            except Exception as e:  # noqa: BLE001  ssh drop: reconnect and retry
                self.log("ssh-retry", err=str(e)[:100])
                time.sleep(20)
                self.d = Dut(self.ip)
        return ""

    def root(self, cmd, timeout=60):
        for i in range(3):
            try:
                return self.d.root(cmd, timeout=timeout)
            except Exception as e:  # noqa: BLE001
                self.log("ssh-retry", err=str(e)[:100])
                time.sleep(20)
                self.d = Dut(self.ip)
        return ""

    def start(self, warmup):
        for f in ("svc_detector.py", "svc_insights.py", "svcins_stats.sh"):
            self.d.put(os.path.join(HERE, f), "/flash/" + f)
        self.root("mkdir -p %s; mv /flash/svc_detector.py /flash/svc_insights.py /flash/svcins_stats.sh %s/; pkill -f '[s]vc_detector.py live'; "
                  "redis-cli del svc_insights; cd %s; (trap '' HUP; exec python3 svc_detector.py live --publish --warmup %d "
                  "> findings.log 2>&1 < /dev/null) & disown" % (DIR, DIR, DIR, warmup))
        time.sleep(5)
        self.log("start", pid=self.root("pgrep -f '[s]vc_detector.py live'").strip()[-40:], warmup=warmup)

    def stats(self):
        out = self.root("sh %s/svcins_stats.sh" % DIR)
        line = [l for l in out.splitlines() if l.startswith(("STATS", "detector-not-running"))]
        self.log("stats", raw=line[-1] if line else out[-200:])

    def wait_until(self, t):
        while time.time() < t:
            time.sleep(min(30, max(1, t - time.time())))

    def cycle(self, t0, n):
        self.wait_until(t0 + 300)
        self.log("inject", cycle=n, what="far-end outage", cmd="port 1/1/1 down 6 min")
        self.cli("interfaces port 1/1/1 admin-state disable")
        self.wait_until(t0 + 300 + 360)
        self.cli("interfaces port 1/1/1 admin-state enable")
        self.log("restore", cycle=n, what="far-end outage")
        self.wait_until(t0 + 1800)
        self.log("inject", cycle=n, what="far-end flap", cmd="port 1/1/1 down/up x5, 70 s each")
        for i in range(5):
            self.cli("interfaces port 1/1/1 admin-state disable")
            time.sleep(70)
            self.cli("interfaces port 1/1/1 admin-state enable")
            time.sleep(70)
        self.log("restore", cycle=n, what="far-end flap")
        self.wait_until(t0 + 4200)
        self.log("inject", cycle=n, what="access port down", cmd="port 1/1/3 down 6 min")
        self.cli("interfaces port 1/1/3 admin-state disable")
        self.wait_until(t0 + 4200 + 360)
        self.cli("interfaces port 1/1/3 admin-state enable")
        self.log("restore", cycle=n, what="access port down")
        self.wait_until(t0 + 6000)
        self.log("inject", cycle=n, what="no-sap service", cmd="service 2000 vxlan without SAP 10 min")
        self.cli("service 2000 vxlan vnid 2000;;service 2000 admin-state enable")
        self.wait_until(t0 + 6600)
        self.cli("no service 2000")
        self.log("restore", cycle=n, what="no-sap service")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dut", required=True)
    ap.add_argument("--hours", type=float, default=24)
    ap.add_argument("--warmup", type=int, default=120)
    ap.add_argument("--out", default=os.path.join(HERE, "runs"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    r = Run(a.dut, os.path.join(a.out, "run24h_%s.jsonl" % time.strftime("%Y%m%d-%H%M")))
    r.start(a.warmup)
    end = time.time() + a.hours * 3600
    n = 0
    # first cycle after the warm-up so the rate layer is ready (period 60 s -> warmup samples * 60 s)
    t0 = time.time() + a.warmup * 60
    r.log("plan", first_cycle=int(t0), end=int(end))
    next_stats = time.time()
    while time.time() < end:
        if time.time() >= next_stats:
            r.stats()
            next_stats = time.time() + 1800
        if time.time() >= t0 and t0 + 10800 <= end + 600:
            n += 1
            r.cycle(t0, n)
            r.stats()
            t0 += 10800
        time.sleep(30)
    r.stats()
    r.log("end", cycles=n)


if __name__ == "__main__":
    main()
