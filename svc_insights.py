#!/usr/bin/env python3
"""show insights services: read the svc_insights hash written by svc_detector.py live --publish.

usage:
  svc_insights.py [summary]            health, counts, rate series (now / normal)
  svc_insights.py findings             open faults with reason + action, flapping objects, rate alerts
  svc_insights.py object <id>          one object, e.g. "far-end 20.20.20.2", "service 102", "port 1/1/3"
  svc_insights.py recent               the last findings (opened / closed / flapping / rate)
  svc_insights.py traffic [<object>]   S4: traffic alerts per service / far end (silent, step, one-way, errors)
  svc_insights.py errors               S3: svcCmm error codes of the last 24 h (count this hour / normal)
  --dut IP                             read a lab DUT through svc-telemetry-tests (default: local redis-cli)
  --json                               raw JSON
Stdlib only.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import svc_detector  # noqa: E402


def load(dut):
    if not dut:
        return svc_detector.read_insights()
    src = svc_detector.DutRedis(dut)
    out = src.d.root("redis-cli --raw hgetall %s" % svc_detector.INSIGHTS_KEY).splitlines()
    out = [l for l in out if l and not l.startswith("redis-cli")]
    return dict((out[i], json.loads(out[i + 1])) for i in range(0, len(out) - 1, 2))


def ago(ts, now):
    if not ts:
        return "-"
    d = max(0, int(now - ts))
    return "%dd%02dh" % (d // 86400, d % 86400 // 3600) if d >= 86400 else "%02d:%02d:%02d" % (d // 3600, d % 3600 // 60, d % 60)


def ids(v, n=6):
    if not v:
        return ""
    return ",".join(str(x) for x in v[:n]) + (",..." if len(v) > n else "")


def show_summary(h, now):
    st = h.get("status", {})
    print("Service insights   health: %s   (detector v%s, %d samples, period %s s, last sample %s ago)"
          % (st.get("health", "?").upper(), st.get("version", "?"), st.get("samples", 0), st.get("period"),
             ago(st.get("ts"), now)))
    print("  open faults : %d%s" % (st.get("open-faults", 0),
                                    "" if st.get("faults-shown") == st.get("open-faults") else " (%d shown)" % st.get("faults-shown", 0)))
    print("  flapping    : %d" % st.get("flapping", 0))
    print("  abnormal    : %d  (open faults unusual for their own object; models: %d profiles)"
          % (st.get("abnormal", 0), st.get("profiles", 0)))
    if st.get("seasonal-alerts"):
        print("  seasonal    : %s above what is normal at this time" % ", ".join(st["seasonal-alerts"]))
    print("  rate alerts : %s" % (", ".join(st.get("rate-alerts") or []) or "none"))
    if "traffic-objects" in st:
        print("  traffic     : %d alerts, %d objects with counters%s" % (
            st.get("traffic-alerts", 0), st.get("traffic-objects", 0),
            "" if st.get("traffic-ts") else " (no svc_traffic sample yet: stats enabled on no service?)"))
        bursts = [e["code"] for e in h.get("errors", []) if e.get("burst")]
        print("  svcCmm errors: %d codes in 24 h%s" % (len(h.get("errors", [])),
                                                       (", burst: " + ", ".join(bursts)) if bursts else ""))
    if st.get("learning"):
        print("  baseline    : learning (rate alerts start after the warm-up)")
    print("\n  %-15s %6s %8s  %s" % ("Series", "Now", "Normal", "Alert"))
    for n, r in sorted(h.get("rates", {}).items()):
        print("  %-15s %6s %8s  %s" % (n, r.get("now"), r.get("normal"), "YES" if r.get("alert") else "no"))


def show_findings(h, now):
    fl = h.get("faults", [])
    print("Open faults (%d)" % len(fl))
    print("  %-26s %-8s %-28s %-9s %s" % ("Object", "Severity", "Reason", "Down for", "Services"))
    for f in fl:
        print("  %-26s %-8s %-28s %-9s %s" % (f["object"][:26], f["severity"], f["reason"][:28], ago(f.get("since"), now),
                                            ids(f.get("service-ids"))))
        print("  %26s action: %s" % ("", f.get("action")))
        if "score" in f:
            print("  %26s score : %.2f%s%s%s" % ("", f["score"], " ABNORMAL" if f.get("abnormal") else "",
                                              " CHRONIC" if f.get("chronic") else "",
                                              (" - " + f["why"]) if f.get("why") else ""))
    fp = h.get("flapping", [])
    if fp:
        print("\nFlapping (%d)" % len(fp))
        for f in fp:
            print("  %-26s score %s" % (f["object"], f["score"]))
    alerts = [(n, r) for n, r in sorted(h.get("rates", {}).items()) if r.get("alert")]
    if alerts:
        print("\nRate alerts")
        for n, r in alerts:
            print("  %-15s now %s, normal %s" % (n, r.get("now"), r.get("normal")))


def show_object(h, oid, now):
    hit = False
    for f in h.get("faults", []):
        if f["object"] == oid:
            hit = True
            print("%s: %s (%s), down for %s" % (oid, f["reason"], f["severity"], ago(f.get("since"), now)))
            print("  action  : %s" % f.get("action"))
            if "score" in f:
                print("  score   : %.2f%s%s %s" % (f["score"], " (abnormal)" if f.get("abnormal") else "",
                                                " (chronic)" if f.get("chronic") else "", f.get("why", "")))
            if f.get("service-ids"):
                print("  services: %s" % ids(f["service-ids"], 20))
    for f in h.get("flapping", []):
        if f["object"] == oid:
            hit = True
            print("%s: flapping, score %s" % (oid, f["score"]))
    ev = [r for r in h.get("recent", []) if r.get("object") == oid or oid in r.get("objects", [])]
    for r in ev:
        print("  %s %-16s %s" % (time.strftime("%m-%d %H:%M:%S", time.localtime(r["ts"])), r["finding"],
                                 r.get("reason", "")))
    if not hit and not ev:
        print("%s: no open fault, no recent finding" % oid)


def show_recent(h):
    for r in h.get("recent", []):
        extra = (" (%s, ...)" % ", ".join(r["objects"][:3])) if r.get("count") else ""
        st = ("  [%s -> %s]" % (r["old-status"], r["new-status"])) if "old-status" in r else ""
        print("%s %-16s %-26s %s%s%s" % (time.strftime("%m-%d %H:%M:%S", time.localtime(r["ts"])), r["finding"],
                                         r.get("object", "")[:26], r.get("reason", ""), st, extra))


def pps(v):
    if v is None:
        return "-"
    return "%.1f K" % (v / 1000.0) if v >= 10000 else "%g" % v


def show_traffic(h, oid, now):
    tr = h.get("traffic", [])
    if oid:
        tr = [t for t in tr if t["object"] == oid]
        if not tr:
            print("%s: no traffic alert" % oid)
        for t in tr:
            print("%s: %s (%s)" % (oid, t["insight"], t["reason"]))
            print("  start / duration: %s / %s" % (time.strftime("%m-%d %H:%M", time.localtime(t["since"])),
                                                   ago(t["since"], now)))
            print("  now / normal    : %s pps / %s pps (%s baseline)" % (pps(t.get("now")), pps(t.get("normal")),
                                                                       t.get("baseline", "-")))
            print("  evidence        : %s pps (last samples)" % " ".join(pps(v) for v in t.get("evidence", [])))
            print("  action          : %s" % t.get("action"))
        return
    print("Traffic alerts (%d)" % len(tr))
    print("  %-24s %-16s %-11s %10s %10s  %s" % ("Object", "Insight", "Reason", "Now pps", "Normal", "Since"))
    for t in tr:
        print("  %-24s %-16s %-11s %10s %10s  %s" % (t["object"][:24], t["insight"], t["reason"], pps(t.get("now")),
                                                    pps(t.get("normal")), ago(t["since"], now)))


def show_errors(h, now):
    er = h.get("errors", [])
    print("svcCmm errors, last 24 h (%d codes)" % len(er))
    print("  %-34s %6s %7s %7s %-9s %s" % ("Code", "Hour", "Normal", "Total", "Last", "Detail"))
    for e in er:
        print("  %-34s %6s %7s %7s %-9s %s%s" % (e["code"][:34], e["hour"], e["normal"], e["total"], ago(e["last"], now),
                                               e.get("detail", "")[:50], "  BURST" if e.get("burst") else ""))
    for e in er:
        if e.get("burst"):
            print("  %s: %s" % (e["code"], e.get("action")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", nargs="?", default="summary", choices=("summary", "findings", "object", "recent",
                                                                  "traffic", "errors"))
    ap.add_argument("obj", nargs="*")
    ap.add_argument("--dut")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    h = load(a.dut)
    if not h:
        print("no %s key: start svc_detector.py live --publish" % svc_detector.INSIGHTS_KEY)
        return 1
    if a.json:
        print(json.dumps(h if a.what == "summary" else h.get({"findings": "faults"}.get(a.what, a.what)), indent=1))
        return 0
    st = h.get("status", {})
    # traffic alerts open at the svc_traffic sample ts, which can be newer than the last summary sample
    now = max(st.get("ts") or 0, st.get("traffic-ts") or 0) or time.time()
    if a.what == "summary":
        show_summary(h, now)
    elif a.what == "findings":
        show_findings(h, now)
    elif a.what == "object":
        show_object(h, " ".join(a.obj), now)
    elif a.what == "traffic":
        show_traffic(h, " ".join(a.obj), now)
    elif a.what == "errors":
        show_errors(h, now)
    else:
        show_recent(h)
    return 0


if __name__ == "__main__":
    sys.exit(main())
