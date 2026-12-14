#!/bin/sh
# one line: rss_kb utime stime(ticks) insights_bytes findings_log_bytes load1
p=$(pgrep -f '[s]vc_detector.py live' | head -n 1)
[ -z "$p" ] && { echo "detector-not-running"; exit 0; }
rss=$(awk '/VmRSS/{print $2}' /proc/$p/status)
cpu=$(cut -d' ' -f14,15 /proc/$p/stat)
ins=$(redis-cli memory usage svc_insights)
log=$(wc -c < /flash/svcins/findings.log)
echo "STATS pid=$p rss_kb=$rss cpu_ticks=$cpu insights_bytes=$ins log_bytes=$log load=$(cut -d' ' -f1 /proc/loadavg)"
