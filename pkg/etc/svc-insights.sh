#!/bin/sh
# svc-insights control: start | stop | restart | status | show [summary|findings|object <id>|recent]
# Runs the Service Manager telemetry detector (svc_detector.py) on the switch: reads svc_ts_* from the local Redis
# (written by svcCmm), writes the svc_insights hash. Needs the telemetry-agent package (Redis) and /bin/python3.
DIR=/flash/svc-insights
PY=/bin/python3
LOG=$DIR/findings.log
CONF=$DIR/svc-insights.conf
PAT='[s]vc_detector.py live'

pid() { pgrep -f "$PAT" | head -n 1; }

case "$1" in
    start)
        if [ -n "$(pid)" ]; then echo "svc-insights already running (pid $(pid))"; exit 0; fi
        if grep -q '^ *enable *= *no' $CONF 2>/dev/null; then echo "svc-insights disabled (enable = no in $CONF)"; exit 0; fi
        # 0.9.1: no Redis check here: the detector waits for Redis itself (Redis can come up late after a reboot)
        timeout 3 redis-cli ping > /dev/null 2>&1 || echo "Redis not running yet: the detector waits for it (telemetry-agent)"
        cd $DIR || exit 1
        ARGS="live --publish --log $LOG --state $DIR/state.json"
        [ -f $CONF ] && ARGS="$ARGS --config $CONF"
        (trap '' HUP; exec $PY svc_detector.py $ARGS > /dev/null 2>&1 < /dev/null) &
        sleep 2
        if [ -n "$(pid)" ]; then
            echo "svc-insights started (pid $(pid))"
            /usr/bin/logger -t svc-insights "started pid $(pid)"
        else
            echo "svc-insights failed to start, see $LOG"; exit 1
        fi
        ;;
    stop)
        p=$(pid)
        if [ -z "$p" ]; then echo "svc-insights not running"; exit 0; fi
        kill $p
        n=0
        while [ -n "$(pid)" ] && [ $n -lt 10 ]; do sleep 1; n=$((n + 1)); done
        [ -n "$(pid)" ] && kill -9 $(pid)
        /usr/bin/logger -t svc-insights "stopped"
        echo "svc-insights stopped"
        ;;
    restart)
        $0 stop; $0 start
        ;;
    status)
        p=$(pid)
        if [ -n "$p" ]; then
            echo "svc-insights running (pid $p), rss $(awk '/VmRSS/{print $2" "$3}' /proc/$p/status)"
        else
            echo "svc-insights not running"
        fi
        ;;
    show)
        shift
        cd $DIR && exec $PY svc_insights.py "$@"
        ;;
    *)
        echo "usage: $0 {start|stop|restart|status|show [summary|findings|object <id>|recent]}"
        exit 1
        ;;
esac
