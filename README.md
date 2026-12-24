# svc-insights

Service Manager telemetry detector for OmniSwitch (AOS 8). Runs on the switch, reads the svcCmm records in the
local Redis (`svc_ts_summary`, `svc_ts_far_end`, `svc_ts_service`, `svc_ts_port`, `svc_ts_global`, written by
svcCmm `smgr_telemetry.cpp`) and writes its findings to the Redis hash `svc_insights` (shown by `svc_insights.py`).
Python 3 standard library only.

## Layers and models
Since 0.10.0 every learned layer is a standard model of the review list (functions in `svc_ml.py`).

| | Model | What | Where |
|---|---|---|---|
| L1 rules | (fixed rules) | a record with a reason opens a fault (with the action), an up / cleared record closes it | svc_detector.py |
| L2 flap score | EWMA (time-decay form) | per object: EWMA of the state changes, decay with a half-life, +1 per change; raise >= 4, clear < 1 | svc_detector.Flap |
| L3 event rate | EWMA | EWMA baseline of 5 switch series; alert when x > mean + k*sqrt(mean) and x - mean >= max(min_excess, min_excess_frac * objects) | svc_detector.py + the shared `EventRate` model (switch-agent-core >= 1.0.10; without it the built-in copy `BuiltinEventRate`) |
| M1 profile | Robust-Z + rare-state | per object: Robust-Z of the log down duration against the object's own past downs (median / MAD), rare-state of the hour of day / hour of week -> abnormal / chronic | svc_models.Profiles |
| M2 seasonal | EWMA | EWMA of the count per hour-of-week slot; used by L3 (an expected count is not an alert); own alerts off by default | svc_models.Seasonal |
| M4 rare pattern | rare-state | rare / new mix of 6 switch counts; 2 days learning, 20 of 30 samples rare | svc_models.RareState |
| S3 svcCmm errors | rare-state, EWMA | per error code (`svc_ts_error`): error-new = code never seen after the first day, error-burst over the hourly EWMA | svc_traffic.Errors |
| S4 traffic | Flatline, Page-Hinkley, EWMA, CUSUM | per service / far end (`svc_traffic`): silent (Flatline), step (Page-Hinkley on log(pps / hourly EWMA baseline)), one-way (EWMA of the rx share), errors-high (CUSUM). Counters only on the BCM platforms (OS6860N, Yukon, Yukon+): svcNi has no service counters on Marvell (OS6870, OS6575, OS6570), where svcCmm writes no `svc_traffic` and S4 stays idle. errors-high needs `err-pkts`, which svcCmm does not write yet (no HW error counter per service): it never fires on AOS 8 today | svc_traffic.Traffic |
| S1 (optional) | supervised trees | trained off-box, loaded from a model file | svc_s1.py |

## Files
- `svc_detector.py` detector (replay / live / dump), config file, syslog, state on flash
- `svc_ml.py` the standard models (EWMA, Robust-Z, rare-state, Flatline, Page-Hinkley, CUSUM)
- `svc_models.py` M1, M2, M4; `svc_traffic.py` S3, S4; `svc_s1.py` S1 loader
- `svc_insights.py` "show insights" view of the `svc_insights` hash
- `test_svc_detector.py` unit tests: `python3 -m unittest test_svc_detector`
- `pkg/` deb layout (`DEBIAN/` scripts, `etc/svc-insights.conf`, `etc/svc-insights.sh`); `build_deb.sh` -> `dist/`
- `tools/` bench_mem_cpu.py (RAM / CPU at scale), run24h.py (24 h lab run with fault injection), svcins_stats.sh

## Build and install
```
python3 -m unittest test_svc_detector
sh build_deb.sh                      # dist/svc-insights_<version>_all.deb (version from pkg/DEBIAN/control)
```
On the switch the deb is installed with pkgmgr (deb in /flash/<running dir>/pkg/, see the ML model document).

Design and results: svcmgr-agent docs/svc_telemetry_ml_model.md, report_svc_ml_models.html.
