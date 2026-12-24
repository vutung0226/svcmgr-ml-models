# Changelog

## 0.10.0 (24 Dec 2026)
Every learned layer is now a standard model of the review list (EWMA, Robust-Z, rare-state, Flatline, Page-Hinkley,
CUSUM), in the new module `svc_ml.py`. No layer uses a formula of its own any more.

| layer | model | change |
|---|---|---|
| L2 flap score | EWMA (time-decay form) | same formula, named; findings identical |
| L3 event rate | EWMA | unchanged (shared EventRate / built-in copy); findings identical |
| M1 profile | Robust-Z + rare-state | down duration: Robust-Z of the log duration (median / MAD of the object's own downs, scale >= 1.25, Phi(z) shrunk to 0.5 with 6 pseudo-downs) in place of the rank among past downs; hour of day / hour of week = rare-state |
| M2 seasonal | EWMA | same formula (running mean -> EWMA alpha 1/600), named |
| M4 rare pattern | rare-state | class `RareState` (`RarePattern` kept as alias); findings identical |
| S3 | rare-state (new), EWMA (burst) | same formula, named |
| S4 silent / one-way / errors-high | Flatline / EWMA / CUSUM | same formula, named |
| S4 step | Page-Hinkley | two-sided Page-Hinkley on log(pps / hourly baseline), delta = 0.75 log(step_x), lambda = log(step_x), in place of "ratio >= step_x for 2 samples" |

Checks (`ml_eval/zoo/pair/replace_check.py`, `s4_check.py`, `s4_grid.py`; tuned on customers 1-5 / seed 1 only):
- Pair test, simnet2 held-out customers 6-10 (72 faults): M1 + M4 61/72 at 0.25 false a day (0.9.4: 60/72 at
  0.27); M1 + M4 + L3 64/72 at 0.48 (0.9.4: 63/72 at 0.43). L2 / L3 / M4 finding counts identical to 0.9.4.
- S4 step, 300 simulated services x 21 days, held-out seed: steps found 86/267 vs 76/267, false 15.0 vs 17.3 a day
  (the simulation is noisier than real traffic; compare, do not read as absolute). x10 found in 2 samples as
  before, x4 in 4 samples (was 2), a lasting x2.5-x3 step now found (in ~0.5-2 h). lambda 2 log(step_x): false 2.6 a
  day, 73/267 found.
- State: a 0.9.4 state loads as is (two new Page-Hinkley sums per traffic object, on flash only while non-zero).
- `svc_ml.py` added to the package (build_deb.sh, prerm / postrm).

## Unreleased (before 0.10.0)
- README: S3 and S4 rows; S4 has counters only on the BCM platforms (svcNi has no service counters on Marvell
  OS6870 / OS6575 / OS6570, where svcCmm now writes no `svc_traffic`); errors-high never fires on AOS 8 today
  (no `err-pkts`). M4 row: 20 of 30 samples (the default since 0.9.2).
- ResourceWarning fixes: config file and the RESP socket file closed explicitly (`-W error::ResourceWarning` clean).

## 0.9.4 (21 Dec 2026)
The event-rate layer (L3) uses the shared model `EventRate` of switch-agent-core (`agent_core.ml_groups`, core
1.0.10) in place of its own copy, as asked for the shared ML library.
- Same rules and numbers as 0.9.3: EWMA of the count per sample, limit mean + k * sqrt(max(mean, 1)), minimum jump
  max(min_excess, min_excess_frac x objects), no learning over the limit, 10x slower learning just under it, M2
  limit as the expected count. Checked on the 10 simulated customers (simnet2, M2 on and off): every rate-high /
  rate-normal finding and the learned means identical to 0.9.3; all other findings unchanged.
- The detector keeps the confirmation (n_above), the clear level, settling after a gap, M2 and the findings.
  `Rate` keeps the alarm state; its mean / n read and write the shared model, so the state file, the `baseline`
  field and `load_baseline` are unchanged (a 0.9.3 state loads as is).
- Where: `SWITCH_AGENT_CORE`, `/etc/switch-agent-core` (installed core package), or the source tree
  (`sw/afn/switch_insights/core`, for the unit tests). Not found or core older than 1.0.10: the built-in copy
  `BuiltinEventRate` (same calls, the 0.9.3 rules) runs L3, so L3 never goes off. The core is built only for OS6575 /
  OS6570 so far; svcCmm telemetry is also on OS6870, OS6860N, Yukon and Yukon+. The `STATUS event-rate model: ...`
  line at start and `status()["event-rate"]` say which one runs.
- Depends stays `aos-base` only. switch-agent-core goes into Depends (and the built-in copy goes) once the core is
  in the image of every telemetry platform.
- Tests: the core-only tests are skipped without the core; a test checks the built-in copy against the core sample
  by sample (random counts, objects, expected counts, learn flags), one that L3 runs without the core. 96 tests,
  with and without the core. All 20,176 findings on the 10 simulated customers are the same as 0.9.3 either way.
- (Tung) S3: the learning day for `error-new` starts at the detector's first sample, not at the first svcCmm
  error. Before, a switch that ran clean for days did not report its first error code (and any other code in the
  next 24 h) as new.
- (Vaibhav N, switch-agent core team) EventRate in the core and the L3 change.

## 0.9.3 (18 Dec 2026)
Scale: object caps sized so the flash writes stay under 1 MB a day at any number of services (24k services tested).
- `svc_traffic.MAX_OBJECTS` 6000 -> 5000, same as `svc_models.MAX_PROFILES` (5000). Worst case (every profile with
  20 episodes, every traffic object with 48 distinct hourly baselines): state 862 KB written once a day + open-fault
  file at most 128 KB a day = 990 KB a day. With 6000 traffic objects the worst case was over 1 MB; 5200 is the limit.
  With typical traffic shapes 7500 would fit; the cap is set for the worst case.
- Above the caps the detector keeps the most recently seen objects (profiles: the least recently seen 5 % are dropped
  when full, never one marked normal; traffic: new objects are not learned until old ones are dropped after 7 days).
- Bench (tools/bench_scale.py, 24000 services + 2000 far ends, 500 down, 10 changes a minute, traffic of all
  services every 300 s) on an OS6575 sim (2 vCPU QEMU): RSS 31 MB, fault sample 11 ms / 60 s, traffic sample
  0.28-0.35 s / 300 s (about 0.13 % CPU), state 472-596 KB, save 1 s, load 0.3 s. Caps raised to 24000 for
  comparison: RSS 62 MB, about 0.45 % CPU, state 2.2 MB = 2.2 MB of flash a day.
- No AOS8 switch holds 24k services: OS6575 sim stops at 225, OS6870 at 2048 ("Hardware Resources for Service
  exhausted"), svcNi caps OS6900 Q32/X72 at 8192.

## 0.9.2 (17 Dec 2026)
Flash writes: the state is written within a flash budget (`flash_kb_day`, default 512 KB a day). 0.9.1 wrote the
whole state every 15 min: 131 KB with 2000 profiles, 236 KB with 900 traffic objects = 12-61 MB a day.
- Two files. `state.json` (learned models + baseline + faults) is saved every `save_min` (now 60) minutes or less
  often when it is big, so that it uses at most 3/4 of the budget (at least once a day), and at SIGTERM.
  `state.json.faults` (open faults only, a few KB) is saved soon after a fault changes (>= 60 s apart), within 1/4
  of the budget in any 24 h. At start the newer of the two gives the open faults.
- Traffic baselines are kept on flash with 3 significant digits (at most 0.5 %; the step factor is 4): about half
  the size (2000 traffic objects: 397 -> 223 KB).
- Flash writes per day (host): 2000 profiles 384 KB, 900 traffic 384 KB, 2000 + 2000 475 KB, 5000 + 5000 0.88-1.2 MB
  (one save a day). 0.9.1: 12, 22, 61, 151 MB.
- M4 rare pattern default 20 rare samples of the last 30 (was 10 of 15). Pair test on 10 simulated customer networks,
  tuned on 1-5 (best found with false alarms <= 0.4 a day, margin below the 0.5 limit), reported on held-out 6-10:
  M1 + M4 60/72 found at 0.27 false alarms a day (10/15: 65/72 at 0.60, over the limit). M4 raises after 20 min
  instead of 10.
- Cost: a power cut or a reload (no SIGTERM) loses the learning since the last save (1-24 h); the models learn over
  days, and a VC standby learns from the master's records, so a takeover loses nothing.

## 0.9.1 (16 Dec 2026)
- Redis late after a reboot: postinst and `svc-insights.sh start` start the detector even when Redis is not up;
  the detector waits for Redis itself, however late (0.9.0 gave up after 10 min and never started; seen on HW
  after a VC reload). One STATUS line when Redis stops answering, one when it answers again; a failed
  `svc_insights` write no longer stops the detector; the old `svc_insights_state` keys are deleted once Redis answers.
- `insights traffic`: the Since column is counted from the newest sample (summary or traffic), so an alert opened
  after the last summary sample no longer shows 00:00:00.

## 0.9.0 (16 Dec 2026)
Redis budget: 1 MB for svcCmm + svc-insights together (was ~7.3 MB worst case).
- VC: no state copy in Redis any more (`svc_insights_state` + `_ts`, up to 4 MB). A standby CMM (no fresh records in
  its own Redis for 10 min) reads the master CMM's records (`redis-cli -h 127.10.<chassis>.65/.66`) and learns from
  them like the master, into its own state file; it only logs (no syslog, no `svc_insights`). After a takeover it
  is already current. The old keys are deleted at start.
- `svc_traffic` values are JSON arrays `[ts, rx-pkts, tx-pkts, rx-bytes, tx-bytes, period, reset, service-id]` or
  `[..., reset, "far-end", bvlan]` (svcCmm round 9); the 0.8.0 JSON objects are still read.
- `svc_insights` bounded to ~27 KB worst case: 30 faults (was 100), 15 recent (30), 20 traffic alerts (50),
  16 error codes (32), 10 service ids per entry (20), the explanation for the first 5 (abnormal: 15).
- An object no longer reported (service deleted, stats disabled) has its alerts closed after 2 samples (`gone`).
- A traffic alert open across an hour without a learned baseline is measured against the baseline it was raised on.

## 0.8.0 (15 Dec 2026)
- S4 traffic per service / far end (new `svc_traffic.py`): reads the HASH `svc_traffic` (svcCmm, counters of the
  services / SDP binds with stats enabled, every 300 s). Per object a weekday / weekend x hour-of-day baseline
  (48 slots), learned only from normal samples. Insights: `silent-service` (no packets for 3 samples while this
  hour normally carries >= 10 pps, object not down), `traffic-step` (>= 4x above / below and >= 50 pps, 2 samples),
  `one-way-traffic` (rx or tx stopped, 3 samples), `traffic-errors` (CUSUM on the error ratio; svcCmm has no error
  counter today, so it stays quiet). ~1 KB and ~7 us per object (host).
- S3 svcCmm errors: reads the ZSET `svc_ts_error` (svcCmm: error-level logs per call site + named codes
  grm-connect-retry, sap-duplicate). `error-new` (a code not seen in the first day), `error-burst` (count in the
  hour above the hourly EWMA + 2.5 sqrt(mean) and >= `err_min`), `error-normal`.
- svc_insights hash: new fields `traffic` (<= 50 alerts) and `errors` (<= 32 codes of the last 24 h); status
  `traffic-alerts`, `traffic-objects`, `error-codes`. Show: `insights traffic [<object>]`, `insights errors`.
- Config: `s3`, `s4` (yes/no), `traffic_silent_min`, `traffic_step_x`, `traffic_step_min`, `err_min`.
## 0.7.3 (15 Dec 2026)
- `insights` alias in /vroot/etc/profile (postinst; removed by prerm): the show CLI runs from the AOS CLI prompt.
- Show CLI without redis-cli (AOS CLI /vroot): minimal RESP client on 127.0.0.1:6379.

## 0.7.2 (14 Dec 2026)
- The master saves + publishes its state soon after an open fault changes (fault, fault-closed, abnormal,
  abnormal-closed, chronic; at most every 60 s), not only every `save_min`. HW ISSU on OS6900 VC (0.7.1): the copy
  was the 15-min old save, so the new master raised `abnormal` again for 5 faults.
- The state ts is also published (`svc_insights_state_ts`); a standby reads it every loop (about 1 min) and pulls the
  state only when it is newer. The master is still looked up every `save_min`. A 0.7.1 master (no ts key) is
  copied every `save_min` as before.
## 0.7.1 (14 Dec 2026)
- VC: the master keeps a copy of its learned state in its Redis (`svc_insights_state`); the detector on every other
  CMM (no records in its own Redis) copies it to its own state file over the VC internal network (`sync = yes`).
  After a takeover the new master starts from that state instead of learning again (L3 1 day, M4 2 days).
- Open faults are saved in the state: after a restart or takeover a fault with the same reason is not announced
  again (no duplicate syslog); one not reported again within `confirm_samples` (5) samples is closed.
- Settle after a gap in the data (>= 2 periods): `settle_samples` (10) samples without L3 / M2 / M4 alerts or
  learning; L1 faults and L2 flaps still run. A gap is no longer averaged into the period.
- State saved every `save_min` (15) minutes instead of hourly (a chassis reload sends no SIGTERM).
- Every redis-cli call has a timeout (postinst, start script, detector): `redis-cli ping` blocks when Redis is down.
## 0.7.0 (14 Dec 2026)
- M2 "seasonal-high" alerts off by default (`m2_alerts = no`); M2 still learns and L3 uses it.
- L3 minimum excess relative to the size of the series: `min_excess_frac = 0.05` (max with `min_excess`).
- Held-out customers 6-10 (72 cases): all alerts 66/72 at 0.71 false alarms/day (0.6.5: 66/72 at 3.00).

## 0.6.5 (13 Dec 2026)
- M4 rare switch pattern (rare-template): `m4`, `m4_k`, `m4_n`, `m4_q`. M1 + M4 65/72 at 0.60/day.

## 0.6.4 (11 Dec 2026)
- M2 own persistence and minimum excess (`m2_n_above` 3, `m2_min_excess` 6).

## 0.6.3 and older
- 0.6.3 state JSON + zlib, int16 / float32 storage; 0.6 M1 profiles + M2 seasonal; 0.5 old/new status, syslog,
  state on flash, enable / mode; 0.4 config file; 0.3 history replay without learning; 0.2 svc_insights hash.
