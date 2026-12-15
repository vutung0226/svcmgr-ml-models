# Changelog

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
