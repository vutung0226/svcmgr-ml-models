# Changelog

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
