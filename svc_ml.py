"""Standard anomaly models of svc-insights (0.10.0), stdlib only.

Every learned layer of the detector is one of these models (names as in the model list of the review):

  model          layer                                                   state per object
  EWMA           L2 flap score (time-decay form), L3 event rate,         1 float
                 M2 seasonal baseline (one EWMA per hour-of-week slot),
                 S3 error burst, S4 hourly baseline and rx share
  Robust-Z       M1 down duration against the object's own past downs    the stored durations (int16 each)
                 (median / MAD of the log duration)
  rare-state     M1 hour of day / hour of week of a down, M4 switch       a count per state
                 count template, S3 new error code
  Flatline       S4 silent service                                       1 counter
  Page-Hinkley   S4 traffic step (two-sided, on the log ratio to the      2 floats
                 hourly baseline)
  CUSUM          S4 errors high (one-sided, on the error ratio)          1 float

Functions, not objects: the detector keeps thousands of objects, each with a few numbers in __slots__ / arrays.
"""
import math

LN2 = math.log(2.0)


# ---- EWMA ---------------------------------------------------------------------------------------------------------

def ewma(mean, x, alpha):
    """Exponentially weighted moving average. mean None / < 0 = not learned yet: start at x."""
    if mean is None or mean < 0:
        return float(x)
    return mean + alpha * (x - mean)


def ewma_decay(value, dt, half_life):
    """EWMA in time-decay form (irregular events): weight 2^(-age / half_life). A sum of events decayed this way
    is the EWMA of the event indicator scaled by 1 / alpha."""
    if dt <= 0:
        return value
    return value * math.pow(2.0, -float(dt) / half_life)


def ewma_alpha(n, cap):
    """alpha of a running mean that becomes an EWMA: 1 / n for the first cap samples, then 1 / cap."""
    return 1.0 / max(1, min(n, cap))


# ---- Robust-Z -----------------------------------------------------------------------------------------------------

MAD_TO_SIGMA = 1.4826


def median(v):
    s = sorted(v)
    n = len(s)
    if not n:
        return 0.0
    return float(s[n // 2]) if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def robust_z(x, samples, min_scale):
    """(z, median, scale): z = (x - median) / max(1.4826 * MAD, min_scale)."""
    m = median(samples)
    mad = median([abs(v - m) for v in samples])
    scale = max(MAD_TO_SIGMA * mad, min_scale)
    return (x - m) / scale, m, scale


def norm_cdf(z):
    """Share of a normal population below z (0..1)."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


# ---- rare-state ---------------------------------------------------------------------------------------------------

def rare_state(count, total, q):
    """A state is rare when its learned frequency count / total is below q (total > 0)."""
    return total > 0 and float(count) / total < q


# ---- Flatline -----------------------------------------------------------------------------------------------------

def flatline(run, flat, cap=255):
    """Length of the current run of flat samples (0 when the sample is not flat)."""
    return min(cap, run + 1) if flat else 0


# ---- Page-Hinkley -------------------------------------------------------------------------------------------------

def page_hinkley(up, down, r, delta):
    """Two-sided Page-Hinkley on a residual r whose normal mean is 0: (up, down) cumulative sums. A shift is
    detected when up (or down) reaches lambda. delta = the size of a change that is tolerated."""
    return max(0.0, up + r - delta), max(0.0, down - r - delta)


# ---- CUSUM --------------------------------------------------------------------------------------------------------

def cusum(s, x, mu, k):
    """One-sided (upper) CUSUM: S = max(0, S + x - mu - k). Alarm when S reaches h."""
    return max(0.0, s + x - mu - k)
