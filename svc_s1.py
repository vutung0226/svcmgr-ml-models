"""S1: supervised anomaly model (gradient boosted trees trained off the switch), pure-Python inference (stdlib).

Model file = JSON + zlib. Arrays inside are packed little-endian and base64 encoded:
  f  int16   feature index per node (-1 = leaf)
  t  float32 split threshold per node (go left if x <= t; missing / NaN follows the stored side)
  l  int16   left child (node index inside its tree)
  r  int16   right child
  m  int8    1 = missing values go left
  v  float32 leaf value (raw score)
  roots int32 offset of each tree in the node arrays
P(anomaly) = sigmoid(base + sum of the leaf values of all trees).
Prototype: not wired into svc_detector yet (features are computed by ml_eval/supervised.py today)."""
import base64
import json
import math
import sys
import zlib
from array import array

FORMAT = 1


def _pack(tc, values):
    a = array(tc, values)
    if sys.byteorder != "little":
        a.byteswap()
    return base64.b64encode(a.tobytes()).decode()


def _unpack(tc, s):
    a = array(tc)
    a.frombytes(base64.b64decode(s))
    if sys.byteorder != "little":
        a.byteswap()
    return a


def export_hgb(model, features, threshold, path, meta=None):
    """sklearn HistGradientBoostingClassifier (binary) -> model file. Returns (raw JSON bytes, file bytes)."""
    f, t, l, r, m, v, roots = [], [], [], [], [], [], []
    for row in model._predictors:
        nodes = row[0].nodes
        if len(nodes) > 32767:
            raise ValueError("tree too large for int16 node indices")
        roots.append(len(f))
        for nd in nodes:
            leaf = bool(nd["is_leaf"])
            f.append(-1 if leaf else int(nd["feature_idx"]))
            t.append(0.0 if leaf else float(nd["num_threshold"]))
            l.append(0 if leaf else int(nd["left"]))
            r.append(0 if leaf else int(nd["right"]))
            m.append(int(nd["missing_go_to_left"]))
            v.append(float(nd["value"]) if leaf else 0.0)
    doc = {"format": FORMAT, "kind": "gbt-binary", "features": list(features), "threshold": float(threshold),
           "base": float(model._baseline_prediction.ravel()[0]), "trees": len(roots), "nodes": len(f),
           "roots": _pack("i", roots), "f": _pack("h", f), "t": _pack("f", t), "l": _pack("h", l),
           "r": _pack("h", r), "m": _pack("b", m), "v": _pack("f", v), "meta": meta or {}}
    raw = json.dumps(doc, separators=(",", ":")).encode()
    z = zlib.compress(raw, 9)
    with open(path, "wb") as fh:
        fh.write(z)
    return len(raw), len(z)


class Model(object):
    __slots__ = ("features", "threshold", "base", "roots", "f", "t", "l", "r", "m", "v", "meta")

    @classmethod
    def load(cls, path):
        with open(path, "rb") as fh:
            doc = json.loads(zlib.decompress(fh.read()).decode())
        if doc.get("format") != FORMAT or doc.get("kind") != "gbt-binary":
            raise ValueError("unknown model format")
        mo = cls()
        mo.features, mo.threshold, mo.base, mo.meta = doc["features"], doc["threshold"], doc["base"], doc.get("meta")
        mo.roots = _unpack("i", doc["roots"])
        mo.f, mo.t, mo.l, mo.r = _unpack("h", doc["f"]), _unpack("f", doc["t"]), _unpack("h", doc["l"]), _unpack("h", doc["r"])
        mo.m, mo.v = _unpack("b", doc["m"]), _unpack("f", doc["v"])
        return mo

    def proba(self, x):
        """x: list of floats in self.features order (NaN = missing). Returns P(anomaly)."""
        f, t, l, r, m, v = self.f, self.t, self.l, self.r, self.m, self.v
        s = self.base
        for o in self.roots:
            i = o
            fi = f[i]
            while fi >= 0:
                xv = x[fi]
                if xv != xv:
                    i = o + (l[i] if m[i] else r[i])
                elif xv <= t[i]:
                    i = o + l[i]
                else:
                    i = o + r[i]
                fi = f[i]
            s += v[i]
        if s < -30:
            return 0.0
        return 1.0 / (1.0 + math.exp(-s))
