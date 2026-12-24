"""
Stage 8 - tridosha estimate from a cleaned session.

Two estimators share one feature vector (`session_features`):

1. `classical_estimate` - transparent rules taken from classical Nadi Pariksha
   descriptions, mapped onto measured pulse features. NOT validated: there are no
   dosha labels yet. Use it to exercise the pipeline and to see which features
   drive the result, never as a diagnosis.

       rule      classical idea                         measured feature
       Vega      Vata fast, Pitta moderate, Kapha slow  heart rate
       Tala      Vata irregular, Kapha steady           beat-interval variation (CVNN)
       Gati      Pitta sharp "frog" upstroke,           systolic rise time
                 Kapha slow broad "swan" wave
       Sthana    the dosha felt most at its own finger  pulse size at the V / P / K site,
                 (index = Vata, middle = Pitta,         corrected for each site's
                 ring = Kapha)                          contact force

2. `DoshaModel` - learned from labelled sessions (CCRAS prakriti scale or a vaidya's
   V/P/K split). The target is the composition (V, P, K summing to 100 %), fitted as
   two log-ratios log(V/K), log(P/K) with ridge regression. Train with
   scripts/train_dosha_model.py, which scores it leave-one-subject-out.

Both return a `DoshaResult` with the V/P/K percentages, the evidence behind them and
a quality flag. A session whose beats could not be trusted returns no estimate.
"""
import json
from dataclasses import dataclass, field

import numpy as np

DOSHAS = ("vata", "pitta", "kapha")
SITE_FEATURES = ("perfusion_index_pct", "rise_time_ms", "crest_time_ratio", "notch_rel_height",
                 "diastolic_rel_height", "delta_t_ms", "systolic_area_ratio", "width_50_ms")
MIN_ACCEPTANCE = 0.3    # a site is usable when at least 30 % of its beats passed the gate
MIN_BEATS = 15


@dataclass
class DoshaResult:
    composition: dict                       # {"vata": %, "pitta": %, "kapha": %}
    dominant: str                           # e.g. "Vata", "Vata-Pitta"
    method: str                             # "classical rules (unvalidated)" or "trained model"
    quality: str                            # "good", "fair", "insufficient"
    evidence: list = field(default_factory=list)   # (rule, value, V, P, K, note)
    usable_sites: list = field(default_factory=list)
    features: dict = field(default_factory=dict)

    def to_dict(self):
        return {"composition_pct": self.composition, "dominant": self.dominant, "method": self.method,
                "quality": self.quality, "usable_sites": self.usable_sites,
                "evidence": [dict(zip(("rule", "value", "vata", "pitta", "kapha", "note"), e)) for e in self.evidence],
                "features": {k: (None if v is None or (isinstance(v, float) and not np.isfinite(v)) else v)
                             for k, v in self.features.items()}}


# ---------------------------------------------------------------- features
def session_features(result):
    """
    One feature vector per session from a PipelineResult.
    Rhythm features are pooled over usable sites; morphology is kept per site
    (prefix vata_/pitta_/kapha_); site_share_* is each site's share of the total
    pulse size after dividing out its contact force. Without a force reading they stay
    NaN: raw pulse size mostly shows how hard the strap presses each site.
    """
    feats, usable = {}, []
    for ch in result.channels:
        n = len(ch.table.get("accepted", []))
        acc = ch.acceptance
        feats[f"{ch.name}_acceptance"] = acc
        if n >= MIN_BEATS and acc >= MIN_ACCEPTANCE and ch.features:
            usable.append(ch.name)
            shape_ok = bool(ch.features.get("shape_ok", True))
            feats[f"{ch.name}_shape_ok"] = float(shape_ok)
            for k in SITE_FEATURES:
                # a distorted waveform (squeezed artery) keeps its size, not its shape numbers
                keep = shape_ok or k == "perfusion_index_pct"
                feats[f"{ch.name}_{k}"] = _f(ch.features.get(k)) if keep else np.nan
    ok = [ch for ch in result.channels if ch.name in usable]
    for k in ("hr_bpm", "cvnn_pct", "rmssd_ms"):
        vals = [_f(ch.features.get(k)) for ch in ok]
        vals = [v for v in vals if np.isfinite(v)]
        feats[k] = float(np.median(vals)) if vals else np.nan

    # site dominance: pulse size per unit contact force, as shares of the total
    size = {}
    for ch in ok:
        pi = _f(ch.features.get("perfusion_index_pct"))
        force = _f(ch.features.get("contact_force_raw"))
        if np.isfinite(force):
            size[ch.name] = pi / force if force > 50 else pi
    if len(size) == 3 and all(np.isfinite(v) and v > 0 for v in size.values()):
        tot = sum(size.values())
        for name, v in size.items():
            feats[f"site_share_{name}"] = v / tot
    for name in DOSHAS:
        feats.setdefault(f"site_share_{name}", np.nan)

    for k in ("rise_time_ms", "crest_time_ratio", "width_50_ms", "notch_rel_height", "delta_t_ms"):
        vals = [feats.get(f"{s}_{k}", np.nan) for s in usable]
        vals = [v for v in vals if np.isfinite(v)]
        feats[k] = float(np.median(vals)) if vals else np.nan
    return feats, usable


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def _quality(usable):
    return "good" if len(usable) == 3 else "fair" if len(usable) == 2 else "insufficient"


def _dominant(comp):
    order = sorted(comp, key=comp.get, reverse=True)
    a, b = order[0], order[1]
    if comp[a] - comp[b] < 8:                    # within 8 points: dual-dosha
        return f"{a.capitalize()}-{b.capitalize()}"
    return a.capitalize()


def _ramp(x, lo, hi):
    """0 below lo, 1 above hi, linear between."""
    return float(np.clip((x - lo) / (hi - lo), 0.0, 1.0))


# ---------------------------------------------------------------- classical rules
RULE_WEIGHTS = {"Vega": 1.0, "Tala": 1.0, "Gati": 1.0, "Sthana": 1.5}


def classical_estimate(result):
    feats, usable = session_features(result)
    q = _quality(usable)
    if q == "insufficient":
        return DoshaResult({d: np.nan for d in DOSHAS}, "N/A", "classical rules (unvalidated)", q,
                           [], usable, feats)
    ev = []

    hr = feats["hr_bpm"]
    if np.isfinite(hr):                                   # Vega: < 65 slow, 65-80 moderate, > 80 fast
        v, k = _ramp(hr, 72, 88), 1 - _ramp(hr, 58, 72)
        ev.append(("Vega", f"{hr:.0f} bpm", v, max(0.0, 1 - v - k), k, "fast = Vata, moderate = Pitta, slow = Kapha"))

    cv = feats["cvnn_pct"]
    if np.isfinite(cv):                                   # Tala: regular vs irregular
        v = _ramp(cv, 3.0, 8.0)
        ev.append(("Tala", f"CV {cv:.1f} %", v, (1 - v) * 0.4, (1 - v) * 0.6, "irregular = Vata, steady = Kapha/Pitta"))

    rt = feats["rise_time_ms"]
    if np.isfinite(rt):                                   # Gati: sharp vs slow upstroke
        p, k = 1 - _ramp(rt, 90, 130), _ramp(rt, 130, 190)
        ev.append(("Gati", f"rise {rt:.0f} ms", max(0.0, 1 - p - k) * 0.5, p, k + max(0.0, 1 - p - k) * 0.5,
                   "sharp upstroke = Pitta, slow broad wave = Kapha"))

    share = [feats[f"site_share_{d}"] for d in DOSHAS]
    if all(np.isfinite(share)):                           # Sthana: which finger feels it most
        s = np.array(share) - 1 / 3
        e = np.clip(0.5 + 3 * s, 0, 1)
        ev.append(("Sthana", "V/P/K site share " + "/".join(f"{100 * x:.0f}" for x in share), *e,
                   "strongest pulse at index = Vata, middle = Pitta, ring = Kapha"))

    tot = np.ones(3) * 0.5                                # mild prior towards an even split
    for rule, _, v, p, k, _ in ev:
        tot += RULE_WEIGHTS[rule] * np.array([v, p, k])
    comp = dict(zip(DOSHAS, 100 * tot / tot.sum()))
    return DoshaResult(comp, _dominant(comp), "classical rules (unvalidated)", q,
                       [(r, val, round(v, 2), round(p, 2), round(k, 2), n) for r, val, v, p, k, n in ev],
                       usable, feats)


# ---------------------------------------------------------------- learned model
class DoshaModel:
    """Ridge regression from session features to log(V/K), log(P/K)."""

    def __init__(self, feature_names=None, alpha=1.0):
        self.feature_names = list(feature_names or [])
        self.alpha = alpha
        self.mu = self.sd = self.W = self.b = None

    def _matrix(self, rows):
        X = np.array([[_f(r.get(k)) for k in self.feature_names] for r in rows], float)
        if self.mu is not None:
            X = np.where(np.isfinite(X), X, self.mu)        # missing -> training mean
            X = (X - self.mu) / self.sd
        return X

    def fit(self, rows, compositions):
        """rows: list of feature dicts; compositions: (n, 3) V/P/K in % or fractions."""
        if not self.feature_names:
            self.feature_names = sorted(k for k in rows[0] if np.isfinite(_f(rows[0].get(k))))
        X = self._matrix(rows)
        self.mu = np.nanmean(X, axis=0)
        self.mu = np.where(np.isfinite(self.mu), self.mu, 0.0)
        X = np.where(np.isfinite(X), X, self.mu)
        self.sd = X.std(axis=0)
        self.sd[self.sd == 0] = 1.0
        X = (X - self.mu) / self.sd
        C = np.clip(np.asarray(compositions, float), 1e-3, None)
        Y = np.log(C[:, :2] / C[:, 2:3])
        self.b = Y.mean(axis=0)
        A = X.T @ X + self.alpha * np.eye(X.shape[1])
        self.W = np.linalg.solve(A, X.T @ (Y - self.b))
        return self

    def predict(self, rows):
        Y = self._matrix(rows) @ self.W + self.b
        E = np.exp(np.column_stack([Y, np.zeros(len(Y))]))
        return 100 * E / E.sum(axis=1, keepdims=True)

    def estimate(self, result):
        feats, usable = session_features(result)
        q = _quality(usable)
        if q == "insufficient":
            return DoshaResult({d: np.nan for d in DOSHAS}, "N/A", "trained model", q, [], usable, feats)
        comp = dict(zip(DOSHAS, self.predict([feats])[0]))
        top = np.argsort(-np.abs(self.W).sum(axis=1))[:5]
        ev = [(self.feature_names[i], f"{_f(feats.get(self.feature_names[i])):.3g}", *[round(float(x), 2) for x in
              (self.W[i, 0], self.W[i, 1], 0.0)], "weight on log(V/K), log(P/K)") for i in top]
        return DoshaResult(comp, _dominant(comp), "trained model", q, ev, usable, feats)

    def save(self, path):
        with open(path, "w") as f:
            json.dump({"feature_names": self.feature_names, "alpha": self.alpha, "mu": self.mu.tolist(),
                       "sd": self.sd.tolist(), "W": self.W.tolist(), "b": self.b.tolist()}, f, indent=1)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            d = json.load(f)
        m = cls(d["feature_names"], d["alpha"])
        m.mu, m.sd, m.W, m.b = (np.array(d[k]) for k in ("mu", "sd", "W", "b"))
        return m


def estimate(result, model=None):
    """Trained model when one is given, otherwise the classical rules."""
    return model.estimate(result) if model is not None else classical_estimate(result)
