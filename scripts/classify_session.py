"""
Whole chain for one person: (record) -> clean beats -> features -> tridosha estimate.

    python scripts/classify_session.py data/sessions/S01_rest_*.csv
    python scripts/classify_session.py --record 120 --subject S01     # record first, then classify

Uses models/dosha_model.json when it exists (scripts/train_dosha_model.py makes it),
otherwise the classical rules in pulse_core/dosha.py, which are NOT validated.
Writes results/<session>_dosha.json next to the printed report.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [ROOT, HERE]
from pulse_core import load_session, run_pipeline  # noqa: E402
from pulse_core.dosha import DOSHAS, DoshaModel, estimate  # noqa: E402
from pulse_core.live import fsr_status  # noqa: E402

DEFAULT_MODEL = os.path.join(ROOT, "models", "dosha_model.json")


def classify_file(path, model=None, quiet=False, use_fsr=True, skip=0.0):
    s = load_session(path)
    if skip:
        s = s.slice(skip, s.duration_s)
    if s.fsr is not None and (not use_fsr or any(x != "ok" for x in fsr_status(s.fsr))):
        s.fsr = None  # missing or stuck force sensors would only distort the result
    res = run_pipeline(s)
    out = estimate(res, model)
    name = os.path.splitext(os.path.basename(path))[0]
    if not quiet:
        print(report(name, s, res, out))
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", f"{name}_dosha.json"), "w") as f:
        json.dump({"session": name, "duration_s": s.duration_s, **out.to_dict()}, f, indent=1, default=float)
    return out


def report(name, s, res, out):
    L = [f"\n=== {name}  ({s.duration_s:.0f} s @ {s.fs:.0f} Hz)", "",
         "1. Recording"]
    for c, ch in enumerate(res.channels):
        ir = np.median(s.ir[c])
        force = np.median(s.fsr[c]) if s.fsr is not None else np.nan
        L.append(f"   {ch.name:6s} IR level {ir:8.0f}{'  <- NO SKIN CONTACT' if ir < 5000 else ''}"
                 + (f"   FSR {force:6.0f}" if s.fsr is not None else "   FSR not used"))
    L += ["", "2. Beat cleaning",
          f"   heart-rate track: median {np.median(res.hr_track.hr_bpm):.1f} bpm, confidence {np.median(res.hr_track.confidence):.2f}"]
    for ch in res.channels:
        n = len(ch.table.get("accepted", []))
        L.append(f"   {ch.name:6s} {n:4d} beats, {100 * ch.acceptance:3.0f}% kept"
                 + ("   (used)" if ch.name in out.usable_sites else "   (not used: too few clean beats)"))
        if ch.name in out.usable_sites and not ch.features.get("shape_ok", True):
            L.append(f"          shape distorted ({ch.features.get('shape_issue')}): its rise time / notch are"
                     f" left out. Usually too much strap pressure here - loosen it a little.")
    f = out.features
    L += ["", "3. Pulse features (usable sites)",
          f"   heart rate {f.get('hr_bpm', np.nan):.1f} bpm, rhythm CV {f.get('cvnn_pct', np.nan):.1f} %, "
          f"rise time {f.get('rise_time_ms', np.nan):.0f} ms, notch height {f.get('notch_rel_height', np.nan):.2f}"]
    L += ["", f"4. Tridosha estimate  [{out.method}, signal quality: {out.quality}]"]
    if out.quality == "insufficient":
        L.append("   No estimate: fewer than two sites gave enough clean beats. Re-record with the band on and still.")
        return "\n".join(L)
    for d in DOSHAS:
        p = out.composition[d]
        L.append(f"   {d.capitalize():6s} {p:5.1f} %  " + "#" * int(round(p / 2.5)))
    L.append(f"   dominant: {out.dominant}")
    if out.evidence:
        L.append("   why:")
        for rule, val, v, p, k, note in out.evidence:
            L.append(f"     {rule:<26s} {val:<28s} V {v:5.2f}  P {p:5.2f}  K {k:5.2f}   ({note})")
    if s.fsr is None:
        L.append("   Sthana (strongest finger) left out: it needs three working force sensors.")
    if out.method.startswith("classical"):
        L.append("   NOTE: rule-based and unvalidated - no dosha labels exist yet. Not a diagnosis.")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--record", type=float, default=0, help="record this many seconds first")
    ap.add_argument("--subject", default="anon")
    ap.add_argument("--port")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="trained model; ignored if the file is missing")
    ap.add_argument("--rules", action="store_true", help="use the classical rules even if a model exists")
    ap.add_argument("--no-fsr", action="store_true", help="ignore the force sensors (missing or not working)")
    ap.add_argument("--skip", type=float, default=0, help="ignore this many seconds at the start")
    a = ap.parse_args()

    files = list(a.files)
    if a.record:
        from record_session import record
        p = record(a.port, a.subject, "rest", a.record, monitor=True)
        if p:
            files.append(p)
    if not files:
        ap.error("give a session CSV or --record SECONDS")
    model = None if a.rules or not os.path.exists(a.model) else DoshaModel.load(a.model)
    for p in files:
        classify_file(p, model, use_fsr=not a.no_fsr, skip=a.skip)


if __name__ == "__main__":
    main()
