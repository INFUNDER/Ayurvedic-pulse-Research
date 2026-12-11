"""
Train the tridosha model from labelled sessions and score it honestly.

    python scripts/train_dosha_model.py data/dosha_labels.csv

labels CSV (one row per session; see data/dosha_labels_template.csv):
    file,subject,vata,pitta,kapha,source
    data/sessions/S01_rest_20261211_160003.csv,S01,45,35,20,CCRAS
vata/pitta/kapha are the reference split (any scale, normalised to 100 %),
e.g. from the CCRAS Prakriti Assessment Scale or a vaidya's assessment.

Scoring is leave-one-SUBJECT-out: all of a person's sessions are held out together,
so the model never sees the person it is tested on. It is compared with the trivial
baseline "predict the average split"; a model that cannot beat it has learned nothing.
Saves models/dosha_model.json (fitted on everyone) and results/dosha_model_cv.csv.
"""
import argparse
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from pulse_core import load_session, run_pipeline  # noqa: E402
from pulse_core.dosha import DOSHAS, DoshaModel, session_features  # noqa: E402

MIN_SUBJECTS = 5


def load_rows(labels_path):
    rows, feats, comps, subjects = [], [], [], []
    for r in csv.DictReader(open(labels_path)):
        path = r["file"] if os.path.isabs(r["file"]) else os.path.join(ROOT, r["file"])
        res = run_pipeline(load_session(path))
        f, usable = session_features(res)
        if len(usable) < 2:
            print(f"skip {r['file']}: fewer than two usable sites")
            continue
        c = np.array([float(r[d]) for d in DOSHAS])
        rows.append(r)
        feats.append(f)
        comps.append(100 * c / c.sum())
        subjects.append(r["subject"])
    return rows, feats, np.array(comps), np.array(subjects)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("labels")
    ap.add_argument("--alpha", type=float, default=3.0, help="ridge strength; higher = simpler model")
    ap.add_argument("--out", default=os.path.join(ROOT, "models", "dosha_model.json"))
    a = ap.parse_args()

    rows, feats, comps, subjects = load_rows(a.labels)
    people = np.unique(subjects)
    print(f"{len(rows)} usable sessions from {len(people)} people")
    if len(people) < MIN_SUBJECTS:
        sys.exit(f"Need at least {MIN_SUBJECTS} people with labels to train and test anything; have {len(people)}.")

    names = sorted({k for f in feats for k, v in f.items()
                    if isinstance(v, float) and np.isfinite(v) and not k.endswith("_acceptance")})
    pred = np.zeros_like(comps)
    base = np.zeros_like(comps)
    for p in people:
        test = subjects == p
        m = DoshaModel(names, a.alpha).fit([f for f, t in zip(feats, test) if not t], comps[~test])
        pred[test] = m.predict([f for f, t in zip(feats, test) if t])
        base[test] = comps[~test].mean(axis=0)

    def score(P):
        mae = np.abs(P - comps).mean(axis=0)
        dom = (P.argmax(1) == comps.argmax(1)).mean()
        return mae, dom
    (mae, dom), (bmae, bdom) = score(pred), score(base)
    print("\nleave-one-subject-out            V MAE   P MAE   K MAE   dominant correct")
    print(f"  model                          {mae[0]:5.1f}   {mae[1]:5.1f}   {mae[2]:5.1f}   {100 * dom:5.1f} %")
    print(f"  baseline (average split)       {bmae[0]:5.1f}   {bmae[1]:5.1f}   {bmae[2]:5.1f}   {100 * bdom:5.1f} %")
    if mae.mean() >= bmae.mean():
        print("  -> the model does NOT beat the baseline; do not use it yet.")

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    DoshaModel(names, a.alpha).fit(feats, comps).save(a.out)
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "dosha_model_cv.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "subject"] + [f"true_{d}" for d in DOSHAS] + [f"pred_{d}" for d in DOSHAS])
        for r, c, p in zip(rows, comps, pred):
            w.writerow([r["file"], r["subject"], *np.round(c, 1), *np.round(p, 1)])
    print(f"\nsaved {a.out} and results/dosha_model_cv.csv")


if __name__ == "__main__":
    main()
