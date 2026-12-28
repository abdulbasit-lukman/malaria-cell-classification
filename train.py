#!/usr/bin/env python3
"""Train/evaluate malaria cell classifier with patient-level splits.

Usage:
    python train.py                 # full run (uses cached features if present)
    python train.py --smoke         # tiny subset, verifies the pipeline end-to-end
    python train.py --no-cache      # recompute MobileNetV2 features

Outputs: results/metrics.json, figures/*.svg
Raw images are NOT redistributed; download instructions are in README.md.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.data import index_dataset, patient_split, random_split, summarise
from src.evaluate import (
    compute_metrics,
    fig_confusion_matrix,
    fig_gradcam,
    fig_roc,
    fig_split_comparison,
)
from src.model import GradCAM, build_backbone, extract_features

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.path.join(ROOT, "data", "cell_images")
CACHE = os.path.join(ROOT, "data", "features_cache.npz")


def get_features(net, records, use_cache=True):
    """Features for all records (+ horizontally flipped copies), cached to disk."""
    if use_cache and os.path.exists(CACHE):
        z = np.load(CACHE)
        if len(z["paths"]) == len(records) and list(z["paths"]) == [r["path"] for r in records]:
            print("Using cached features:", CACHE)
            return z["feats"], z["feats_flip"]
    t0 = time.time()
    feats = extract_features(net, records)
    print(f"Extracted features for {len(records):,} images in {time.time()-t0:.0f}s")
    t0 = time.time()
    feats_flip = extract_features(net, records, flip=True)
    print(f"Extracted flipped features in {time.time()-t0:.0f}s")
    np.savez_compressed(
        CACHE, feats=feats, feats_flip=feats_flip,
        paths=np.array([r["path"] for r in records]),
    )
    return feats, feats_flip


def train_head(X_train, y_train):
    scaler = StandardScaler().fit(X_train)
    clf = LogisticRegression(C=1.0, max_iter=2000)
    clf.fit(scaler.transform(X_train), y_train)
    return scaler, clf


def predict(scaler, clf, X):
    return clf.predict_proba(scaler.transform(X))[:, 1]


def run(smoke=False, use_cache=True):
    records = index_dataset(DATA_ROOT)
    if smoke:
        # Deterministic small subset: first 600 records of each class.
        records = [r for r in records if r["label"] == 0][:600] + \
                  [r for r in records if r["label"] == 1][:600]
        use_cache = False
    index_of = {r["path"]: i for i, r in enumerate(records)}
    labels = np.array([r["label"] for r in records])

    splits, split_patients = patient_split(records)
    print("Dataset:", summarise(records))
    for name in ("train", "val", "test"):
        print(name, summarise(splits[name]))

    net = build_backbone()
    feats, feats_flip = get_features(net, records, use_cache=use_cache)

    def XY(split_records, augment=False):
        idx = [index_of[r["path"]] for r in split_records]
        X, y = feats[idx], labels[idx]
        if augment:  # horizontal-flip augmentation, training split only
            X = np.concatenate([X, feats_flip[idx]])
            y = np.concatenate([y, y])
        return X, y

    # --- Main model: patient-level split ---
    X_train, y_train = XY(splits["train"], augment=True)
    scaler, clf = train_head(X_train, y_train)
    results = {"dataset": summarise(records), "splits": {}}
    probs = {}
    for name in ("val", "test"):
        X, y = XY(splits[name])
        probs[name] = predict(scaler, clf, X)
        results["splits"][name] = {
            **summarise(splits[name]),
            "metrics": compute_metrics(y, probs[name]),
        }
        print(name, json.dumps(results["splits"][name]["metrics"], indent=1))
    results["splits"]["train"] = summarise(splits["train"])
    results["split_patients"] = {k: sorted(v) for k, v in split_patients.items()}

    # --- Leakage comparison: naive random cell-level split, same protocol ---
    r_splits = random_split(records)
    rX_train, ry_train = XY(r_splits["train"], augment=True)
    r_scaler, r_clf = train_head(rX_train, ry_train)
    rX_test, ry_test = XY(r_splits["test"])
    r_prob = predict(r_scaler, r_clf, rX_test)
    results["random_split_test"] = {
        **summarise(r_splits["test"]),
        "metrics": compute_metrics(ry_test, r_prob),
        "note": "Naive cell-level split: same patients in train and test (leakage). "
                "Shown only to quantify the leakage effect.",
    }
    print("random-split test", json.dumps(results["random_split_test"]["metrics"], indent=1))

    results["model"] = {
        "backbone": "MobileNetV2 (ImageNet-pretrained, frozen), 128x128 input",
        "head": "Logistic regression (C=1.0) on standardised 1280-d pooled features",
        "augmentation": "Horizontal flip (training split only, via flipped features)",
        "seed": 42,
        "smoke_run": smoke,
    }

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    out_json = os.path.join(ROOT, "results", "metrics_smoke.json" if smoke else "metrics.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print("Wrote", out_json)

    if smoke:
        return results

    # --- Figures ---
    test_y = labels[[index_of[r["path"]] for r in splits["test"]]]
    fig_confusion_matrix(results["splits"]["test"]["metrics"],
                         os.path.join(ROOT, "figures", "confusion_matrix.svg"),
                         "Test set (held-out patients)")
    fig_roc(test_y, probs["test"], results["splits"]["test"]["metrics"]["roc_auc"],
            os.path.join(ROOT, "figures", "roc_curve.svg"),
            "ROC — test set (held-out patients)")
    fig_split_comparison(results["splits"]["test"]["metrics"],
                         results["random_split_test"]["metrics"],
                         os.path.join(ROOT, "figures", "split_comparison.svg"))

    # --- Grad-CAM examples from held-out test patients ---
    # Fold the scaler into the head so Grad-CAM uses the exact evaluated classifier:
    # logit = w . ((f - mu)/sigma) + b  =  (w/sigma) . f + (b - sum(w*mu/sigma))
    w = clf.coef_[0] / scaler.scale_
    b = float(clf.intercept_[0] - np.sum(clf.coef_[0] * scaler.mean_ / scaler.scale_))
    cam = GradCAM(net, w, b)

    test_records = splits["test"]
    order = np.argsort(probs["test"])
    picks = []
    # Most confident correct parasitized, correct uninfected,
    # and the worst false negative / false positive if they exist.
    cand = {
        "Parasitized, correct": [i for i in order[::-1] if test_y[i] == 1][:1],
        "Uninfected, correct": [i for i in order if test_y[i] == 0][:1],
        "Parasitized, MISSED (FN)": [i for i in order if test_y[i] == 1][:1],
        "Uninfected, false alarm (FP)": [i for i in order[::-1] if test_y[i] == 0][:1],
    }
    examples = []
    for caption, idxs in cand.items():
        for i in idxs:
            prob, cam_map, img = cam(test_records[i]["path"])
            examples.append((img, cam_map, f"{caption}\np(parasitized)={prob:.2f}"))
            picks.append({"caption": caption, "file": os.path.basename(test_records[i]["path"]),
                          "patient": test_records[i]["patient"], "prob": float(prob)})
    fig_gradcam(examples, os.path.join(ROOT, "figures", "gradcam_examples.svg"))
    results["gradcam_examples"] = picks
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print("Figures written to figures/")
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="tiny subset pipeline check")
    ap.add_argument("--no-cache", action="store_true", help="recompute features")
    args = ap.parse_args()
    run(smoke=args.smoke, use_cache=not args.no_cache)
