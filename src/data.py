"""Dataset indexing and patient-level splitting for NIH malaria cell images.

Patient IDs are encoded in filenames, e.g. ``C100P61ThinF_IMG_..._cell_162.png``
(infected patient) or ``C12NThinF_IMG_..._cell_111.png`` (healthy volunteer).
150 infected patients contribute both parasitized and uninfected cells;
50 healthy volunteers contribute uninfected cells only. Splitting must be by
patient, otherwise cells from the same slide/patient leak across splits.
"""
from __future__ import annotations

import os
import re
from collections import Counter, defaultdict

import numpy as np

CLASSES = ["Uninfected", "Parasitized"]  # label 0 / 1


def parse_patient_id(filename: str) -> str | None:
    m = re.match(r"^C(\d+)([AB])?P(\d+)", filename)
    if m:
        return f"C{m.group(1)}{m.group(2) or ''}P{m.group(3)}"
    m = re.match(r"^C(\d+)", filename)
    return f"C{m.group(1)}" if m else None


def index_dataset(root: str) -> list[dict]:
    """Return [{path, label, patient}] for every PNG under root/<Class>/."""
    records = []
    for label, cls in enumerate(CLASSES):
        folder = os.path.join(root, cls)
        for name in sorted(os.listdir(folder)):
            if not name.lower().endswith(".png"):
                continue
            patient = parse_patient_id(name)
            if patient is None:
                raise ValueError(f"Cannot parse patient ID from {name}")
            records.append(
                {"path": os.path.join(folder, name), "label": label, "patient": patient}
            )
    return records


def patient_split(records, seed=42, fractions=(0.70, 0.15, 0.15)):
    """Stratified-by-patient-type train/val/test split. No patient overlaps.

    Patients are stratified into infected (have parasitized cells) and
    healthy (uninfected only) so every split keeps both patient types.
    """
    by_patient = defaultdict(list)
    for r in records:
        by_patient[r["patient"]].append(r)
    infected = sorted(p for p, rs in by_patient.items() if any(r["label"] == 1 for r in rs))
    healthy = sorted(p for p, rs in by_patient.items() if all(r["label"] == 0 for r in rs))

    rng = np.random.default_rng(seed)
    splits = {"train": [], "val": [], "test": []}
    split_patients = {"train": [], "val": [], "test": []}
    for group in (infected, healthy):
        order = [group[i] for i in rng.permutation(len(group))]
        n = len(order)
        n_train = int(round(fractions[0] * n))
        n_val = int(round(fractions[1] * n))
        parts = {
            "train": order[:n_train],
            "val": order[n_train : n_train + n_val],
            "test": order[n_train + n_val :],
        }
        for name, patients in parts.items():
            split_patients[name].extend(patients)
            for p in patients:
                splits[name].extend(by_patient[p])

    # Hard guarantee: zero patient overlap between splits.
    sets = {k: set(v) for k, v in split_patients.items()}
    assert not (sets["train"] & sets["val"])
    assert not (sets["train"] & sets["test"])
    assert not (sets["val"] & sets["test"])
    return splits, split_patients


def random_split(records, seed=42, fractions=(0.70, 0.15, 0.15)):
    """Naive cell-level split (leaky) — only for the leakage comparison."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(records))
    n = len(records)
    n_train, n_val = int(fractions[0] * n), int(fractions[1] * n)
    return {
        "train": [records[i] for i in idx[:n_train]],
        "val": [records[i] for i in idx[n_train : n_train + n_val]],
        "test": [records[i] for i in idx[n_train + n_val :]],
    }


def summarise(records) -> dict:
    labels = Counter(r["label"] for r in records)
    return {
        "images": len(records),
        "patients": len({r["patient"] for r in records}),
        "uninfected": labels[0],
        "parasitized": labels[1],
    }
