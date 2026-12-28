"""Metrics and SVG figures."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_metrics(y_true, y_prob, threshold=0.5) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall_sensitivity": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def fig_confusion_matrix(metrics, path, title):
    cm = metrics["confusion_matrix"]
    mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.imshow(mat, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{mat[i, j]:,}", ha="center", va="center",
                    color="white" if mat[i, j] > mat.max() / 2 else "black", fontsize=13)
    ax.set_xticks([0, 1], ["Pred. uninfected", "Pred. parasitized"])
    ax.set_yticks([0, 1], ["True uninfected", "True parasitized"])
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, format="svg")
    plt.close(fig)


def fig_roc(y_true, y_prob, auc, path, title):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.plot(fpr, tpr, label=f"ROC (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (sensitivity)")
    ax.set_title(title, fontsize=10)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, format="svg")
    plt.close(fig)


def fig_split_comparison(patient_metrics, random_metrics, path):
    labels = ["Accuracy", "Sensitivity", "Specificity", "F1", "ROC-AUC"]
    keys = ["accuracy", "recall_sensitivity", "specificity", "f1", "roc_auc"]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.bar(x - 0.2, [patient_metrics[k] for k in keys], 0.4, label="Patient-level split (honest)")
    ax.bar(x + 0.2, [random_metrics[k] for k in keys], 0.4, label="Random cell split (leaky)")
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylim(0.8, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("Leakage effect: random vs patient-level split (test set)", fontsize=10)
    ax.legend(fontsize=8)
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.3f", fontsize=7, padding=1)
    fig.tight_layout()
    fig.savefig(path, format="svg")
    plt.close(fig)


def fig_gradcam(examples, path):
    """examples: list of (PIL image, cam array, caption)."""
    n = len(examples)
    fig, axes = plt.subplots(2, n, figsize=(2.2 * n, 4.6))
    for j, (img, cam, caption) in enumerate(examples):
        axes[0, j].imshow(img)
        axes[0, j].set_title(caption, fontsize=7.5)
        axes[0, j].axis("off")
        axes[1, j].imshow(img)
        axes[1, j].imshow(cam, cmap="jet", alpha=0.45, vmin=0, vmax=1)
        axes[1, j].axis("off")
    axes[0, 0].set_ylabel("Cell", fontsize=9)
    axes[1, 0].set_ylabel("Grad-CAM", fontsize=9)
    fig.suptitle("Grad-CAM saliency (held-out patients)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, format="svg")
    plt.close(fig)
