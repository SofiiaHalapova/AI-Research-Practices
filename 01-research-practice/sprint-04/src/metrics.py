"""Evaluation metrics (EER, macro-F1, ROC-AUC) and degradation helpers."""

from typing import Tuple


def compute_eer(y_true, spoof_scores) -> Tuple[float, float]:
    """Compute Equal Error Rate (%) and its decision threshold."""
    import numpy as np
    from sklearn.metrics import roc_curve

    fpr, tpr, thresholds = roc_curve(y_true, spoof_scores, pos_label=1)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    eer = float((fpr[idx] + fnr[idx]) / 2.0) * 100.0
    return eer, float(thresholds[idx])


def compute_macro_f1(y_true, spoof_scores, threshold: float) -> float:
    from sklearn.metrics import f1_score

    preds = [1 if s >= threshold else 0 for s in spoof_scores]
    return float(f1_score(y_true, preds, average="macro"))


def compute_roc_auc(y_true, spoof_scores) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y_true, spoof_scores))


def compute_degradation(eer_seen: float, eer_unseen: float, f1_seen: float, f1_unseen: float) -> dict:
    return {
        "delta_eer": eer_unseen - eer_seen,
        "delta_f1": f1_seen - f1_unseen,
    }
