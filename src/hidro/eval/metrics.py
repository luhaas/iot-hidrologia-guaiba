from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_fscore_support


def point_metrics(y_true: np.ndarray, score: np.ndarray, thr: float) -> dict:
    pred = score > thr
    p, r, f, _ = precision_recall_fscore_support(y_true, pred, average="binary", zero_division=0)
    neg = ~y_true
    return {
        "precision": p, "recall": r, "f1": f,
        "pr_auc": average_precision_score(y_true, score) if y_true.any() else np.nan,
        "fpr": float(pred[neg].mean()) if neg.any() else np.nan,
    }


def event_recall(events, flagged: np.ndarray, tipo: str) -> float:
    ev = [e for e in events if e.tipo == tipo]
    if not ev:
        return np.nan
    return float(np.mean([flagged[e.inicio: e.fim].any() for e in ev]))
