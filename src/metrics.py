"""Model validation measures used in credit risk."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss


def gini(y, p):
    """Gini = 2 * AUC - 1. Banks usually quote this rather than AUC."""
    return 2 * roc_auc_score(y, p) - 1


def ks(y, p):
    """Kolmogorov-Smirnov: the biggest gap between the cumulative score
    distributions of defaulters and non-defaulters."""
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def summary(y, p):
    return {"AUC": roc_auc_score(y, p), "Gini": gini(y, p), "KS": ks(y, p),
            "Brier": brier_score_loss(y, p)}


def calibration_table(y, p, n=10):
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    d["bucket"] = pd.qcut(d["p"], n, labels=False, duplicates="drop")
    return d.groupby("bucket").agg(predicted=("p", "mean"), actual=("y", "mean"),
                                   loans=("y", "size"))


def psi(expected, actual, bins=10):
    """Population stability index between two score distributions.
    Under 0.1 means the population hasn't shifted in a way that matters."""
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))
