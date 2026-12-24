"""Phase 2 helpers: data access, the full set of test metrics and grouped cross-validation for the from-scratch models."""
import numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from .config import MEL
from .pipeline import handcrafted_data
from .tuning import build

N_IMAGE = 28       # the first 28 columns of the feature table are image features, then age, sex and location


def phase2_data(cfg):
    """Scaled 47-feature table with the same 80/20 lesion-level split as Phase 1."""
    d = handcrafted_data(cfg); X, y, tr, g = d["Xs"].astype(np.float32), d["y"], d["is_train"], d["groups"]
    return dict(Xtr=X[tr], ytr=y[tr], gtr=g[tr], Xte=X[~tr], yte=y[~tr], gte=g[~tr], names=d["names"],
                meta_cols=[i for i, n in enumerate(d["names"]) if n.startswith(("sex_", "localization_"))])


def one_image_per_lesion(groups):
    """Row index of the first image of every lesion, so repeated photos do not form clusters of their own."""
    return np.sort(np.unique(groups, return_index=True)[1])


def macro_auc(y, S):
    """One-vs-rest ROC-AUC averaged over the classes. Works with any score, not only probabilities."""
    return float(np.mean([roc_auc_score(y == k, S[:, k]) for k in range(S.shape[1]) if 0 < (y == k).sum() < len(y)]))


def full_metrics(y, S):
    p = S.argmax(1); a = accuracy_score(y, p)
    return {"Accuracy": a, "Error rate": 1 - a, "Precision (macro)": precision_score(y, p, average="macro", zero_division=0),
            "Recall (macro)": recall_score(y, p, average="macro", zero_division=0), "Test F1": f1_score(y, p, average="macro"),
            "ROC-AUC (OvR)": macro_auc(y, S), "Melanoma recall": float((p[y == MEL] == MEL).mean())}


def grouped_cv(name, params, X, y, groups, meta_cols, folds=5, seed=42):
    """Lesion-grouped stratified CV with the same folds as Phase 1 (5 folds, seed 42)."""
    acc, f1 = [], []
    for tr, va in StratifiedGroupKFold(folds, shuffle=True, random_state=seed).split(X, y, groups):
        p = build(name, params, meta_cols).fit(X[tr], y[tr]).predict(X[va]); acc.append(accuracy_score(y[va], p)); f1.append(f1_score(y[va], p, average="macro"))
    return {"CV acc": np.mean(acc), "CV acc std": np.std(acc), "CV F1": np.mean(f1), "CV F1 std": np.std(f1)}


def lesion_bootstrap(y, preds, groups, reference, n=2000, seed=0):
    """95% ranges of the test macro-F1 when whole LESIONS are drawn again with replacement, and of the lead of `reference` over every other model."""
    lesion = np.unique(groups, return_inverse=True)[1]; k = lesion.max() + 1; r = np.random.default_rng(seed); draws = {m: [] for m in preds}

    def macro_f1(p, w):
        C = np.bincount(y * 7 + p, weights=w, minlength=49).reshape(7, 7); return np.mean(2 * np.diag(C) / np.maximum(C.sum(0) + C.sum(1), 1e-9))

    for _ in range(n):
        w = np.bincount(r.integers(k, size=k), minlength=k)[lesion].astype(float)
        for m, p in preds.items(): draws[m].append(macro_f1(p, w))
    draws = {m: np.array(v) for m, v in draws.items()}; rows = []
    for m, p in preds.items():
        lead = draws[reference] - draws[m]; q = np.percentile(draws[m], [2.5, 97.5]); ql = np.percentile(lead, [2.5, 97.5])
        row = {"Model": m, "Test F1": macro_f1(p, np.ones(len(y))), "Low": q[0], "High": q[1]}
        if m != reference: row.update({"Lead of " + reference: macro_f1(preds[reference], np.ones(len(y))) - row["Test F1"], "Lead low": ql[0], "Lead high": ql[1], "Reference better %": 100 * float((lead > 0).mean())})
        rows.append(row)
    return pd.DataFrame(rows)


def verdict(train, cv, test):
    """Plain rule used in the report: a big train-test gap is overfitting; a small gap with a low train score is underfitting."""
    gap = train - test
    if gap > 0.15: return "overfits"
    if train < 0.55: return "underfits"
    return "balanced"
