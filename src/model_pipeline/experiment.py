"""Modelos candidatos e avaliação com validação temporal."""
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.config import FEATURES, SEED, TARGET, THRESHOLD


def candidates():
    log = lambda: FunctionTransformer(np.log1p, feature_names_out="one-to-one")
    return {
        "baseline_prior": DummyClassifier(strategy="prior"),
        "logreg": make_pipeline(log(), StandardScaler(),
                                LogisticRegression(class_weight="balanced", max_iter=2000)),
        "random_forest_d8": RandomForestClassifier(
            n_estimators=300, max_depth=8, min_samples_leaf=5,
            class_weight="balanced", n_jobs=-1, random_state=SEED),
        "random_forest_d16": RandomForestClassifier(
            n_estimators=300, max_depth=16, min_samples_leaf=3,
            class_weight="balanced", n_jobs=-1, random_state=SEED),
        "hist_gb_lr0.05": HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=300, max_depth=4,
            class_weight="balanced", random_state=SEED),
        "hist_gb_lr0.10": HistGradientBoostingClassifier(
            learning_rate=0.10, max_iter=150, max_depth=3,
            class_weight="balanced", random_state=SEED),
    }


def score(y, p, thr=THRESHOLD):
    yhat = (p >= thr).astype(int)
    two = len(np.unique(y)) > 1
    return {
        "roc_auc": float(roc_auc_score(y, p)) if two else float("nan"),
        "avg_precision": float(average_precision_score(y, p)) if two else float("nan"),
        "f1": float(f1_score(y, yhat, zero_division=0)),
        "precision": float(precision_score(y, yhat, zero_division=0)),
        "recall": float(recall_score(y, yhat, zero_division=0)),
    }


def temporal_cv(df, model_factory, cv_dates):
    """Janela expansiva: treina em cortes < d e testa no corte d."""
    rows = []
    for d in cv_dates:
        tr, te = df[df.split_date < d], df[df.split_date == d]
        m = model_factory()
        m.fit(tr[FEATURES], tr[TARGET])
        p = m.predict_proba(te[FEATURES])[:, 1]
        rows.append({"fold_test_date": d, **score(te[TARGET], p)})
    return pd.DataFrame(rows)


def run_experiments(df, n_folds=4):
    dates = sorted(df.split_date.unique())
    holdout = dates[-1]
    pool = dates[:-1]
    n_folds = max(1, min(n_folds, len(pool) - 2))
    cv_dates = pool[-n_folds:]

    results = []
    for name in candidates():
        folds = temporal_cv(df, lambda n=name: candidates()[n], cv_dates)
        mean = folds.drop(columns="fold_test_date").mean().to_dict()
        std = folds.drop(columns="fold_test_date").std().fillna(0).to_dict()
        results.append({"model": name, **{f"{k}_mean": v for k, v in mean.items()},
                        **{f"{k}_std": v for k, v in std.items()}})
        print(f"  {name:20s} AUC={mean['roc_auc']:.3f}  AP={mean['avg_precision']:.3f}  F1={mean['f1']:.3f}")
    res = pd.DataFrame(results).sort_values(["roc_auc_mean", "avg_precision_mean"], ascending=False)
    return res.reset_index(drop=True), holdout, cv_dates
