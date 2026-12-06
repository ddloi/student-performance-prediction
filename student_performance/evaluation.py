"""Pure scientific evaluation helpers: baselines, confidence intervals, residuals, and warning metrics."""

from typing import Any, Optional

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy import stats as scipy_stats
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

from .config import RANDOM_STATE
from .features import BASE_FEATURES_REG


def validate_student_split_integrity(df: pd.DataFrame, id_col: str = "stud_id") -> bool:
    """Verify each row maps to a distinct student ID before row-wise splitting."""
    if id_col not in df.columns:
        raise ValueError(f"Missing student identifier column: {id_col}")
    if df[id_col].isna().any():
        raise ValueError(f"Student identifier column {id_col!r} contains null values.")
    if not df[id_col].is_unique:
        raise ValueError(
            f"Duplicate values found in {id_col!r}; use group-aware splitting by student."
        )
    return True


def compute_regression_metrics(y_true: ArrayLike, y_pred: ArrayLike) -> dict[str, float]:
    """Return standard regression evaluation metrics on aligned arrays."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    if y_t.shape != y_p.shape or y_t.ndim != 1 or y_t.size == 0:
        raise ValueError("y_true and y_pred must be non-empty 1D arrays of equal length.")
    return {
        "r2": float(r2_score(y_t, y_p)),
        "rmse": float(np.sqrt(mean_squared_error(y_t, y_p))),
        "mae": float(mean_absolute_error(y_t, y_p)),
        "mape_pct": float(mean_absolute_percentage_error(y_t, y_p) * 100.0),
    }


def bootstrap_regression_ci(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    *,
    n_boot: int = 1000,
    alpha: float = 0.05,
    random_state: int = RANDOM_STATE,
) -> dict[str, tuple[float, float]]:
    """Compute percentile bootstrap confidence intervals for R2, RMSE, and MAE."""
    if n_boot < 10:
        raise ValueError("n_boot must be at least 10.")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie strictly between 0 and 1.")

    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    if y_t.shape != y_p.shape or y_t.ndim != 1 or y_t.size < 2:
        raise ValueError("y_true and y_pred must be 1D arrays with at least 2 samples.")

    rng = np.random.default_rng(random_state)
    n = y_t.size
    r2_samples: list[float] = []
    rmse_samples: list[float] = []
    mae_samples: list[float] = []

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt_b = y_t[idx]
        yp_b = y_p[idx]
        if np.var(yt_b) > 0.0:
            r2_samples.append(float(r2_score(yt_b, yp_b)))
        rmse_samples.append(float(np.sqrt(mean_squared_error(yt_b, yp_b))))
        mae_samples.append(float(mean_absolute_error(yt_b, yp_b)))

    lo = 100.0 * (alpha / 2.0)
    hi = 100.0 * (1.0 - alpha / 2.0)

    def _bounds(values: list[float]) -> tuple[float, float]:
        if not values:
            return (0.0, 0.0)
        q_lo, q_hi = np.percentile(values, [lo, hi])
        return (float(q_lo), float(q_hi))

    return {
        "r2": _bounds(r2_samples),
        "rmse": _bounds(rmse_samples),
        "mae": _bounds(mae_samples),
    }


def analyze_residuals(y_true: ArrayLike, y_pred: ArrayLike) -> dict[str, float]:
    """Compute residual location, spread, normality, and fitted-value correlation."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    if y_t.shape != y_p.shape or y_t.ndim != 1 or y_t.size < 3:
        raise ValueError("y_true and y_pred must be 1D arrays with at least 3 samples.")

    residuals = y_t - y_p
    shapiro_stat, shapiro_p = scipy_stats.shapiro(residuals)
    if np.std(residuals) > 0.0 and np.std(y_p) > 0.0:
        pred_corr = float(np.corrcoef(y_p, residuals)[0, 1])
    else:
        pred_corr = 0.0

    return {
        "mean": float(np.mean(residuals)),
        "std": float(np.std(residuals)),
        "median": float(np.median(residuals)),
        "max_abs": float(np.max(np.abs(residuals))),
        "skewness": float(scipy_stats.skew(residuals)),
        "kurtosis": float(scipy_stats.kurtosis(residuals)),
        "shapiro_stat": float(shapiro_stat),
        "shapiro_p": float(shapiro_p),
        "pred_corr": pred_corr,
    }


def evaluate_regression_baselines(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: ArrayLike,
    y_test: ArrayLike,
) -> list[dict[str, Any]]:
    """Evaluate simple reference baselines on the exact same train/test split."""
    y_tr = np.asarray(y_train, dtype=np.float64)
    y_te = np.asarray(y_test, dtype=np.float64)
    rows: list[dict[str, Any]] = []

    mean_model = DummyRegressor(strategy="mean").fit(X_train, y_tr)
    rows.append({"Model": "Baseline: Mean GPA3", **compute_regression_metrics(y_te, mean_model.predict(X_test))})

    if "gpa2" in X_train.columns and "gpa2" in X_test.columns:
        rows.append({
            "Model": "Baseline: Direct GPA2 (y = gpa2)",
            **compute_regression_metrics(y_te, X_test["gpa2"].to_numpy(dtype=np.float64)),
        })
        lr_gpa2 = LinearRegression().fit(X_train[["gpa2"]], y_tr)
        rows.append({
            "Model": "Baseline: 1-Feature LR(gpa2)",
            **compute_regression_metrics(y_te, lr_gpa2.predict(X_test[["gpa2"]])),
        })

    if all(col in X_train.columns and col in X_test.columns for col in BASE_FEATURES_REG):
        lr_base = LinearRegression().fit(X_train[BASE_FEATURES_REG], y_tr)
        rows.append({
            "Model": "Baseline: 11-Base-Feature OLS",
            **compute_regression_metrics(y_te, lr_base.predict(X_test[BASE_FEATURES_REG])),
        })

    return rows


def evaluate_binary_warning(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    y_proba: Optional[ArrayLike] = None,
) -> dict[str, Any]:
    """Compute binary warning metrics with explicit Precision, Recall, and confusion matrix."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)
    if y_t.shape != y_p.shape or y_t.ndim != 1 or y_t.size == 0:
        raise ValueError("y_true and y_pred must be non-empty 1D integer arrays of equal length.")

    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y_t, y_p, labels=[0, 1]).ravel())
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    auc: Optional[float] = None
    if y_proba is not None and len(np.unique(y_t)) == 2:
        auc = float(roc_auc_score(y_t, np.asarray(y_proba, dtype=np.float64)))

    return {
        "accuracy": float(accuracy_score(y_t, y_p)),
        "precision": float(precision_score(y_t, y_p, zero_division=0)),
        "recall": float(recall_score(y_t, y_p, zero_division=0)),
        "specificity": specificity,
        "f1": float(f1_score(y_t, y_p, zero_division=0)),
        "auc_roc": auc,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }
