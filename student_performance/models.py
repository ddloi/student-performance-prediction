"""Self-implemented estimators used by runtime and saved model caches."""

from typing import Literal, Optional

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _validate_xy(X: ArrayLike, y: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Validate 2D feature matrix and 1D finite target array."""
    features = np.asarray(X, dtype=np.float64)
    targets = np.asarray(y, dtype=np.float64)
    if features.ndim != 2:
        raise ValueError(f"X must be 2-dimensional, got {features.ndim}D.")
    if targets.ndim != 1:
        raise ValueError(f"y must be 1-dimensional, got {targets.ndim}D.")
    if features.shape[0] == 0 or features.shape[1] == 0:
        raise ValueError("X must have at least one sample and one feature.")
    if features.shape[0] != targets.shape[0]:
        raise ValueError(
            f"Sample count mismatch: X has {features.shape[0]} rows, y has {targets.shape[0]}."
        )
    if not np.isfinite(features).all():
        raise ValueError("X contains non-finite values (NaN or Inf).")
    if not np.isfinite(targets).all():
        raise ValueError("y contains non-finite values (NaN or Inf).")
    return features, targets


class LinearRegressionScratch:
    """Mô hình Hồi quy Tuyến tính tự cài đặt bằng Gradient Descent."""

    def __init__(
        self,
        learning_rate: float = 0.01,
        n_iterations: int = 5000,
        *,
        verbose: bool = False,
    ) -> None:
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")
        if n_iterations < 1:
            raise ValueError("n_iterations must be at least 1.")
        self.lr: float = learning_rate
        self.n_iter: int = n_iterations
        self.verbose: bool = verbose
        self.weights: Optional[NDArray[np.float64]] = None
        self.bias: Optional[float] = None
        self.loss_history: list[float] = []

    def fit(self, X: ArrayLike, y: ArrayLike) -> "LinearRegressionScratch":
        features, targets = _validate_xy(X, y)
        self.weights = np.zeros(features.shape[1], dtype=np.float64)
        self.bias = 0.0
        self.loss_history = []

        for iteration in range(self.n_iter):
            self._update_weights(features, targets)
            if getattr(self, "verbose", False) and (iteration + 1) % max(1, self.n_iter // 10) == 0:
                print(f"  Iteration {iteration+1}/{self.n_iter} | Loss: {self.loss_history[-1]:.6f}")
        return self

    def _update_weights(self, X: NDArray[np.float64], y: NDArray[np.float64]) -> None:
        assert self.weights is not None and self.bias is not None
        sample_count = X.shape[0]
        error = self.predict(X) - y
        self.loss_history.append(float(np.mean(error ** 2) / 2))
        weight_gradient = (1 / sample_count) * (X.T @ error)
        bias_gradient = float((1 / sample_count) * np.sum(error))
        self.weights -= self.lr * weight_gradient
        self.bias -= self.lr * bias_gradient

    def predict(self, X: ArrayLike) -> NDArray[np.float64]:
        if self.weights is None or self.bias is None:
            raise RuntimeError("Model must be fitted before calling predict().")
        features = np.asarray(X, dtype=np.float64)
        if features.ndim != 2:
            raise ValueError(f"X must be 2-dimensional, got {features.ndim}D.")
        if features.shape[1] != self.weights.shape[0]:
            raise ValueError(
                f"Expected {self.weights.shape[0]} features, got {features.shape[1]}."
            )
        if not np.isfinite(features).all():
            raise ValueError("X contains non-finite values (NaN or Inf).")
        return features @ self.weights + self.bias

    def score(self, X: ArrayLike, y: ArrayLike) -> float:
        targets = np.asarray(y, dtype=np.float64)
        predictions = self.predict(X)
        if targets.ndim != 1 or targets.shape[0] != predictions.shape[0]:
            raise ValueError("y must be 1D and match the number of rows in X.")
        residual_sum = float(np.sum((targets - predictions) ** 2))
        total_sum = float(np.sum((targets - np.mean(targets)) ** 2))
        if total_sum == 0.0:
            return 1.0 if np.isclose(residual_sum, 0.0) else 0.0
        return float(1.0 - residual_sum / total_sum)


class LinearRegressionManual(LinearRegressionScratch):
    """Compare GD with the historical pseudoinverse implementation of OLS."""

    def __init__(
        self,
        method: Literal["gd", "normal_equation"] = "gd",
        learning_rate: float = 0.01,
        n_iterations: int = 5000,
        verbose: bool = False,
    ) -> None:
        super().__init__(learning_rate, n_iterations, verbose=verbose)
        self.method = method

    def fit(self, X: ArrayLike, y: ArrayLike) -> "LinearRegressionManual":
        if self.method == "gd":
            super().fit(X, y)
            return self
        if self.method != "normal_equation":
            raise ValueError("Method must be 'gd' or 'normal_equation'")
        features, targets = _validate_xy(X, y)
        design = np.c_[np.ones((features.shape[0], 1)), features]
        parameters = np.linalg.pinv(design.T @ design) @ design.T @ targets
        self.bias = float(parameters[0])
        self.weights = parameters[1:]
        self.loss_history = []
        return self


