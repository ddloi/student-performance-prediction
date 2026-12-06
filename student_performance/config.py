"""Shared domain bounds, model hyperparameters, and business thresholds."""

from typing import Final

# Data split & reproducibility
RANDOM_STATE: Final[int] = 42
TEST_SIZE: Final[float] = 0.3
CV_N_SPLITS: Final[int] = 5

# Domain input bounds
GPA_MIN: Final[float] = 0.0
GPA_MAX: Final[float] = 4.0
CREDITS_MIN: Final[float] = 0.0
CREDITS_MAX: Final[float] = 30.0
STUDY_HOURS_MIN: Final[float] = 0.0
STUDY_HOURS_MAX: Final[float] = 60.0
ACTIVITIES_MIN: Final[float] = 0.0
ACTIVITIES_MAX: Final[float] = 20.0
DRL_MIN: Final[float] = 0.0
DRL_MAX: Final[float] = 100.0

DEFAULT_THIRD_SEMESTER_CREDITS: Final[float] = 15.0
DEFAULT_API_THIRD_SEMESTER_CREDITS: Final[float] = 16.0
DEFAULT_SECOND_SEMESTER_CREDITS_FOR_RISK: Final[float] = 16.0
DEFAULT_PORT: Final[int] = 8000

# Runtime model hyperparameters (MLModelManager)
SCRATCH_LEARNING_RATE: Final[float] = 0.01
SCRATCH_N_ITERATIONS: Final[int] = 5000
RIDGE_ALPHA: Final[float] = 0.01
LASSO_ALPHA: Final[float] = 0.001
LASSO_MAX_ITER: Final[int] = 5000
RF_REG_ESTIMATORS: Final[int] = 150
RF_REG_MAX_DEPTH: Final[int] = 6
GB_CLF_ESTIMATORS: Final[int] = 100
GB_CLF_MAX_DEPTH: Final[int] = 3
RF_CLF_ESTIMATORS: Final[int] = 200
RF_CLF_MAX_DEPTH: Final[int] = 7
RARE_RANK_MIN_COUNT: Final[int] = 5
RANK_MERGE_MAP: Final[dict[str, str]] = {"Yếu": "Trung bình", "Trung bình": "Khá"}

# Supported regression selector options in the web API/engine
MODEL_SCRATCH_GD: Final[str] = "Linear Regression (Scratch GD)"
MODEL_SKLEARN_OLS: Final[str] = "Linear Regression (sklearn)"
MODEL_RIDGE: Final[str] = "Ridge Regression"
MODEL_RANDOM_FOREST: Final[str] = "Random Forest"

SUPPORTED_MODEL_NAMES: Final[tuple[str, ...]] = (
    MODEL_SCRATCH_GD,
    MODEL_SKLEARN_OLS,
    MODEL_RIDGE,
    MODEL_RANDOM_FOREST,
)

# Academic & discipline ranking thresholds (MOET rules)
ACADEMIC_RANK_THRESHOLDS: Final[tuple[tuple[float, str], ...]] = (
    (3.6, "Xuất sắc"),
    (3.2, "Giỏi"),
    (2.5, "Khá"),
    (2.0, "Trung bình"),
)
DRL_RANK_THRESHOLDS: Final[tuple[tuple[float, str], ...]] = (
    (90.0, "Xuất sắc"),
    (80.0, "Tốt"),
    (65.0, "Khá"),
    (50.0, "Trung bình"),
)

# Demo heuristic warning thresholds
HIGH_RISK_AVG_GPA_MAX: Final[float] = 2.00
HIGH_RISK_PRED_GPA_MAX: Final[float] = 1.80
HIGH_RISK_MIN_SCORE_PCT: Final[float] = 78.5
WATCH_RISK_AVG_GPA_MAX: Final[float] = 2.50
WATCH_RISK_GPA_TREND_MAX: Final[float] = -0.80
WATCH_RISK_MIN_CREDITS_K2: Final[float] = 12.0
WATCH_RISK_PRED_GPA_MAX: Final[float] = 2.00
WATCH_RISK_MIN_SCORE_PCT: Final[float] = 42.0
SAFE_HIGH_GPA_THRESHOLD: Final[float] = 3.2
SAFE_HIGH_GPA_MAX_SCORE_PCT: Final[float] = 2.5
SAFE_DEFAULT_MAX_SCORE_PCT: Final[float] = 5.5

# Equation preview & API query defaults
EQUATION_PREVIEW_TOP_FEATURES: Final[int] = 8
ALLOWED_TEST_SAMPLE_FILTERS: Final[frozenset[str]] = frozenset({"all", "đúng", "lệch"})
