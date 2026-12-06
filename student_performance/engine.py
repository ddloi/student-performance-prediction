"""Model cache loading, training and inference.

Importing this module does not load or train a model. API dependencies use
get_engine() to initialize once per process, on demand.
"""

from collections.abc import Mapping
from threading import Lock
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .config import (
    ACADEMIC_RANK_THRESHOLDS,
    DEFAULT_SECOND_SEMESTER_CREDITS_FOR_RISK,
    DRL_RANK_THRESHOLDS,
    EQUATION_PREVIEW_TOP_FEATURES,
    GB_CLF_ESTIMATORS,
    GB_CLF_MAX_DEPTH,
    GPA_MAX,
    GPA_MIN,
    HIGH_RISK_AVG_GPA_MAX,
    HIGH_RISK_MIN_SCORE_PCT,
    HIGH_RISK_PRED_GPA_MAX,
    LASSO_ALPHA,
    LASSO_MAX_ITER,
    MODEL_RANDOM_FOREST,
    MODEL_RIDGE,
    MODEL_SCRATCH_GD,
    MODEL_SKLEARN_OLS,
    RANDOM_STATE,
    RANK_MERGE_MAP,
    RARE_RANK_MIN_COUNT,
    RF_CLF_ESTIMATORS,
    RF_CLF_MAX_DEPTH,
    RF_REG_ESTIMATORS,
    RF_REG_MAX_DEPTH,
    RIDGE_ALPHA,
    SAFE_DEFAULT_MAX_SCORE_PCT,
    SAFE_HIGH_GPA_MAX_SCORE_PCT,
    SAFE_HIGH_GPA_THRESHOLD,
    SCRATCH_LEARNING_RATE,
    SCRATCH_N_ITERATIONS,
    SUPPORTED_MODEL_NAMES,
    TEST_SIZE,
    WATCH_RISK_AVG_GPA_MAX,
    WATCH_RISK_GPA_TREND_MAX,
    WATCH_RISK_MIN_CREDITS_K2,
    WATCH_RISK_MIN_SCORE_PCT,
    WATCH_RISK_PRED_GPA_MAX,
)
from .features import (
    FEATURE_ORDER_REG,
    build_classification_features,
    build_regression_features,
    engineer_features_dict,
)
from .models import LinearRegressionScratch
from .paths import DATASET_PATH, MODEL_CACHE_PATH


def _classify_by_thresholds(value: float, thresholds: tuple[tuple[float, str], ...], default: str = "Yếu") -> str:
    for cutoff, label in thresholds:
        if value >= cutoff:
            return label
    return default


class MLModelManager:
    """Quản lý các mô hình đã huấn luyện và phục vụ suy luận."""

    def __init__(self, *, retrain: bool = False) -> None:
        self.scaler_reg = StandardScaler()
        self.scaler_clf_leave = StandardScaler()
        self.scaler_clf_rank = StandardScaler()

        self.lr_scratch: Optional[LinearRegressionScratch] = None
        self.lr_sklearn: Optional[LinearRegression] = None
        self.ridge_model: Optional[Ridge] = None
        self.lasso_model: Optional[Lasso] = None
        self.rf_reg_model: Optional[RandomForestRegressor] = None

        self.clf_leave_model: Optional[GradientBoostingClassifier] = None
        self.clf_rank_model: Optional[RandomForestClassifier] = None

        self.is_trained: bool = False
        if retrain:
            self.train_all()
        else:
            self._init_or_load()

    def _init_or_load(self) -> None:
        if MODEL_CACHE_PATH.exists():
            try:
                cached = joblib.load(MODEL_CACHE_PATH)
                self.scaler_reg = cached["scaler_reg"]
                self.scaler_clf_leave = cached["scaler_clf_leave"]
                self.scaler_clf_rank = cached["scaler_clf_rank"]
                self.lr_scratch = cached["lr_scratch"]
                self.lr_sklearn = cached["lr_sklearn"]
                self.ridge_model = cached["ridge_model"]
                self.lasso_model = cached["lasso_model"]
                self.rf_reg_model = cached["rf_reg_model"]
                self.clf_leave_model = cached["clf_leave_model"]
                self.clf_rank_model = cached["clf_rank_model"]
                self.is_trained = True
                print("[Engine] Loaded models from cache:", MODEL_CACHE_PATH)
                return
            except Exception as e:
                print(f"[Engine] Cache load failed ({e}), retraining...")

        self.train_all()

    def train_all(self) -> None:
        print("[Engine] Training models from dataset...")
        data = pd.read_csv(DATASET_PATH)
        self._train_regression_models(data)
        classification_features = build_classification_features(data)
        self._train_leave_model(data, classification_features)
        self._train_rank_model(data, classification_features)
        self.is_trained = True
        self._save_cache()

    def _train_regression_models(self, df: pd.DataFrame) -> None:
        df_active = df[df["status_K3"] == "Active"].copy()
        X_reg = build_regression_features(df_active)
        y_reg = df_active["gpa3"].values

        X_train_r, _, y_train_r, _ = train_test_split(
            X_reg, y_reg, test_size=TEST_SIZE, random_state=RANDOM_STATE
        )
        X_train_scaled = self.scaler_reg.fit_transform(X_train_r)

        # Mô hình 1: Linear Regression Scratch (Gradient Descent)
        self.lr_scratch = LinearRegressionScratch(
            learning_rate=SCRATCH_LEARNING_RATE,
            n_iterations=SCRATCH_N_ITERATIONS,
        )
        self.lr_scratch.fit(X_train_scaled, y_train_r)

        # Mô hình 2: Linear Regression Sklearn OLS
        self.lr_sklearn = LinearRegression()
        self.lr_sklearn.fit(X_train_scaled, y_train_r)

        # Mô hình 3: Ridge Regression
        self.ridge_model = Ridge(alpha=RIDGE_ALPHA, random_state=RANDOM_STATE)
        self.ridge_model.fit(X_train_scaled, y_train_r)

        # Mô hình 4: Lasso Regression
        self.lasso_model = Lasso(alpha=LASSO_ALPHA, random_state=RANDOM_STATE, max_iter=LASSO_MAX_ITER)
        self.lasso_model.fit(X_train_scaled, y_train_r)

        # Mô hình 5: Random Forest Regressor
        self.rf_reg_model = RandomForestRegressor(
            n_estimators=RF_REG_ESTIMATORS,
            max_depth=RF_REG_MAX_DEPTH,
            random_state=RANDOM_STATE,
        )
        self.rf_reg_model.fit(X_train_r.values, y_train_r)

    def _train_leave_model(self, df: pd.DataFrame, X_clf: pd.DataFrame) -> None:
        y_leave = (df["status_K3"] == "Leave").astype(int).values
        X_tr_l, _, y_tr_l, _ = train_test_split(
            X_clf, y_leave, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_leave
        )
        X_tr_l_s = self.scaler_clf_leave.fit_transform(X_tr_l)
        self.clf_leave_model = GradientBoostingClassifier(
            n_estimators=GB_CLF_ESTIMATORS,
            max_depth=GB_CLF_MAX_DEPTH,
            random_state=RANDOM_STATE,
        )
        self.clf_leave_model.fit(X_tr_l_s, y_tr_l)

    def _train_rank_model(self, df: pd.DataFrame, X_clf: pd.DataFrame) -> None:
        y_rank = df["Xep_Loai_Hoc_Luc"].copy()
        for cls, count in y_rank.value_counts().items():
            if count < RARE_RANK_MIN_COUNT and cls in RANK_MERGE_MAP:
                y_rank = y_rank.replace(cls, RANK_MERGE_MAP[cls])

        y_rank_arr = np.array(y_rank.tolist())
        X_tr_rk, _, y_tr_rk, _ = train_test_split(
            X_clf, y_rank_arr, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_rank_arr
        )
        self.clf_rank_model = RandomForestClassifier(
            n_estimators=RF_CLF_ESTIMATORS,
            max_depth=RF_CLF_MAX_DEPTH,
            random_state=RANDOM_STATE,
        )
        self.clf_rank_model.fit(X_tr_rk.values, y_tr_rk)

    def _save_cache(self) -> None:
        payload = {
            "scaler_reg": self.scaler_reg,
            "scaler_clf_leave": self.scaler_clf_leave,
            "scaler_clf_rank": self.scaler_clf_rank,
            "lr_scratch": self.lr_scratch,
            "lr_sklearn": self.lr_sklearn,
            "ridge_model": self.ridge_model,
            "lasso_model": self.lasso_model,
            "rf_reg_model": self.rf_reg_model,
            "clf_leave_model": self.clf_leave_model,
            "clf_rank_model": self.clf_rank_model,
        }
        MODEL_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(payload, MODEL_CACHE_PATH)
        print("[Engine] Saved models cache to:", MODEL_CACHE_PATH)

    def predict_student(
        self,
        data: Mapping[str, Any],
        selected_model: str = MODEL_SCRATCH_GD,
    ) -> dict[str, Any]:
        """Dự đoán toàn diện cho 1 sinh viên."""
        if not self.is_trained:
            raise RuntimeError("Models are not loaded or trained.")
        if selected_model not in SUPPORTED_MODEL_NAMES:
            raise ValueError(
                f"Unsupported model {selected_model!r}; expected one of {', '.join(SUPPORTED_MODEL_NAMES)}."
            )

        df_reg, df_clf = engineer_features_dict(data)

        # Chuẩn hóa hồi quy
        X_reg_scaled = self.scaler_reg.transform(df_reg)

        # Dự đoán GPA3 với tất cả các mô hình chính để đối sánh
        assert (
            self.lr_scratch is not None
            and self.lr_sklearn is not None
            and self.ridge_model is not None
            and self.rf_reg_model is not None
            and self.clf_rank_model is not None
            and self.clf_leave_model is not None
        )
        pred_scratch = float(np.clip(self.lr_scratch.predict(X_reg_scaled)[0], GPA_MIN, GPA_MAX))
        pred_sklearn = float(np.clip(self.lr_sklearn.predict(X_reg_scaled)[0], GPA_MIN, GPA_MAX))
        pred_ridge = float(np.clip(self.ridge_model.predict(X_reg_scaled)[0], GPA_MIN, GPA_MAX))
        pred_rf = float(np.clip(self.rf_reg_model.predict(df_reg.values)[0], GPA_MIN, GPA_MAX))

        predictions_by_name = {
            MODEL_SCRATCH_GD: pred_scratch,
            MODEL_SKLEARN_OLS: pred_sklearn,
            MODEL_RIDGE: pred_ridge,
            MODEL_RANDOM_FOREST: pred_rf,
        }
        main_gpa = predictions_by_name[selected_model]

        # Dự đoán Xếp loại Học Lực
        pred_rank = str(self.clf_rank_model.predict(df_clf.values)[0])

        # Dự đoán Nguy cơ Thôi học & Cảnh báo Học vụ
        X_clf_s = self.scaler_clf_leave.transform(df_clf)
        leave_prob = float(self.clf_leave_model.predict_proba(X_clf_s)[0][1])

        leave_risk = self._evaluate_leave_risk(data, main_gpa, leave_prob)

        # Điểm rèn luyện kỳ 3 dự kiến; chỉ dùng trung bình K1 và K2 khi không nhập.
        drl_k3_input = data.get("Diem_Ren_Luyen_K3")
        drl_avg_k12 = (float(data["Diem_Ren_Luyen_K1"]) + float(data["Diem_Ren_Luyen_K2"])) / 2
        drl_eval = float(drl_k3_input) if drl_k3_input is not None else drl_avg_k12

        # Phân loại học lực & rèn luyện tổng hợp theo quy chế Bộ GD&ĐT
        rank_details = self.evaluate_student_rank(main_gpa, drl_eval)
        rule_rank = rank_details["final_rank"]

        return {
            "selected_model": selected_model,
            "predicted_gpa3": round(main_gpa, 2),
            "predicted_rank_ml": pred_rank,
            "predicted_rank_rule": rule_rank,
            "rank_details": rank_details,
            "leave_risk": leave_risk,
            "model_comparison": {
                MODEL_SCRATCH_GD: round(pred_scratch, 2),
                "Linear Regression (sklearn OLS)": round(pred_sklearn, 2),
                MODEL_RIDGE: round(pred_ridge, 2),
                "Random Forest Regressor": round(pred_rf, 2),
            },
            "features_summary": {
                "gpa1": float(data["gpa1"]),
                "gpa2": float(data["gpa2"]),
                "gpa_trend": round(float(data["gpa2"]) - float(data["gpa1"]), 2),
                "drl_avg": round(drl_avg_k12, 1),
                "drl_eval": round(drl_eval, 1),
                "study_hours_avg": round(
                    (float(data["So_Gio_Tu_Hoc_K1"]) + float(data["So_Gio_Tu_Hoc_K2"])) / 2, 1
                ),
                "activity_total": int(
                    float(data["So_Lan_Tham_Gia_HD_K1"]) + float(data["So_Lan_Tham_Gia_HD_K2"])
                ),
            },
        }

    @staticmethod
    def _evaluate_leave_risk(
        data: Mapping[str, Any],
        main_gpa: float,
        leave_prob: float,
    ) -> dict[str, Any]:
        """Apply the existing demo warning thresholds; this is not calibrated risk."""
        gpa1_val = float(data.get("gpa1", 3.0))
        gpa2_val = float(data.get("gpa2", 3.0))
        gpa_avg_3sem = (gpa1_val + gpa2_val + main_gpa) / 3.0
        gpa_trend = gpa2_val - gpa1_val
        credits_k2 = float(data.get("Tin_Chi_K2", DEFAULT_SECOND_SEMESTER_CREDITS_FOR_RISK))

        if gpa_avg_3sem < HIGH_RISK_AVG_GPA_MAX or main_gpa < HIGH_RISK_PRED_GPA_MAX:
            is_leave_risk = True
            risk_level = "CẢNH BÁO CAO"
            risk_prob = max(round(leave_prob * 100, 1), HIGH_RISK_MIN_SCORE_PCT)
            risk_desc = f"TB GPA 3 kỳ ({gpa_avg_3sem:.2f}) quá thấp — Thuộc diện cảnh báo học vụ!"
        elif gpa_avg_3sem < WATCH_RISK_AVG_GPA_MAX and (
            gpa_trend <= WATCH_RISK_GPA_TREND_MAX
            or credits_k2 < WATCH_RISK_MIN_CREDITS_K2
            or main_gpa < WATCH_RISK_PRED_GPA_MAX
        ):
            is_leave_risk = True
            risk_level = "CẦN LƯU Ý"
            risk_prob = max(round(leave_prob * 100, 1), WATCH_RISK_MIN_SCORE_PCT)
            risk_desc = f"TB GPA 3 kỳ ({gpa_avg_3sem:.2f}) ở mức thấp, có dấu hiệu giảm sút"
        else:
            is_leave_risk = False
            risk_level = "AN TOÀN"
            cap = (
                SAFE_HIGH_GPA_MAX_SCORE_PCT
                if main_gpa >= SAFE_HIGH_GPA_THRESHOLD
                else SAFE_DEFAULT_MAX_SCORE_PCT
            )
            risk_prob = min(round(leave_prob * 100, 1), cap)
            risk_desc = f"TB GPA 3 kỳ ({gpa_avg_3sem:.2f}) ổn định, không có nguy cơ học vụ"

        return {
            "is_risk": is_leave_risk,
            "probability": risk_prob,
            "level": risk_level,
            "description": risk_desc,
        }

    @staticmethod
    def evaluate_student_rank(gpa: float, drl: float) -> dict[str, Any]:
        """
        Xếp loại học lực & rèn luyện tổng hợp theo Quy chế đào tạo (Bộ GD&ĐT).
        Quy tắc:
        1. Học lực cơ bản theo GPA thang điểm 4:
           - >= 3.6: Xuất sắc
           - >= 3.2: Giỏi
           - >= 2.5: Khá
           - >= 2.0: Trung bình
           - < 2.0: Yếu
        2. Ràng buộc theo Điểm Rèn Luyện (ĐRL thang 100):
           - ĐRL < 50 (Yếu/Kém): Tối đa chỉ đạt Yếu
           - ĐRL < 65 (Trung bình): Tối đa chỉ đạt Trung bình
           - ĐRL < 80 (Khá): Tối đa chỉ đạt Khá (VD: GPA 3.2 Giỏi mà ĐRL Khá -> hạ xuống Khá)
           - ĐRL < 90 (Tốt): Tối đa chỉ đạt Giỏi (VD: GPA 3.7 Xuất sắc mà ĐRL Tốt -> hạ xuống Giỏi)
        """
        academic_rank = _classify_by_thresholds(gpa, ACADEMIC_RANK_THRESHOLDS)
        drl_rank = _classify_by_thresholds(drl, DRL_RANK_THRESHOLDS)

        final_rank = academic_rank
        downgraded = False
        reason = ""

        if drl < 50:
            if final_rank != "Yếu":
                final_rank = "Yếu"
                downgraded = True
                reason = "Bị hạ xuống Yếu do ĐRL Kém/Yếu (< 50)"
        elif drl < 65:
            if final_rank in ["Xuất sắc", "Giỏi", "Khá"]:
                final_rank = "Trung bình"
                downgraded = True
                reason = f"Bị hạ xuống Trung bình do ĐRL mức Trung bình ({drl:.0f} điểm < 65)"
        elif drl < 80:
            if final_rank in ["Xuất sắc", "Giỏi"]:
                final_rank = "Khá"
                downgraded = True
                reason = f"Bị hạ xuống Khá do ĐRL mức Khá ({drl:.0f} điểm < 80)"
        elif drl < 90:
            if final_rank == "Xuất sắc":
                final_rank = "Giỏi"
                downgraded = True
                reason = f"Bị hạ xuống Giỏi do ĐRL mức Tốt ({drl:.0f} điểm < 90)"

        return {
            "final_rank": final_rank,
            "academic_rank": academic_rank,
            "drl_rank": drl_rank,
            "downgraded": downgraded,
            "reason": reason,
        }

    def get_regression_equation(self) -> dict[str, Any]:
        """Trả về phương trình hồi quy tuyến tính toán học và danh sách trọng số."""
        if not self.is_trained or self.lr_sklearn is None or self.lr_scratch is None or self.lr_scratch.weights is None:
            raise RuntimeError("Regression models are not loaded or trained.")

        intercept = float(self.lr_sklearn.intercept_)
        weights_dict: list[dict[str, Any]] = []
        for name, coef, w_scratch in zip(FEATURE_ORDER_REG, self.lr_sklearn.coef_, self.lr_scratch.weights):
            weights_dict.append({
                "feature": name,
                "sklearn_weight": round(float(coef), 4),
                "scratch_weight": round(float(w_scratch), 4),
                "abs_importance": round(abs(float(coef)), 4),
            })

        weights_dict.sort(key=lambda x: x["abs_importance"], reverse=True)

        top_terms = weights_dict[:EQUATION_PREVIEW_TOP_FEATURES]
        remaining = max(0, len(weights_dict) - len(top_terms))
        equation_str = f"ŷ_GPA3 = {intercept:.4f} " + " ".join([
            f"{'+' if item['sklearn_weight'] >= 0 else '-'} {abs(item['sklearn_weight']):.4f}·{item['feature']}"
            for item in top_terms
        ])
        if remaining > 0:
            equation_str += f" + ... (còn {remaining} biến khác)"

        return {
            "intercept": round(intercept, 4),
            "equation_preview": equation_str,
            "weights": weights_dict,
        }


_engine_instance: MLModelManager | None = None
_engine_lock = Lock()


def get_engine() -> MLModelManager:
    """Return the process-wide model manager when inference is requested."""
    global _engine_instance
    # Concurrent first requests must not load/train and write the cache twice.
    with _engine_lock:
        if _engine_instance is None:
            _engine_instance = MLModelManager()
        return _engine_instance


def main() -> None:
    """Load the cache, or explicitly rebuild it without regenerating reports."""
    import argparse
    import sys

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Quản lý cache mô hình cho web demo")
    parser.add_argument("--retrain", action="store_true", help="Huấn luyện lại và ghi cache mô hình")
    args = parser.parse_args()
    manager = MLModelManager(retrain=True) if args.retrain else get_engine()
    print(f"Mô hình sẵn sàng: {manager.is_trained} | {MODEL_CACHE_PATH}")


if __name__ == "__main__":
    main()
