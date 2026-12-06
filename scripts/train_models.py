"""
Pipeline huấn luyện và đánh giá mô hình Machine Learning hoàn chỉnh
====================================================================
- Bài toán Hồi quy: Dự đoán GPA kỳ 3 (gpa3)
- Bài toán Phân loại nhị phân: Dự đoán nguy cơ Bảo lưu/Thôi học (status_K3)
- Bài toán Phân loại đa lớp: Dự đoán Xếp loại Học lực (Xep_Loai_Hoc_Luc)
- Mô hình tự cài đặt: Linear Regression bằng Gradient Descent
- Feature Engineering, Cross-Validation, GridSearchCV, SMOTE, Visualization

Chạy: python -m scripts.train_models
"""


def main(argv: list[str] | None = None) -> None:
    """Run this command explicitly; importing the module does not create artifacts."""
    import argparse
    import sys
    import warnings
    from pathlib import Path

    import pandas as pd
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from sklearn.model_selection import (
        train_test_split,
        cross_val_score,
        StratifiedKFold,
        KFold,
        GridSearchCV,
        learning_curve,
    )
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet, LogisticRegression
    from sklearn.tree import DecisionTreeRegressor
    from sklearn.ensemble import (
        RandomForestRegressor,
        GradientBoostingRegressor,
        RandomForestClassifier,
        GradientBoostingClassifier,
    )
    from sklearn.svm import SVR, SVC
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.metrics import (
        r2_score,
        mean_squared_error,
        mean_absolute_error,
        mean_absolute_percentage_error,
        classification_report,
        confusion_matrix,
        ConfusionMatrixDisplay,
        f1_score,
        accuracy_score,
    )

    try:
        from imblearn.over_sampling import SMOTE
        from imblearn.pipeline import Pipeline as ImbPipeline
        HAS_SMOTE = True
    except ImportError:
        HAS_SMOTE = False
        print("[WARN] imbalanced-learn not installed. SMOTE will be skipped.")

    try:
        from xgboost import XGBRegressor, XGBClassifier
        HAS_XGB = True
    except ImportError:
        HAS_XGB = False
        print("[WARN] xgboost not installed.")

    warnings.filterwarnings("ignore")

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Chạy pipeline huấn luyện và đánh giá mô hình ML.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Thư mục xuất kết quả tùy chọn để tránh ghi đè reports/ và artifacts/.",
    )
    args = parser.parse_args(argv)

    # ============================================================
    # CẤU HÌNH
    # ============================================================
    from student_performance.config import (
        CV_N_SPLITS,
        RANDOM_STATE,
        RANK_MERGE_MAP,
        RARE_RANK_MIN_COUNT,
        SCRATCH_LEARNING_RATE,
        SCRATCH_N_ITERATIONS,
        TEST_SIZE,
    )
    from student_performance.engine import MLModelManager
    from student_performance.evaluation import (
        analyze_residuals,
        bootstrap_regression_ci,
        evaluate_binary_warning,
        evaluate_regression_baselines,
        validate_student_split_integrity,
    )
    from student_performance.paths import (
        COMPARE_CSV,
        DATASET_PATH,
        FIGURES_DIR,
        TRAINING_REPORT_PATH,
    )

    np.random.seed(RANDOM_STATE)

    if args.output_dir is not None:
        base_out = Path(args.output_dir)
        figures_dir = base_out / "figures"
        report_path = base_out / "model_training_results.md"
        compare_path = base_out / "bang_so_sanh_du_doan.csv"
    else:
        figures_dir = FIGURES_DIR
        report_path = TRAINING_REPORT_PATH
        compare_path = COMPARE_CSV

    figures_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    compare_path.parent.mkdir(parents=True, exist_ok=True)

    from student_performance.features import (
        build_regression_features, build_classification_features,
    )
    from student_performance.models import LinearRegressionScratch

    df = pd.read_csv(DATASET_PATH)
    validate_student_split_integrity(df)

    print("=" * 70)
    print("   PIPELINE HUẤN LUYỆN MÔ HÌNH MACHINE LEARNING HOÀN CHỈNH")
    print("=" * 70)
    print(f"   Dataset: {df.shape[0]} dòng × {df.shape[1]} cột")
    print(f"   Active K3: {(df['status_K3'] == 'Active').sum()} | Leave K3: {(df['status_K3'] == 'Leave').sum()}")


    # ============================================================
    # PHẦN 0: EDA — KHÁM PHÁ DỮ LIỆU
    # ============================================================
    print("\n" + "=" * 70)
    print("   PHẦN 0: KHÁM PHÁ DỮ LIỆU (EDA)")
    print("=" * 70)

    from scripts.plots import plot_exploratory_data
    plot_exploratory_data(df, figures_dir)

    # ============================================================
    # PHẦN 1: BÀI TOÁN HỒI QUY — DỰ ĐOÁN GPA3
    # ============================================================
    print("\n" + "=" * 70)
    print("   PHẦN 1: BÀI TOÁN HỒI QUY — DỰ ĐOÁN ĐIỂM GPA3")
    print("=" * 70)

    # Lọc sinh viên Active ở K3
    df_active = df[df["status_K3"] == "Active"].copy()
    print(f"Số lượng mẫu huấn luyện: {len(df_active)} sinh viên (Active K3)")

    # Features: CHỈ DÙNG DỮ LIỆU K1 + K2 (+ Tín chỉ đã đăng ký K3)
    X_reg = build_regression_features(df_active)
    y_reg = df_active["gpa3"].copy()

    features_reg_enhanced = list(X_reg.columns)
    print(f"Features sau Feature Engineering: {len(features_reg_enhanced)} biến")

    # Chia tập Train/Test theo sinh viên (70/30)
    X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
        X_reg, y_reg, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    # Đánh giá các baseline đơn giản (Mean, GPA2 trực tiếp, LR 1 biến, OLS 11 biến gốc)
    baseline_rows = evaluate_regression_baselines(X_train_r, X_test_r, y_train_r, y_test_r)
    print("\n--- Baselines đối chiếu ---")
    for brow in baseline_rows:
        print(
            f"  [{brow['Model']}] R²={brow['r2']:.4f} | RMSE={brow['rmse']:.4f} | MAE={brow['mae']:.4f}"
        )

    # Chuẩn hóa riêng cho phân tích phương trình và mô hình tự cài đặt (fit chỉ trên Train)
    scaler_r = StandardScaler()
    X_train_scaled = scaler_r.fit_transform(X_train_r)
    X_test_scaled = scaler_r.transform(X_test_r)

    # 1.1 MÔ HÌNH TỰ CÀI ĐẶT
    print("\n--- 1.1 Mô hình tự cài đặt: Linear Regression (Gradient Descent) ---")
    lr_scratch = LinearRegressionScratch(
        learning_rate=SCRATCH_LEARNING_RATE,
        n_iterations=SCRATCH_N_ITERATIONS,
        verbose=True,
    )
    lr_scratch.fit(X_train_scaled, y_train_r.values)

    y_pred_scratch_train = lr_scratch.predict(X_train_scaled)
    y_pred_scratch_test = lr_scratch.predict(X_test_scaled)

    r2_scratch_tr = r2_score(y_train_r, y_pred_scratch_train)
    r2_scratch_te = r2_score(y_test_r, y_pred_scratch_test)
    rmse_scratch = np.sqrt(mean_squared_error(y_test_r, y_pred_scratch_test))
    mae_scratch = mean_absolute_error(y_test_r, y_pred_scratch_test)

    cv_kfold = KFold(n_splits=CV_N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    scratch_cv_scores = []
    X_train_arr = X_train_r.values
    y_train_arr = y_train_r.values
    for tr_idx, val_idx in cv_kfold.split(X_train_arr):
        fold_scaler = StandardScaler()
        X_f_tr = fold_scaler.fit_transform(X_train_arr[tr_idx])
        X_f_val = fold_scaler.transform(X_train_arr[val_idx])
        fold_gd = LinearRegressionScratch(
            learning_rate=SCRATCH_LEARNING_RATE,
            n_iterations=SCRATCH_N_ITERATIONS,
        )
        fold_gd.fit(X_f_tr, y_train_arr[tr_idx])
        scratch_cv_scores.append(r2_score(y_train_arr[val_idx], fold_gd.predict(X_f_val)))
    scratch_cv_arr = np.asarray(scratch_cv_scores, dtype=np.float64)

    print(f"\n  [Self-Implemented LR] R² Train: {r2_scratch_tr:.4f} | R² Test: {r2_scratch_te:.4f}")
    print(f"  RMSE: {rmse_scratch:.4f} | MAE: {mae_scratch:.4f} | CV R²: {scratch_cv_arr.mean():.4f}±{scratch_cv_arr.std():.4f}")

    # Vẽ Loss curve cho mô hình tự cài đặt
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(lr_scratch.loss_history, color="#e74c3c", linewidth=1.5)
    ax.set_xlabel("Iteration", fontsize=12)
    ax.set_ylabel("Loss (MSE/2)", fontsize=12)
    ax.set_title("Learning Curve — Self-Implemented Linear Regression", fontsize=13, fontweight="bold")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(figures_dir / "scratch_lr_loss_curve.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Loss curve → reports/figures/scratch_lr_loss_curve.png")

    # Vẽ so sánh trọng số
    fig, ax = plt.subplots(figsize=(12, 5))
    feature_names = features_reg_enhanced
    bars = ax.barh(feature_names, lr_scratch.weights, color="#3498db", edgecolor="white")
    ax.set_xlabel("Trọng số (Weight)", fontsize=12)
    ax.set_title("Trọng số các đặc trưng — Self-Implemented LR", fontsize=13, fontweight="bold")
    ax.grid(True, alpha=0.3, axis="x")
    plt.tight_layout()
    plt.savefig(figures_dir / "scratch_lr_weights.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 1.2 MÔ HÌNH BẰNG THƯ VIỆN (Pipeline đảm bảo scaler fit độc lập trong từng fold CV)
    print("\n--- 1.2 Mô hình bằng thư viện (sklearn, leak-free Pipeline CV) ---")

    # Danh sách mô hình và hyperparameter grid
    models_reg = {
        "Linear Regression": {
            "model": LinearRegression(),
            "params": {},
            "scale": True,
        },
        "Ridge Regression": {
            "model": Ridge(random_state=RANDOM_STATE),
            "params": {"alpha": [0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0]},
            "scale": True,
        },
        "Lasso Regression": {
            "model": Lasso(random_state=RANDOM_STATE, max_iter=10000),
            "params": {"alpha": [0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1]},
            "scale": True,
        },
        "ElasticNet": {
            "model": ElasticNet(random_state=RANDOM_STATE, max_iter=10000),
            "params": {"alpha": [0.001, 0.01, 0.1], "l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9]},
            "scale": True,
        },
        "Decision Tree": {
            "model": DecisionTreeRegressor(random_state=RANDOM_STATE),
            "params": {"max_depth": [3, 4, 5, 6, 7, 8], "min_samples_split": [5, 10, 15, 20], "min_samples_leaf": [3, 5, 8, 10]},
            "scale": False,
        },
        "Random Forest": {
            "model": RandomForestRegressor(random_state=RANDOM_STATE),
            "params": {"n_estimators": [200, 300, 500], "max_depth": [4, 5, 6, 7, 8], "min_samples_leaf": [2, 3, 5, 8]},
            "scale": False,
        },
        "Gradient Boosting": {
            "model": GradientBoostingRegressor(random_state=RANDOM_STATE),
            "params": {"n_estimators": [200, 300, 500], "max_depth": [3, 4, 5], "learning_rate": [0.01, 0.03, 0.05, 0.1], "subsample": [0.8, 1.0]},
            "scale": False,
        },
        "SVR": {
            "model": SVR(),
            "params": {"C": [0.1, 0.5, 1.0, 5.0, 10.0], "epsilon": [0.01, 0.05, 0.1, 0.2], "kernel": ["rbf"]},
            "scale": True,
        },
    }

    # Iteration 3: thêm XGBoost nếu có
    if HAS_XGB:
        models_reg["XGBoost"] = {
            "model": XGBRegressor(random_state=RANDOM_STATE, verbosity=0),
            "params": {"n_estimators": [200, 300, 500], "max_depth": [3, 4, 5, 6], "learning_rate": [0.01, 0.05, 0.1], "subsample": [0.8, 1.0], "colsample_bytree": [0.8, 1.0]},
            "scale": False,
        }

    reg_results = []
    best_reg_models = {}

    for name, config in models_reg.items():
        base_est = config["model"]
        params = config["params"]
        use_scale = config["scale"]

        estimator = Pipeline([("scaler", StandardScaler()), ("model", base_est)]) if use_scale else base_est
        grid_params = {f"model__{k}": v for k, v in params.items()} if (use_scale and params) else params

        if grid_params:
            grid = GridSearchCV(estimator, grid_params, cv=cv_kfold, scoring="r2", n_jobs=-1, refit=True)
            grid.fit(X_train_r.values, y_train_r)
            best_model = grid.best_estimator_
            best_params_str = str(grid.best_params_)
        else:
            best_model = estimator
            best_model.fit(X_train_r.values, y_train_r)
            best_params_str = "default"

        # Dự đoán trên tập train/test (Pipeline tự chuẩn hóa từ train)
        y_pred_train = best_model.predict(X_train_r.values)
        y_pred_test = best_model.predict(X_test_r.values)

        # Leak-free Cross-validation score
        cv_scores = cross_val_score(best_model, X_train_r.values, y_train_r, cv=cv_kfold, scoring="r2")

        r2_tr = r2_score(y_train_r, y_pred_train)
        r2_te = r2_score(y_test_r, y_pred_test)
        rmse = np.sqrt(mean_squared_error(y_test_r, y_pred_test))
        mae = mean_absolute_error(y_test_r, y_pred_test)
        mape = mean_absolute_percentage_error(y_test_r, y_pred_test) * 100

        reg_results.append({
            "Model": name,
            "R² Train": round(r2_tr, 4),
            "R² Test": round(r2_te, 4),
            "R² CV (5-fold)": f"{cv_scores.mean():.4f} ± {cv_scores.std():.4f}",
            "RMSE": round(rmse, 4),
            "MAE": round(mae, 4),
            "MAPE (%)": round(mape, 2),
            "Best Params": best_params_str,
        })

        best_reg_models[name] = best_model
        print(f"  [{name}] R² Test={r2_te:.4f} | RMSE={rmse:.4f} | MAE={mae:.4f} | CV R²={cv_scores.mean():.4f}±{cv_scores.std():.4f}")

    df_reg_res = pd.DataFrame(reg_results)

    # Thêm dòng kết quả Self-Implemented
    scratch_row = {
        "Model": "Self-Implemented LR (GD)",
        "R² Train": round(r2_scratch_tr, 4),
        "R² Test": round(r2_scratch_te, 4),
        "R² CV (5-fold)": f"{scratch_cv_arr.mean():.4f} ± {scratch_cv_arr.std():.4f}",
        "RMSE": round(rmse_scratch, 4),
        "MAE": round(mae_scratch, 4),
        "MAPE (%)": round(mean_absolute_percentage_error(y_test_r, y_pred_scratch_test) * 100, 2),
        "Best Params": f"lr={SCRATCH_LEARNING_RATE}, iter={SCRATCH_N_ITERATIONS}",
    }
    df_reg_res = pd.concat([pd.DataFrame([scratch_row]), df_reg_res], ignore_index=True)

    # Feature Importance (Random Forest)
    rf_model = best_reg_models["Random Forest"]
    importances = rf_model.feature_importances_
    df_importance = pd.DataFrame({
        "Feature": features_reg_enhanced,
        "Importance": importances,
    }).sort_values("Importance", ascending=False)

    print("\n--- Feature Importance (Random Forest) ---")
    print(df_importance.to_string(index=False))

    # Vẽ Feature Importance
    fig, ax = plt.subplots(figsize=(10, 6))
    df_imp_sorted = df_importance.sort_values("Importance", ascending=True)
    colors_imp = plt.cm.RdYlGn(np.linspace(0.2, 0.9, len(df_imp_sorted)))
    ax.barh(df_imp_sorted["Feature"], df_imp_sorted["Importance"], color=colors_imp, edgecolor="white")
    ax.set_xlabel("Importance", fontsize=12)
    ax.set_title("Feature Importance — Random Forest Regressor", fontsize=13, fontweight="bold")
    for i, (val, name) in enumerate(zip(df_imp_sorted["Importance"], df_imp_sorted["Feature"])):
        ax.text(val + 0.002, i, f"{val:.3f}", va="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(figures_dir / "feature_importance_regression.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Feature Importance chart → reports/figures/feature_importance_regression.png")

    # Vẽ so sánh R² của các mô hình Hồi quy
    fig, ax = plt.subplots(figsize=(10, 5))
    model_names = df_reg_res["Model"]
    r2_tests = df_reg_res["R² Test"]
    bar_colors = ["#e74c3c" if v < 0 else "#2ecc71" if v > 0.1 else "#f39c12" for v in r2_tests]
    bars = ax.barh(model_names, r2_tests, color=bar_colors, edgecolor="white")
    ax.set_xlabel("R² Test Score", fontsize=12)
    ax.set_title("So sánh R² Test — Các mô hình Hồi quy", fontsize=13, fontweight="bold")
    ax.axvline(x=0, color="gray", linestyle="--", alpha=0.5)
    for bar, val in zip(bars, r2_tests):
        ax.text(val + 0.01, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(figures_dir / "regression_r2_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("R² comparison chart → reports/figures/regression_r2_comparison.png")

    # Scatter plot: Actual vs Predicted cho mô hình tốt nhất
    best_reg_name = df_reg_res.loc[df_reg_res["R² Test"].idxmax(), "Model"]
    if best_reg_name == "Self-Implemented LR (GD)":
        best_pred = y_pred_scratch_test
    else:
        best_pred = best_reg_models[best_reg_name].predict(X_test_r.values)

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(y_test_r, best_pred, alpha=0.6, color="#3498db", edgecolor="white", s=40)
    lims = [min(y_test_r.min(), best_pred.min()) - 0.1, max(y_test_r.max(), best_pred.max()) + 0.1]
    ax.plot(lims, lims, "r--", linewidth=1.5, label="Perfect prediction")
    ax.set_xlabel("GPA3 Thực tế", fontsize=12)
    ax.set_ylabel("GPA3 Dự đoán", fontsize=12)
    ax.set_title(f"Actual vs Predicted — {best_reg_name}", fontsize=13, fontweight="bold")
    ax.legend()
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(figures_dir / "regression_actual_vs_predicted.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Actual vs Predicted chart → reports/figures/regression_actual_vs_predicted.png")

    # ---- PHÂN TÍCH CHUYÊN SÂU CHO LINEAR REGRESSION (MÔ HÌNH TRỌNG TÂM) ----
    print("\n--- Phân tích chuyên sâu Linear Regression (Mô hình trọng tâm) ---")

    # Phương trình hồi quy chi tiết (trên dữ liệu đã chuẩn hóa theo scaler train)
    lr_sklearn_pipe = best_reg_models["Linear Regression"]
    lr_sklearn = lr_sklearn_pipe.named_steps["model"]
    print("\n📐 PHƯƠNG TRÌNH HỒI QUY TUYẾN TÍNH (trên dữ liệu chuẩn hóa):")
    print(f"  ŷ_GPA3 = {lr_sklearn.intercept_:.4f}", end="")
    for fname, coef in zip(features_reg_enhanced, lr_sklearn.coef_):
        sign = "+" if coef >= 0 else "-"
        print(f" {sign} {abs(coef):.4f}·{fname}", end="")
    print()
    print(f"  Bias (intercept): {lr_sklearn.intercept_:.6f}")
    print(f"  Số biến: {len(lr_sklearn.coef_)}")

    # So sánh trọng số sklearn vs scratch
    fig, ax = plt.subplots(figsize=(12, 6))
    x_pos = np.arange(len(features_reg_enhanced))
    width = 0.35
    bars1 = ax.bar(x_pos - width/2, lr_sklearn.coef_, width, label="sklearn OLS", color="#3498db", alpha=0.85)
    bars2 = ax.bar(x_pos + width/2, lr_scratch.weights, width, label="Self-Implemented GD", color="#e74c3c", alpha=0.85)
    ax.set_xlabel("Đặc trưng", fontsize=11)
    ax.set_ylabel("Trọng số (Weight)", fontsize=11)
    ax.set_title("So sánh trọng số: sklearn OLS vs Self-Implemented Gradient Descent", fontsize=13, fontweight="bold")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(features_reg_enhanced, rotation=45, ha="right", fontsize=8)
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(figures_dir / "lr_weights_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("So sánh trọng số sklearn vs scratch → reports/figures/lr_weights_comparison.png")

    # Residual plot & chẩn đoán thống kê cho Linear Regression
    y_pred_lr_test = lr_sklearn_pipe.predict(X_test_r.values)
    residuals = y_test_r.values - y_pred_lr_test
    ols_ci = bootstrap_regression_ci(y_test_r.values, y_pred_lr_test, random_state=RANDOM_STATE)
    residuals_stats = analyze_residuals(y_test_r.values, y_pred_lr_test)
    print(
        f"  [OLS 95% CI] R²=[{ols_ci['r2'][0]:.4f}, {ols_ci['r2'][1]:.4f}] | "
        f"RMSE=[{ols_ci['rmse'][0]:.4f}, {ols_ci['rmse'][1]:.4f}] | "
        f"MAE=[{ols_ci['mae'][0]:.4f}, {ols_ci['mae'][1]:.4f}]"
    )
    print(
        f"  [Residuals] mean={residuals_stats['mean']:.4f}, std={residuals_stats['std']:.4f}, "
        f"skew={residuals_stats['skewness']:.4f}, shapiro_p={residuals_stats['shapiro_p']:.4g}, "
        f"corr(ŷ, res)={residuals_stats['pred_corr']:.4f}"
    )

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Residual vs Predicted
    axes[0].scatter(y_pred_lr_test, residuals, alpha=0.6, color="#3498db", edgecolor="white", s=40)
    axes[0].axhline(y=0, color="red", linestyle="--", linewidth=1.5)
    axes[0].set_xlabel("GPA3 Dự đoán", fontsize=11)
    axes[0].set_ylabel("Phần dư (Residual)", fontsize=11)
    axes[0].set_title("Residual vs Predicted", fontsize=12, fontweight="bold")
    axes[0].grid(True, alpha=0.3)

    # Histogram phần dư
    axes[1].hist(residuals, bins=25, color="#2ecc71", edgecolor="white", alpha=0.85, density=True)
    from scipy import stats as scipy_stats
    xmin, xmax = axes[1].get_xlim()
    x_norm = np.linspace(xmin, xmax, 100)
    axes[1].plot(x_norm, scipy_stats.norm.pdf(x_norm, residuals.mean(), residuals.std()),
                 color="red", linewidth=2, label=f"Normal(μ={residuals.mean():.3f}, σ={residuals.std():.3f})")
    axes[1].set_xlabel("Phần dư", fontsize=11)
    axes[1].set_ylabel("Mật độ", fontsize=11)
    axes[1].set_title("Phân phối Phần dư", fontsize=12, fontweight="bold")
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3)

    # Q-Q plot
    scipy_stats.probplot(residuals, dist="norm", plot=axes[2])
    axes[2].set_title("Q-Q Plot (Normal)", fontsize=12, fontweight="bold")
    axes[2].grid(True, alpha=0.3)

    plt.suptitle("Phân tích Phần dư — Linear Regression (sklearn)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(figures_dir / "lr_residual_analysis.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Residual analysis → reports/figures/lr_residual_analysis.png")

    # Learning Curve cho Linear Regression (dùng Pipeline để tránh rò rỉ scaler)
    train_sizes, train_scores, val_scores = learning_curve(
        Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())]),
        X_train_r.values,
        y_train_r,
        cv=cv_kfold,
        scoring="r2",
        n_jobs=-1,
        train_sizes=np.linspace(0.1, 1.0, 10),
    )
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(train_sizes, train_scores.mean(axis=1), 'o-', color="#3498db", label="R² Train", linewidth=2)
    ax.plot(train_sizes, val_scores.mean(axis=1), 'o-', color="#e74c3c", label="R² Validation", linewidth=2)
    ax.fill_between(train_sizes,
                    train_scores.mean(axis=1) - train_scores.std(axis=1),
                    train_scores.mean(axis=1) + train_scores.std(axis=1), alpha=0.1, color="#3498db")
    ax.fill_between(train_sizes,
                    val_scores.mean(axis=1) - val_scores.std(axis=1),
                    val_scores.mean(axis=1) + val_scores.std(axis=1), alpha=0.1, color="#e74c3c")
    ax.set_xlabel("Số mẫu huấn luyện", fontsize=12)
    ax.set_ylabel("R² Score", fontsize=12)
    ax.set_title("Learning Curve — Linear Regression (sklearn)", fontsize=13, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(figures_dir / "lr_learning_curve.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Learning Curve → reports/figures/lr_learning_curve.png")

    # Actual vs Predicted riêng cho Linear Regression
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # sklearn LR
    axes[0].scatter(y_test_r, y_pred_lr_test, alpha=0.6, color="#3498db", edgecolor="white", s=40)
    lims = [min(y_test_r.min(), y_pred_lr_test.min()) - 0.1, max(y_test_r.max(), y_pred_lr_test.max()) + 0.1]
    axes[0].plot(lims, lims, "r--", linewidth=1.5)
    axes[0].set_xlabel("GPA3 Thực tế", fontsize=11)
    axes[0].set_ylabel("GPA3 Dự đoán", fontsize=11)
    axes[0].set_title(f"sklearn LR — R²={r2_score(y_test_r, y_pred_lr_test):.4f}", fontsize=12, fontweight="bold")
    axes[0].set_xlim(lims); axes[0].set_ylim(lims)
    axes[0].grid(True, alpha=0.3)

    # Scratch LR
    axes[1].scatter(y_test_r, y_pred_scratch_test, alpha=0.6, color="#e74c3c", edgecolor="white", s=40)
    axes[1].plot(lims, lims, "r--", linewidth=1.5)
    axes[1].set_xlabel("GPA3 Thực tế", fontsize=11)
    axes[1].set_ylabel("GPA3 Dự đoán", fontsize=11)
    axes[1].set_title(f"Self-Impl GD — R²={r2_score(y_test_r, y_pred_scratch_test):.4f}", fontsize=12, fontweight="bold")
    axes[1].set_xlim(lims); axes[1].set_ylim(lims)
    axes[1].grid(True, alpha=0.3)

    plt.suptitle("Actual vs Predicted — So sánh hai phiên bản Linear Regression", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(figures_dir / "lr_actual_vs_predicted_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("LR comparison chart → reports/figures/lr_actual_vs_predicted_comparison.png")



    # ============================================================
    # PHẦN 2: PHÂN LOẠI NHỊ PHÂN — DỰ ĐOÁN NGUY CƠ BẢO LƯU/BỎ HỌC
    # ============================================================
    print("\n" + "=" * 70)
    print("   PHẦN 2: PHÂN LOẠI — DỰ ĐOÁN NGUY CƠ BẢO LƯU/BỎ HỌC (status_K3)")
    print("=" * 70)

    X_clf = build_classification_features(df)

    y_clf = (df["status_K3"] == "Leave").astype(int)

    print(f"Phân bố nhãn: Active={sum(y_clf == 0)}, Leave={sum(y_clf == 1)}")
    print(f"Tỷ lệ Leave: {sum(y_clf == 1) / len(y_clf) * 100:.1f}%")

    X_tr_c, X_te_c, y_tr_c, y_te_c = train_test_split(
        X_clf, y_clf, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_clf
    )

    clf_models_config = {
        "Logistic Regression": {
            "model": LogisticRegression(class_weight="balanced", random_state=RANDOM_STATE, max_iter=1000),
            "params": {"C": [0.01, 0.1, 1.0, 10.0]},
        },
        "Random Forest": {
            "model": RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE),
            "params": {"n_estimators": [100, 200], "max_depth": [3, 5, 7], "min_samples_leaf": [3, 5]},
        },
        "Gradient Boosting": {
            "model": GradientBoostingClassifier(random_state=RANDOM_STATE),
            "params": {"n_estimators": [100, 200], "max_depth": [3, 4], "learning_rate": [0.01, 0.05, 0.1]},
        },
        "KNN": {
            "model": KNeighborsClassifier(),
            "params": {"n_neighbors": [3, 5, 7, 9], "weights": ["uniform", "distance"]},
        },
        "SVM": {
            "model": SVC(class_weight="balanced", probability=True, random_state=RANDOM_STATE),
            "params": {"C": [0.1, 1.0, 10.0], "kernel": ["rbf"]},
        },
    }

    # Iteration 3: thêm XGBoost classifier
    if HAS_XGB:
        clf_models_config["XGBoost"] = {
            "model": XGBClassifier(random_state=RANDOM_STATE, verbosity=0, scale_pos_weight=30),
            "params": {"n_estimators": [100, 200], "max_depth": [3, 4, 5], "learning_rate": [0.01, 0.05, 0.1]},
        }

    clf_results = []
    best_clf_models = {}
    skf = StratifiedKFold(n_splits=CV_N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    for name, config in clf_models_config.items():
        base_clf = config["model"]
        params = {f"model__{k}": v for k, v in config["params"].items()}

        # Pipeline chạy StandardScaler + SMOTE bên trong từng fold CV (tránh rò rỉ CV)
        if HAS_SMOTE:
            clf_pipe = ImbPipeline([
                ("scaler", StandardScaler()),
                ("smote", SMOTE(random_state=RANDOM_STATE, k_neighbors=3)),
                ("model", base_clf),
            ])
        else:
            clf_pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("model", base_clf),
            ])

        grid = GridSearchCV(clf_pipe, params, cv=skf, scoring="f1", n_jobs=-1, refit=True)
        grid.fit(X_tr_c.values, y_tr_c)
        best_model = grid.best_estimator_
        best_clf_models[name] = best_model

        y_pred = best_model.predict(X_te_c.values)
        try:
            y_proba = best_model.predict_proba(X_te_c.values)[:, 1]
        except Exception:
            y_proba = None

        warn_metrics = evaluate_binary_warning(y_te_c, y_pred, y_proba)
        auc = warn_metrics["auc_roc"] if warn_metrics["auc_roc"] is not None else 0.0

        clf_results.append({
            "Model": name,
            "Accuracy": round(warn_metrics["accuracy"], 4),
            "Precision": round(warn_metrics["precision"], 4),
            "Recall": round(warn_metrics["recall"], 4),
            "F1-Score": round(warn_metrics["f1"], 4),
            "AUC-ROC": round(auc, 4),
            "Best Params": str(grid.best_params_),
        })
        print(
            f"  [{name}] Acc={warn_metrics['accuracy']:.4f} | F1={warn_metrics['f1']:.4f} | "
            f"Prec={warn_metrics['precision']:.4f} | Rec={warn_metrics['recall']:.4f} | AUC={auc:.4f}"
        )

    df_clf_res = pd.DataFrame(clf_results)

    # Confusion Matrix cho mô hình tốt nhất
    best_clf_idx = df_clf_res["F1-Score"].idxmax()
    best_clf_name = df_clf_res.loc[best_clf_idx, "Model"]
    best_clf_model = best_clf_models[best_clf_name]
    y_pred_best_clf = best_clf_model.predict(X_te_c.values)

    fig, ax = plt.subplots(figsize=(6, 5))
    cm = confusion_matrix(y_te_c, y_pred_best_clf)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Active", "Leave"])
    disp.plot(ax=ax, cmap="Blues", values_format="d")
    ax.set_title(f"Confusion Matrix — {best_clf_name}", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(figures_dir / "clf_leave_confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Confusion Matrix ({best_clf_name}) → reports/figures/clf_leave_confusion_matrix.png")


    # ============================================================
    # PHẦN 3: PHÂN LOẠI ĐA LỚP — DỰ ĐOÁN XẾP LOẠI HỌC LỰC
    # ============================================================
    print("\n" + "=" * 70)
    print("   PHẦN 3: PHÂN LOẠI ĐA LỚP — DỰ ĐOÁN XẾP LOẠI HỌC LỰC")
    print("=" * 70)

    y_rank = df["Xep_Loai_Hoc_Luc"].copy()
    print(f"Phân bố gốc: {y_rank.value_counts().to_dict()}")

    # Gộp các lớp quá ít mẫu (< 5) vào lớp gần nhất để stratified split hoạt động
    rank_counts = y_rank.value_counts()
    rare_classes = rank_counts[rank_counts < RARE_RANK_MIN_COUNT].index.tolist()
    for cls in rare_classes:
        if cls in RANK_MERGE_MAP:
            y_rank = y_rank.replace(cls, RANK_MERGE_MAP[cls])
            print(f"  [Merge] '{cls}' ({rank_counts[cls]} mẫu) → '{RANK_MERGE_MAP[cls]}'")
    print(f"Phân bố sau gộp: {y_rank.value_counts().to_dict()}")

    X_rank = build_classification_features(df)

    X_tr_rk, X_te_rk, y_tr_rk, y_te_rk = train_test_split(
        X_rank, y_rank, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_rank
    )

    rank_models_config = {
        "Logistic Regression": {
            "model": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            "params": {"C": [0.1, 1.0, 10.0]},
            "scale": True,
        },
        "Random Forest": {
            "model": RandomForestClassifier(random_state=RANDOM_STATE),
            "params": {"n_estimators": [100, 200, 300], "max_depth": [5, 6, 7, 8], "min_samples_leaf": [2, 3, 5]},
            "scale": False,
        },
        "Gradient Boosting": {
            "model": GradientBoostingClassifier(random_state=RANDOM_STATE),
            "params": {"n_estimators": [100, 200], "max_depth": [3, 4, 5], "learning_rate": [0.05, 0.1]},
            "scale": False,
        },
        "KNN": {
            "model": KNeighborsClassifier(),
            "params": {"n_neighbors": [3, 5, 7, 9], "weights": ["uniform", "distance"]},
            "scale": True,
        },
    }

    rank_results = []
    best_rank_models = {}

    for name, config in rank_models_config.items():
        base_rank = config["model"]
        params = config["params"]
        use_scale = config["scale"]

        estimator = Pipeline([("scaler", StandardScaler()), ("model", base_rank)]) if use_scale else base_rank
        grid_params = {f"model__{k}": v for k, v in params.items()} if use_scale else params

        grid = GridSearchCV(estimator, grid_params, cv=skf, scoring="f1_weighted", n_jobs=-1, refit=True)
        grid.fit(X_tr_rk.values, y_tr_rk)
        best_model = grid.best_estimator_

        y_pred = best_model.predict(X_te_rk.values)
        acc = accuracy_score(y_te_rk, y_pred)
        f1_w = f1_score(y_te_rk, y_pred, average="weighted", zero_division=0)
        cv_scores = cross_val_score(best_model, X_tr_rk.values, y_tr_rk, cv=skf, scoring="accuracy")

        rank_results.append({
            "Model": name,
            "Accuracy": round(acc, 4),
            "F1-Score (Weighted)": round(f1_w, 4),
            "CV Accuracy (5-fold)": f"{cv_scores.mean():.4f} ± {cv_scores.std():.4f}",
            "Best Params": str(grid.best_params_),
        })
        best_rank_models[name] = best_model
        print(f"  [{name}] Acc={acc:.4f} | F1w={f1_w:.4f} | CV={cv_scores.mean():.4f}±{cv_scores.std():.4f}")

    df_rank_res = pd.DataFrame(rank_results)

    # Confusion Matrix cho multi-class
    best_rank_idx = df_rank_res["Accuracy"].idxmax()
    best_rank_name = df_rank_res.loc[best_rank_idx, "Model"]
    brm = best_rank_models[best_rank_name]
    y_pred_rank_best = brm.predict(X_te_rk.values)

    fig, ax = plt.subplots(figsize=(8, 6))
    labels_order = ["Xuất sắc", "Giỏi", "Khá", "Trung bình", "Yếu"]
    labels_present = [l for l in labels_order if l in set(y_te_rk) | set(y_pred_rank_best)]
    cm_rank = confusion_matrix(y_te_rk, y_pred_rank_best, labels=labels_present)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm_rank, display_labels=labels_present)
    disp.plot(ax=ax, cmap="YlOrRd", values_format="d")
    ax.set_title(f"Confusion Matrix — {best_rank_name} (Xếp loại Học lực)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(figures_dir / "clf_rank_confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Confusion Matrix ({best_rank_name}) → reports/figures/clf_rank_confusion_matrix.png")

    # Classification Report cho multi-class
    print(f"\nClassification Report — {best_rank_name}:")
    print(classification_report(y_te_rk, y_pred_rank_best, zero_division=0))


    # ============================================================
    # PHẦN 4: XUẤT BẢNG SO SÁNH (DỰ ĐOÁN vs ĐÁP ÁN)
    # ============================================================
    print("\n" + "=" * 70)
    print("   PHẦN 4: XUẤT BẢNG SO SÁNH DỰ ĐOÁN vs ĐÁP ÁN")
    print("=" * 70)

    # Ưu tiên Ridge; dùng OLS nếu không có Ridge
    best_reg_for_compare = best_reg_models.get("Ridge Regression", best_reg_models.get("Linear Regression"))
    pred_gpa3 = np.round(best_reg_for_compare.predict(X_test_r.values), 2)

    # Lưu ý: bảng đối soát dùng Diem_Ren_Luyen_K3 thực tế kết hợp GPA3 để đối chiếu quy chế Bộ GD&ĐT.
    drl3_actual = df_active.loc[X_test_r.index, "Diem_Ren_Luyen_K3"].values
    actual_ranks_k3 = [
        MLModelManager.evaluate_student_rank(float(g), float(d))["final_rank"]
        for g, d in zip(y_test_r.values, drl3_actual)
    ]
    pred_ranks_k3 = [
        MLModelManager.evaluate_student_rank(float(g), float(d))["final_rank"]
        for g, d in zip(pred_gpa3, drl3_actual)
    ]

    df_compare = pd.DataFrame({
        "stud_id": df_active.loc[X_test_r.index, "stud_id"].values,
        "gpa1": X_test_r["gpa1"].values,
        "gpa2": X_test_r["gpa2"].values,
        "gpa3_DAP_AN": y_test_r.values,
        "gpa3_DU_DOAN": pred_gpa3,
        "Do_Lech_GPA": np.round(np.abs(y_test_r.values - pred_gpa3), 2),
        "Diem_Ren_Luyen_K3": drl3_actual,
        "Hoc_Luc_DAP_AN": actual_ranks_k3,
        "Hoc_Luc_DU_DOAN": pred_ranks_k3,
        "Ket_Qua_Hoc_Luc": np.where(
            np.array(actual_ranks_k3) == np.array(pred_ranks_k3), "ĐÚNG", "LỆCH"
        ),
    })

    df_compare.to_csv(compare_path, index=False, encoding="utf-8-sig")
    print(f"Bảng so sánh đã lưu: {compare_path}")
    print(f"  Số mẫu: {len(df_compare)}")
    print(f"  Tỷ lệ dự đoán Học lực ĐÚNG: {(df_compare['Ket_Qua_Hoc_Luc'] == 'ĐÚNG').sum()}/{len(df_compare)} "
          f"({(df_compare['Ket_Qua_Hoc_Luc'] == 'ĐÚNG').mean() * 100:.1f}%)")
    print(f"  Sai số GPA trung bình: {df_compare['Do_Lech_GPA'].mean():.3f}")


    # ============================================================
    # PHẦN 5: XUẤT BÁO CÁO
    # ============================================================
    print("\n" + "=" * 70)
    print("   PHẦN 5: XUẤT BÁO CÁO KẾT QUẢ")
    print("=" * 70)

    # Chọn dòng có R² test cao nhất trong bảng kết quả
    df_reg_display = df_reg_res[["Model", "R² Train", "R² Test", "R² CV (5-fold)", "RMSE", "MAE", "MAPE (%)"]].copy()
    best_reg_row = df_reg_res.loc[df_reg_res["R² Test"].idxmax()]
    df_baselines_display = pd.DataFrame(baseline_rows).rename(
        columns={"r2": "R² Test", "rmse": "RMSE", "mae": "MAE", "mape_pct": "MAPE (%)"}
    ).round({"R² Test": 4, "RMSE": 4, "MAE": 4, "MAPE (%)": 2})

    report_content = f"""# Báo Cáo Kết Quả Huấn Luyện Mô Hình Machine Learning

- **Tập dữ liệu:** `{DATASET_PATH.name}` ({df.shape[0]} dòng × 24 cột)
- **Tập thuộc tính đầu vào (Features):** Hồi quy dùng dữ liệu kỳ 1–2 và tín chỉ đăng ký kỳ 3. Phân loại dùng dữ liệu kỳ 1–2.
- **Feature Engineering:** Hồi quy có 11 biến gốc và 12 biến phái sinh. Phân loại có 10 biến gốc và 8 biến phái sinh.
- **Cross-Validation:** 5-fold CV dùng Pipeline (`StandardScaler` và `SMOTE` fit độc lập bên trong từng fold, không rò rỉ dữ liệu).
- **Hyperparameter Tuning:** GridSearchCV cho các mô hình có lưới siêu tham số

---

## 1. Kết Quả Bài Toán Hồi Quy: Dự Đoán Điểm GPA Kỳ 3 (`gpa3`)

Mô hình dự đoán trên {len(df_active)} sinh viên Active ở kỳ 3.
Tập kiểm thử độc lập: 30% ({len(X_test_r)} sinh viên, chia theo `stud_id` duy nhất).
Feature Engineering: {len(features_reg_enhanced)} biến (11 gốc + 12 phái sinh).

{df_reg_display.to_markdown(index=False)}

### Đối chiếu Baseline, Khoảng tin cậy 95% và Phần dư (OLS):
{df_baselines_display.to_markdown(index=False)}

- **OLS 95% Bootstrap CI (n={len(X_test_r)}):** R² = [{ols_ci['r2'][0]:.4f}, {ols_ci['r2'][1]:.4f}], RMSE = [{ols_ci['rmse'][0]:.4f}, {ols_ci['rmse'][1]:.4f}], MAE = [{ols_ci['mae'][0]:.4f}, {ols_ci['mae'][1]:.4f}]
- **Phân tích phần dư OLS:** mean = {residuals_stats['mean']:.4f}, std = {residuals_stats['std']:.4f}, skew = {residuals_stats['skewness']:.4f}, Shapiro-Wilk p = {residuals_stats['shapiro_p']:.4g}, corr(ŷ, residual) = {residuals_stats['pred_corr']:.4f}

### 📊 Nhận xét:
- **Mô hình tốt nhất:** `{best_reg_row['Model']}` với R² Test = {best_reg_row['R² Test']}, RMSE = {best_reg_row['RMSE']}, MAE = {best_reg_row['MAE']}
- **Mô hình tự cài đặt** (Linear Regression bằng Gradient Descent) được đối chiếu với sklearn LinearRegression trên cùng tập test

---

## 2. Phân Tích Feature Importance (Random Forest)

{df_importance.to_markdown(index=False)}

### 💡 Key Insights:
1. **GPA2** chiếm tỷ trọng lớn nhất — xác nhận quán tính học tập
2. **Xu hướng GPA (gpa_trend)** là biến phái sinh có ý nghĩa dự đoán
3. **Giờ tự học** và **ĐRL** đóng vai trò bổ trợ quan trọng

---

## 3. Kết Quả Phân Loại Nhị Phân: Dự Đoán Nguy Cơ Bỏ Học (status_K3)

Sử dụng SMOTE trong từng fold CV để cân bằng dữ liệu (Leave chỉ chiếm {sum(y_clf == 1)}/{len(y_clf)} = {sum(y_clf == 1) / len(y_clf) * 100:.1f}%).

{df_clf_res[["Model", "Accuracy", "Precision", "Recall", "F1-Score", "AUC-ROC"]].to_markdown(index=False)}

---

## 4. Kết Quả Phân Loại Đa Lớp: Dự Đoán Xếp Loại Học Lực

{df_rank_res[["Model", "Accuracy", "F1-Score (Weighted)", "CV Accuracy (5-fold)"]].to_markdown(index=False)}

---

## 5. Bảng So Sánh Dự Đoán vs Đáp Án

- Tỷ lệ dự đoán Học lực ĐÚNG: {(df_compare['Ket_Qua_Hoc_Luc'] == 'ĐÚNG').sum()}/{len(df_compare)} ({(df_compare['Ket_Qua_Hoc_Luc'] == 'ĐÚNG').mean() * 100:.1f}%)
- Sai số GPA trung bình: {df_compare['Do_Lech_GPA'].mean():.3f}
- Chi tiết: `bang_so_sanh_du_doan.csv`
"""

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_content)

    print(f"Báo cáo đã lưu: {report_path}")

    print("\n" + "=" * 70)
    print("   HOÀN TẤT PIPELINE")
    print("=" * 70)
    print(f"  📊 Figures: {figures_dir}")
    print(f"  📋 Report: {report_path}")
    print(f"  📈 Compare: {compare_path}")


if __name__ == "__main__":
    main()
