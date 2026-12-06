"""
Script so sánh chi tiết giữa Linear Regression Tự Cài Đặt (Thủ Công)
và Linear Regression từ Thư Viện Scikit-Learn.
====================================================================
Dùng để trình bày, đối chiếu và trả lời phản biện với Giảng viên.

Cách chạy:
    python -m scripts.compare_linear_regression
"""


def main(argv: list[str] | None = None) -> None:
    """Run this command explicitly; importing the module does not create artifacts."""
    import argparse
    import sys
    import time
    from pathlib import Path
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LinearRegression as SklearnLinearRegression
    from sklearn.metrics import (
        r2_score,
        mean_squared_error,
        mean_absolute_error,
        mean_absolute_percentage_error,
    )

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="So sánh Linear Regression thủ công và scikit-learn OLS.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Thư mục xuất biểu đồ tùy chọn (mặc định ghi vào reports/figures).",
    )
    args = parser.parse_args(argv)

    from student_performance.config import (
        RANDOM_STATE,
        SCRATCH_LEARNING_RATE,
        SCRATCH_N_ITERATIONS,
        TEST_SIZE,
    )
    from student_performance.evaluation import (
        analyze_residuals,
        bootstrap_regression_ci,
        evaluate_regression_baselines,
        validate_student_split_integrity,
    )
    from student_performance.paths import DATASET_PATH, FIGURES_DIR, PROJECT_ROOT as BASE_DIR

    figures_dir = Path(args.output_dir) if args.output_dir is not None else FIGURES_DIR
    figures_dir.mkdir(parents=True, exist_ok=True)


    # ====================================================================
    # 1. CÀI ĐẶT THỦ CÔNG (SCRATCH / MANUAL IMPLEMENTATION)
    # ====================================================================
    from student_performance.models import LinearRegressionManual
    from student_performance.features import build_regression_features

    # ====================================================================
    # 2. CHUẨN BỊ DỮ LIỆU
    # ====================================================================
    print("=" * 75)
    print("     SO SÁNH ĐỐI CHIẾU: LINEAR REGRESSION THỦ CÔNG vs THƯ VIỆN")
    print("=" * 75)

    df = pd.read_csv(DATASET_PATH)
    validate_student_split_integrity(df)

    # Lọc các sinh viên còn học ở kỳ 3
    df_reg = df[df["status_K3"] == "Active"].copy()

    # Feature Engineering
    features_base = [
        "gpa1", "gpa2", "Tin_Chi_K1", "Tin_Chi_K2", "Tin_Chi_K3",
        "Diem_Ren_Luyen_K1", "Diem_Ren_Luyen_K2",
        "So_Gio_Tu_Hoc_K1", "So_Gio_Tu_Hoc_K2",
        "So_Lan_Tham_Gia_HD_K1", "So_Lan_Tham_Gia_HD_K2",
    ]
    engineered = build_regression_features(df_reg)

    features_reg = features_base + [
        "gpa_trend", "gpa_avg", "study_hours_avg", "study_trend",
        "drl_avg", "drl_trend", "activity_total", "credits_total_k12",
        "gpa1_x_gpa2", "gpa2_sq", "gpa_trend_x_hours", "gpa2_x_drl"
    ]

    X = engineered[features_reg].copy()
    # Preserve the standalone comparison script's historical unscaled interaction.
    X["gpa2_x_drl"] = df_reg["gpa2"] * engineered["drl_avg"]
    y = df_reg["gpa3"].copy()

    # Chia tập Train / Test cố định theo sinh viên (70% Train, 30% Test, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    # Chuẩn hóa dữ liệu bằng StandardScaler (fit chỉ trên Train)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    y_train_arr = y_train.values
    y_test_arr = y_test.values

    # ====================================================================
    # 3. HUẤN LUYỆN 3 MÔ HÌNH ĐỐI CHIẾU
    # ====================================================================
    # Mô hình 1: Thủ công - Gradient Descent
    t0 = time.perf_counter()
    model_manual_gd = LinearRegressionManual(
        method="gd",
        learning_rate=SCRATCH_LEARNING_RATE,
        n_iterations=SCRATCH_N_ITERATIONS,
    )
    model_manual_gd.fit(X_train_scaled, y_train_arr)
    t_gd = time.perf_counter() - t0

    # Mô hình 2: Thủ công - Normal Equation (Nghiệm giải tích OLS)
    t0 = time.perf_counter()
    model_manual_ne = LinearRegressionManual(method="normal_equation")
    model_manual_ne.fit(X_train_scaled, y_train_arr)
    t_ne = time.perf_counter() - t0

    # Mô hình 3: Thư viện Scikit-Learn LinearRegression
    t0 = time.perf_counter()
    model_sklearn = SklearnLinearRegression()
    model_sklearn.fit(X_train_scaled, y_train_arr)
    t_sk = time.perf_counter() - t0

    # ====================================================================
    # 4. ĐÁNH GIÁ VÀ TỔNG HỢP KẾT QUẢ
    # ====================================================================
    models = {
        "1. Thủ công (Gradient Descent)": (model_manual_gd, t_gd),
        "2. Thủ công (Normal Equation)": (model_manual_ne, t_ne),
        "3. Thư viện (Scikit-Learn OLS)": (model_sklearn, t_sk),
    }

    results = []
    preds_test = {}

    for name, (m, fit_time) in models.items():
        pred_tr = m.predict(X_train_scaled)
        pred_te = m.predict(X_test_scaled)
        preds_test[name] = pred_te

        r2_tr = r2_score(y_train_arr, pred_tr)
        r2_te = r2_score(y_test_arr, pred_te)
        rmse = np.sqrt(mean_squared_error(y_test_arr, pred_te))
        mae = mean_absolute_error(y_test_arr, pred_te)
        mape = mean_absolute_percentage_error(y_test_arr, pred_te) * 100

        results.append({
            "Mô hình": name,
            "R² Train": round(r2_tr, 4),
            "R² Test": round(r2_te, 4),
            "RMSE": round(rmse, 4),
            "MAE": round(mae, 4),
            "MAPE (%)": round(mape, 2),
            "Thời gian fit (s)": f"{fit_time * 1000:.2f} ms",
            "Bias (Intercept)": round(float(m.bias if hasattr(m, "bias") else m.intercept_), 4),
        })

    df_comparison = pd.DataFrame(results)

    print("\n[BẢNG 1] ĐỐI CHIẾU CHỈ SỐ ĐÁNH GIÁ (PERFORMANCE METRICS):")
    print("-" * 75)
    print(df_comparison.to_string(index=False))
    print("-" * 75)

    # ====================================================================
    # 5. SO SÁNH TRỌNG SỐ (WEIGHTS / COEFFICIENTS)
    # ====================================================================
    w_gd = model_manual_gd.weights
    w_ne = model_manual_ne.weights
    w_sk = model_sklearn.coef_

    df_weights = pd.DataFrame({
        "Thuộc tính (Feature)": features_reg,
        "W_Thủ công (GD)": np.round(w_gd, 4),
        "W_Thủ công (Normal Eq)": np.round(w_ne, 4),
        "W_Sklearn (Thư viện)": np.round(w_sk, 4),
        "Độ lệch (|GD - Sklearn|)": np.round(np.abs(w_gd - w_sk), 4),
    })

    print("\n[BẢNG 2] ĐỐI CHIẾU CÁC TRỌNG SỐ W (COEFFICIENTS) CỦA CÁC ĐẶC TRƯNG:")
    print("-" * 75)
    print(df_weights.head(10).to_string(index=False))
    print("... (hiển thị 10/23 đặc trưng đầu tiên)")
    print("-" * 75)

    # ====================================================================
    # 6. DỰ ĐOÁN THỰC TẾ TRÊN 5 SINH VIÊN TẬP TEST
    # ====================================================================
    sample_indices = [0, 5, 10, 15, 20]
    df_samples = pd.DataFrame({
        "Sinh viên (#)": [f"SV_{idx+1}" for idx in sample_indices],
        "Điểm thực tế (y)": np.round(y_test_arr[sample_indices], 2),
        "Dự đoán GD (Thủ công)": np.round(preds_test["1. Thủ công (Gradient Descent)"][sample_indices], 2),
        "Dự đoán Sklearn (Thư viện)": np.round(preds_test["3. Thư viện (Scikit-Learn OLS)"][sample_indices], 2),
        "Lệch (Thủ công vs Thư viện)": np.round(
            np.abs(preds_test["1. Thủ công (Gradient Descent)"][sample_indices] - preds_test["3. Thư viện (Scikit-Learn OLS)"][sample_indices]), 4
        ),
    })

    print("\n[BẢNG 3] DỰ ĐOÁN THỰC TẾ TRÊN MỘT SỐ SINH VIÊN (SAMPLE TEST CASES):")
    print("-" * 75)
    print(df_samples.to_string(index=False))
    print("-" * 75)

    # ====================================================================
    # 7. VẼ ĐỒ THỊ TRỰC QUAN HÓA SO SÁNH
    # ====================================================================
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Đồ thị 1: Scatter plot so sánh giá trị dự đoán giữa Thủ công và Thư viện
    ax1 = axes[0]
    ax1.scatter(
        preds_test["3. Thư viện (Scikit-Learn OLS)"],
        preds_test["1. Thủ công (Gradient Descent)"],
        color="#2980b9",
        alpha=0.7,
        edgecolors="white",
        s=50,
        label=f"Dự đoán trên tập Test ({len(X_test)} SV)"
    )
    lims = [
        min(preds_test["3. Thư viện (Scikit-Learn OLS)"].min(), preds_test["1. Thủ công (Gradient Descent)"].min()) - 0.1,
        max(preds_test["3. Thư viện (Scikit-Learn OLS)"].max(), preds_test["1. Thủ công (Gradient Descent)"].max()) + 0.1,
    ]
    ax1.plot(lims, lims, "r--", linewidth=1.5, label="Đường trùng khít y = x (Hoàn hảo)")
    ax1.set_xlabel("Dự đoán bởi Sklearn LinearRegression", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Dự đoán bởi LinearRegression Thủ công (GD)", fontsize=11, fontweight="bold")
    ax1.set_title("Độ Trùng Khớp Dự Đoán: Thủ Công vs Sklearn", fontsize=12, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="upper left")
    ax1.set_xlim(lims)
    ax1.set_ylim(lims)

    # Đồ thị 2: So sánh trọng số của 8 đặc trưng được chọn
    ax2 = axes[1]
    top_features = df_weights.sort_values(by="W_Sklearn (Thư viện)", key=abs, ascending=False).head(8)
    y_pos = np.arange(len(top_features))
    bar_width = 0.35

    ax2.barh(y_pos - bar_width/2, top_features["W_Thủ công (GD)"], bar_width, label="Thủ công (GD)", color="#e67e22")
    ax2.barh(y_pos + bar_width/2, top_features["W_Sklearn (Thư viện)"], bar_width, label="Thư viện (Sklearn)", color="#27ae60")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(top_features["Thuộc tính (Feature)"])
    ax2.set_xlabel("Giá trị Trọng số (Weight Value)", fontsize=11, fontweight="bold")
    ax2.set_title("Đối Chiếu Trọng Số Top 8 Đặc Trưng Hàng Đầu", fontsize=12, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.5, axis="x")
    ax2.legend(loc="lower right")

    plt.tight_layout()
    chart_path = figures_dir / "so_sanh_linear_regression.png"
    plt.savefig(chart_path, dpi=200, bbox_inches="tight")
    plt.close()
    display_path = chart_path.relative_to(BASE_DIR) if chart_path.is_relative_to(BASE_DIR) else chart_path
    print(f"\n[XUẤT ĐỒ THỊ] Biểu đồ đối chiếu đã lưu tại: {display_path}")

    # ====================================================================
    # 8. BASELINE, KHOẢNG TIN CẬY 95%, PHÂN TÍCH PHẦN DƯ & TỔNG KẾT
    # ====================================================================
    baselines = evaluate_regression_baselines(X_train, X_test, y_train_arr, y_test_arr)
    ols_ci = bootstrap_regression_ci(y_test_arr, preds_test["3. Thư viện (Scikit-Learn OLS)"])
    residuals_stats = analyze_residuals(y_test_arr, preds_test["3. Thư viện (Scikit-Learn OLS)"])
    matrix_rank = int(np.linalg.matrix_rank(X_train_scaled))

    print("\n[BẢNG 4] ĐỐI CHIẾU VỚI CÁC BASELINE ĐƠN GIẢN:")
    print("-" * 75)
    print(pd.DataFrame(baselines).round(4).to_string(index=False))
    print("-" * 75)
    print(
        f"OLS 95% Bootstrap CI (n={len(X_test)}): "
        f"R²=[{ols_ci['r2'][0]:.4f}, {ols_ci['r2'][1]:.4f}] | "
        f"RMSE=[{ols_ci['rmse'][0]:.4f}, {ols_ci['rmse'][1]:.4f}] | "
        f"MAE=[{ols_ci['mae'][0]:.4f}, {ols_ci['mae'][1]:.4f}]"
    )
    print(
        f"Phân tích phần dư OLS: mean={residuals_stats['mean']:.4f}, std={residuals_stats['std']:.4f}, "
        f"skew={residuals_stats['skewness']:.4f}, shapiro_p={residuals_stats['shapiro_p']:.4g}, "
        f"corr(ŷ, res)={residuals_stats['pred_corr']:.4f}"
    )

    print("\n" + "=" * 75)
    print("     TỔNG KẾT ĐỐI CHIẾU KHOA HỌC")
    print("=" * 75)
    print(f"""
1. BẢN CHẤT THUẬT TOÁN:
   - Bản Thư viện (Scikit-Learn): Sử dụng phương pháp OLS giải tích (SVD).
   - Bản Thủ công (Gradient Descent): Khởi tạo w=0, cập nhật lặp qua {SCRATCH_N_ITERATIONS} vòng lặp
     với learning_rate={SCRATCH_LEARNING_RATE} theo đạo hàm của hàm mất mát MSE/2.
   - Bản Thủ công (Normal Equation): Dùng giả nghịch đảo cho hệ phương trình chuẩn.
   - Lưu ý đa cộng tuyến: Ma trận đặc trưng 23 cột có hạng tuyến tính {matrix_rank}/{X_train_scaled.shape[1]}
     do chứa 8 tổ hợp tuyến tính phái sinh, nên GD sau {SCRATCH_N_ITERATIONS} bước còn lệch nhẹ trọng số so với OLS.

2. KẾT QUẢ DỰ ĐOÁN:
   - Tập kiểm thử có {len(X_test)} sinh viên (split theo stud_id duy nhất).
   - RMSE của GD là {results[0]["RMSE"]:.4f} và của sklearn OLS là {results[2]["RMSE"]:.4f}.
""")


if __name__ == "__main__":
    main()
