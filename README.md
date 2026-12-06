# 🎓 Student Performance Prediction & Academic Early Warning System

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" />
  <img src="https://img.shields.io/badge/FastAPI-0.100%2B-009688?style=for-the-badge&logo=fastapi&logoColor=white" />
  <img src="https://img.shields.io/badge/Tests-unittest-brightgreen?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Developer-ddloi-58A6FF?style=for-the-badge&logo=github&logoColor=white" />
</p>

<p align="center">
  A machine learning pipeline and interactive web platform for forecasting Semester 3 academic outcomes ($GPA_3$) and identifying early student dropout risks, engineered by <strong>Đặng Đại Lợi (<a href="https://github.com/ddloi">@ddloi</a>)</strong>.
</p>

---

## 📌 Executive Summary

Predicting student academic progression and retention is a cornerstone challenge in higher education analytics. This system builds a multi-dimensional student feature store (Academic Performance, Learning Behaviors, Credits Completed, Discipline Scores) to:
1. **Predict Semester 3 GPA ($GPA_3$)** using self-implemented Gradient Descent & OLS Linear Regression.
2. **Estimate Academic Rank** (Xuất sắc, Giỏi, Khá, Trung bình) and compare predictions with stored test records.
3. **Trigger Early Academic Warnings** for students at risk of probation or dropout after Semester 2.
4. **Validate Dataset Consistency** with 12 checks for structure, semester states, formulas, and a declared feature list. These checks alone do not establish that the full training pipeline is free of data leakage.

---

## 📊 Scientific Figures & Analytical Showcase

### 1. Actual vs. Predicted GPA Comparison
<p align="center">
  <img src="reports/figures/lr_actual_vs_predicted_comparison.png" alt="Actual vs Predicted Comparison" width="90%" />
  <br/>
  <em>Figure 1: Actual and predicted Semester 3 GPA. Stored OLS test results: $R^2 = 0.2817$, $\text{MAE} = 0.1730$; see reports/model_training_results.md.</em>
</p>

### 2. Multi-Dimensional Correlation Matrix
<p align="center">
  <img src="reports/figures/eda_correlation_heatmap.png" alt="Correlation Heatmap" width="90%" />
  <br/>
  <em>Figure 2: Heatmap matrix illustrating correlation between study hours, attendance, prior semester GPAs, and Semester 3 performance.</em>
</p>

### 3. Classification Confusion Matrix & Loss Convergence
<div align="center">
  <table>
    <tr>
      <td align="center"><strong>Academic Rank Classification</strong></td>
      <td align="center"><strong>Scratch GD Loss Convergence</strong></td>
    </tr>
    <tr>
      <td><img src="reports/figures/clf_rank_confusion_matrix.png" alt="Rank Confusion Matrix" width="420" /></td>
      <td><img src="reports/figures/scratch_lr_loss_curve.png" alt="Loss Curve" width="420" /></td>
    </tr>
  </table>
</div>

---

## 🔬 Experimental Results & Benchmark

### 1. Stored Regression Results (969 Active K3, 291 Test Rows)

Stored regression results from [reports/model_training_results.md](reports/model_training_results.md) (evaluated on 30% holdout = 291 distinct `stud_id` rows from 969 Active K3 students, 23 features = 11 base + 12 derived):

| Model | R² Train | R² Test | R² CV (5-fold) | RMSE | MAE | MAPE (%) |
| :--- | ---: | ---: | :--- | ---: | ---: | ---: |
| Self-Implemented LR (GD) | 0.3507 | 0.2486 | Chưa tính riêng | 0.2333 | 0.1744 | 5.03 |
| Linear Regression (sklearn OLS) | 0.3569 | 0.2817 | 0.3123 ± 0.0722 | 0.2281 | 0.1730 | 4.97 |
| Ridge Regression | 0.3521 | 0.2603 | 0.3161 ± 0.0677 | 0.2315 | 0.1736 | 5.00 |
| Lasso Regression | 0.3524 | 0.2765 | 0.3212 ± 0.0686 | 0.2289 | 0.1717 | 4.95 |
| ElasticNet | 0.3527 | 0.2759 | 0.3209 ± 0.0690 | 0.2290 | 0.1717 | 4.95 |
| Decision Tree | 0.3819 | 0.2309 | 0.2761 ± 0.0927 | 0.2360 | 0.1748 | 5.05 |
| **Random Forest** (best stored R² Test) | **0.4752** | **0.2838** | 0.3024 ± 0.0856 | **0.2278** | **0.1724** | **4.97** |
| Gradient Boosting | 0.5258 | 0.2122 | 0.3021 ± 0.0793 | 0.2389 | 0.1788 | 5.15 |
| SVR | 0.3667 | 0.2637 | 0.2495 ± 0.0543 | 0.2310 | 0.1751 | 5.06 |
| XGBoost | 0.5033 | 0.2509 | 0.3086 ± 0.0799 | 0.2330 | 0.1759 | 5.06 |

The current [artifacts/predictions/bang_so_sanh_du_doan.csv](artifacts/predictions/bang_so_sanh_du_doan.csv) contains **269/291 correct rank comparisons (92.4%)**, with mean GPA error **0.174**. These comparisons combine predicted `gpa3` with actual `Diem_Ren_Luyen_K3`, separate from the pre-semester classification metrics below. The dashboard reads the CSV for its validation table and the training report for model metrics. Live predictions use `artifacts/models/trained_models.joblib`, which is not re-evaluated automatically when the page loads.

#### Baseline Context, Confidence Intervals & Residual Audit (Why R² ≈ 0.28)

Evaluated on the same 291-student test split:

| Baseline / Model | R² Test | RMSE | MAE |
| :--- | ---: | ---: | ---: |
| Mean GPA3 predictor (`DummyRegressor`) | -0.0017 | 0.2694 | 0.2143 |
| Direct GPA2 (`ŷ = gpa2`) | -3.6607 | 0.5811 | 0.2514 |
| 1-Feature `LinearRegression(gpa2)` | 0.0945 | 0.2561 | 0.1999 |
| 11-Base-Feature OLS | 0.2066 | 0.2397 | 0.1871 |
| **23-Feature OLS (sklearn)** | **0.2817** | **0.2281** | **0.1730** |

- **Why `R²` is modest (~0.28):** 900 of 1,000 rows are multivariate-normal synthetic samples around the 97 active raw records with intrinsic noise, limiting explainable variance. Direct `ŷ = gpa2` scores `-3.6607` because students on Semester 2 leave (`gpa2 = 0.0`) who return Active in Semester 3 distort unscaled persistence; the 23-feature OLS model lifts R² from `0.0945` (`1-var gpa2`) to `0.2817`.
- **95% Bootstrap CI (n=291, OLS):** R² = `[0.1355, 0.3867]`, RMSE = `[0.2008, 0.2609]`, MAE = `[0.1575, 0.1906]`.
- **Residual diagnostics (OLS test):** mean = `0.0087`, std = `0.2280`, skewness = `-0.8200`, Shapiro-Wilk `p = 3.73e-07` (left-skewed tail), `corr(ŷ, residual) = -0.1151`.
- **Collinearity note:** The 23 engineered features have matrix rank `15/23` (8 exact linear combinations such as `gpa_trend`, `gpa_avg`, `credits_total_k12`), so 5,000-step GD stops at R² `0.2486` while converging within `1e-4` of OLS on full-rank base features.

### 2. Stored Classification Results (Leave Warning & Academic Rank)

From [reports/model_training_results.md](reports/model_training_results.md) Sections 3 and 4 (18 Semester 1–2 features; `status_K3 == "Leave"` is 31/1000 = 3.1%):

**Binary Leave Warning (`status_K3`):**

| Model | Accuracy | Precision | Recall | F1-Score | AUC-ROC |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.6633 | 0.0306 | 0.3333 | 0.0561 | 0.4773 |
| Random Forest | 0.7867 | 0.0339 | 0.2222 | 0.0588 | 0.5178 |
| Gradient Boosting | 0.9700 | 0.5000 | 0.2222 | 0.3077 | 0.5514 |
| KNN | 0.8433 | 0.0250 | 0.1111 | 0.0408 | 0.5153 |
| SVM | 0.9333 | 0.0769 | 0.1111 | 0.0909 | 0.4576 |
| XGBoost | 0.9200 | 0.1053 | 0.2222 | 0.1429 | 0.5292 |

> **Methodological caveat:** In `scripts/generate_dataset.py`, synthetic `Leave` labels are drawn via `rand < 0.04` independently of Semester 1–2 grades, so AUC-ROC hovers near chance (`0.46–0.55`). Moreover, the stored report fit `StandardScaler`/`SMOTE` before CV splits (updating `scripts/train_models.py` to fold-isolated `ImbPipeline` yields `Gradient Boosting` Precision `0.0323`, Recall `0.2222`, F1 `0.0563`, AUC `0.5997`). In the cached web artifact (`trained_models.joblib`), the unresampled `GradientBoostingClassifier` predicts all test samples as Active (`Precision = 0.0`, `Recall = 0.0`), while the demo rule heuristic (`_evaluate_leave_risk`) achieves `Precision = 0.3333` (`1/3`), `Recall = 0.1111` (`1/9`), `F1 = 0.1667` on the 300-row split.

**Multi-Class Academic Rank (`Xep_Loai_Hoc_Luc`):**

| Model | Accuracy | F1-Score (Weighted) | CV Accuracy (5-fold) |
| :--- | ---: | ---: | :--- |
| **Logistic Regression** | **0.8200** | **0.8198** | 0.8571 ± 0.0412 |
| Random Forest | 0.8100 | 0.8095 | 0.8571 ± 0.0416 |
| Gradient Boosting | 0.8100 | 0.8098 | 0.8486 ± 0.0382 |
| KNN | 0.7733 | 0.7641 | 0.8243 ± 0.0224 |

### 3. ⚖️ Linear Regression: Self-Implemented (Scratch) vs. Scikit-Learn

To satisfy academic defense and rigorous algorithmic verification, the system provides a side-by-side comparison between **handcrafted implementations** and the industry-standard **Scikit-Learn** library:

<p align="center">
  <img src="reports/figures/so_sanh_linear_regression.png" alt="So sánh Linear Regression Thủ công vs Thư viện" width="95%" />
  <br/>
  <em>Figure 4: Scatter alignment between Scratch GD vs. Sklearn predictions (left) and top feature coefficient weights comparison (right).</em>
</p>

| Model | R² Train | R² Test | RMSE | MAE | MAPE | Bias |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch Gradient Descent | 0.3507 | 0.2486 | 0.2333 | 0.1744 | 5.03% | 3.5733 |
| Manual OLS (pseudoinverse) | 0.3569 | 0.2817 | 0.2281 | 0.1730 | 4.97% | 3.5733 |
| Scikit-Learn OLS | 0.3569 | 0.2817 | 0.2281 | 0.1730 | 4.97% | 3.5733 |

The comparison script reproduces these values on the same 291 test rows. The two OLS implementations agree at the precision shown.

---

## 🗂️ Project Structure

```text
student-performance-prediction/
├── student_performance/          # Application package
│   ├── api.py                   # HTTP routes, Pydantic validation and error handlers
│   ├── config.py                # Shared domain bounds, hyperparameters and thresholds
│   ├── engine.py                # Lazy cache loading and inference
│   ├── evaluation.py            # Baselines, bootstrap CIs, residual and warning metrics
│   ├── features.py              # Shared batch and single-student features
│   ├── models.py                # Shared GD and manual OLS estimators
│   ├── paths.py                 # Paths anchored to the project root
│   └── cli.py                   # Local launcher; __main__.py enables -m
├── scripts/                     # Explicit dataset, experiment and report commands
│   ├── generate_dataset.py
│   ├── train_models.py          # Supports --output-dir for non-destructive runs
│   ├── compare_linear_regression.py
│   ├── plots.py                 # EDA plot functions
│   └── generate_report.py
├── tests/                       # Dataset, feature/model, API and structure tests
├── data/
│   ├── raw/simul_combined_lab.csv
│   └── processed/student_dataset_1000.csv
├── artifacts/
│   ├── models/trained_models.joblib
│   └── predictions/bang_so_sanh_du_doan.csv
├── reports/
│   ├── figures/                 # Saved research plots
│   ├── model_training_results.md
│   └── Nhom5_…_Linear_Regression.docx
├── static/                      # HTML, CSS, JavaScript and local Chart.js
├── docs/architecture.md         # Responsibilities and artifact lifecycle
├── app.py                       # Compatibility for uvicorn app:app
├── model_engine.py              # Compatibility for older saved model classes
├── run_app.py                   # Compatibility launcher
├── run_app.bat                  # Windows launcher
├── requirements.txt
├── requirements-dev.txt
└── PRODUCT.md                   # Product and UX context
```

`__init__.py` files make the application, scripts and tests importable packages. Local logs and scratch files belong in ignored `work/`; `.pipeline/` contains historical project review metadata. See [architecture and artifact lifecycle](docs/architecture.md) for ownership and update rules.

---

## 🚀 Run the Demo

Run these commands from the project root. Python 3.10 or later is required.

```bash
git clone https://github.com/ddloi/student-performance-prediction.git
cd student-performance-prediction
python -m pip install -r requirements.txt
python -m student_performance
```

On Windows, `run_app.bat` is also available. The launcher opens [http://127.0.0.1:8000](http://127.0.0.1:8000). Use `--port 8765 --no-browser` to select another port without opening a browser. The older `python run_app.py` launcher remains compatible.

To start only the server:

```bash
python -m uvicorn student_performance.api:app --host 127.0.0.1 --port 8000
```

The older `python -m uvicorn app:app` entry remains compatible. Filesystem paths are resolved from `student_performance.paths`, independently of the current working directory; Python still needs to be able to import the package when launching it.

Luồng chính: chọn mẫu hoặc nhập dữ liệu hai học kỳ → dự đoán kỳ 3 → xem so sánh mô hình. Trong tập kiểm chứng, tìm/lọc sinh viên rồi chọn **Thử** để nạp dữ liệu vào form. Trang báo cáo cung cấp file Word và CSV. Giao diện hỗ trợ bàn phím, màn hình nhỏ và sử dụng thư viện biểu đồ lưu nội bộ.

## 🧪 Validate the Project

```bash
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
```

Run only the dataset checks or API tests:

```bash
python -m tests.test_dataset
python -m unittest tests.test_api -v
```

The dataset suite covers 12 consistency rules. The feature/model, evaluation, API, and structure suites check GD-to-OLS convergence, feature contracts without future leakage, input bounds/non-finite rejection (`422`), pagination, downloads, and zero-valued inputs. Tests verify functionality and selected data invariants; they do not make synthetic data suitable for real student decisions. Use the test output for the current pass count.

## 🔬 Reproduce Data, Experiments and Reports

These commands can overwrite their corresponding generated files unless `--output-dir` is supplied. Importing the script modules does not run their workflows.

| Command | Input | Generated output |
| :--- | :--- | :--- |
| `python -m scripts.generate_dataset` | `data/raw/simul_combined_lab.csv` | `data/processed/student_dataset_1000.csv` |
| `python -m scripts.train_models [--output-dir DIR]` | Processed dataset | `reports/model_training_results.md`, `reports/figures/*.png`, `artifacts/predictions/bang_so_sanh_du_doan.csv` |
| `python -m scripts.compare_linear_regression [--output-dir DIR]` | Processed dataset | `reports/figures/so_sanh_linear_regression.png` |
| `python -m scripts.generate_report` | Research plots and the older report template | `work/BaoCao_DoAn_HocMay_Nhap.docx` |

The full experiment script and the web inference engine have separate training paths. Running `scripts.train_models` produces evaluation artifacts; it does **not** refresh the web model cache. To rebuild that cache explicitly:

```bash
python -m student_performance.engine --retrain
```

Restart the web server after rebuilding the cache. Changing the processed dataset or regenerating a report also does not automatically synchronize all artifacts. Keep the model cache, prediction CSV, saved metrics and Word report aligned deliberately when repeating an experiment. The `/api/models-summary` endpoint reads the saved experiment report. The Word download serves the reviewed 1,000-sample report at `reports/Nhom5_Dự_đoán_kết_quả_học_tập_của_sinh_viên_bằng_Linear_Regression.docx`.

---

## 👨‍💻 Author & Contact

- **Developer:** Đặng Đại Lợi
- **GitHub:** [@ddloi](https://github.com/ddloi)
- **Email:** [dangdailoi732006@gmail.com](mailto:dangdailoi732006@gmail.com)
- **LinkedIn:** [ddloi](https://www.linkedin.com/in/ddloi)
- **University:** HUFLIT (Ho Chi Minh City University of Foreign Languages & Information Technology)
