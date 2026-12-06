"""
Web Application Backend — FastAPI Server
========================================
Hệ thống Demo và Kiểm thử Mô hình Machine Learning: Dự đoán Kết quả Học tập Sinh viên
Khoa Công nghệ Thông tin — Trường ĐH Ngoại ngữ - Tin học TP.HCM (HUFLIT)
Mô hình trọng tâm: Linear Regression (Gradient Descent tự cài đặt & scikit-learn OLS)
"""

import logging
import math
from typing import Any, Literal, Optional

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Path, Query, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from .config import (
    ACTIVITIES_MAX,
    ACTIVITIES_MIN,
    ALLOWED_TEST_SAMPLE_FILTERS,
    CREDITS_MAX,
    CREDITS_MIN,
    DEFAULT_API_THIRD_SEMESTER_CREDITS,
    DRL_MAX,
    DRL_MIN,
    GPA_MAX,
    GPA_MIN,
    MODEL_SCRATCH_GD,
    STUDY_HOURS_MAX,
    STUDY_HOURS_MIN,
)
from .engine import MLModelManager, get_engine
from .features import BASE_FEATURES_REG
from .paths import (
    COMPARE_CSV,
    DATASET_PATH as DATASET_CSV,
    FIGURES_DIR,
    REPORT_DOCX,
    STATIC_DIR,
    TRAINING_REPORT_PATH,
)

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Hệ thống Dự đoán Kết quả Học tập Sinh viên",
    description="Demo Đồ án môn Học máy — Trọng tâm: Linear Regression",
    version="1.0.0",
)


def _sanitize_json_value(value: Any) -> Any:
    """Convert non-finite floats (NaN/Inf) so FastAPI error JSON never crashes."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {k: _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_value(v) for v in value]
    return value


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Return clean HTTP 422 even when clients send non-JSON NaN/Infinity floats."""
    sanitized = _sanitize_json_value(exc.errors())
    return JSONResponse(status_code=422, content={"detail": jsonable_encoder(sanitized)})


class StudentInput(BaseModel):
    gpa1: float = Field(..., ge=GPA_MIN, le=GPA_MAX, allow_inf_nan=False, description="GPA kỳ 1 (0.0 - 4.0)")
    Tin_Chi_K1: float = Field(
        ..., ge=CREDITS_MIN, le=CREDITS_MAX, allow_inf_nan=False, description="Số tín chỉ tích lũy K1"
    )
    So_Gio_Tu_Hoc_K1: float = Field(
        ..., ge=STUDY_HOURS_MIN, le=STUDY_HOURS_MAX, allow_inf_nan=False, description="Số giờ tự học/tuần K1"
    )
    So_Lan_Tham_Gia_HD_K1: float = Field(
        ..., ge=ACTIVITIES_MIN, le=ACTIVITIES_MAX, allow_inf_nan=False, description="Số lần tham gia hoạt động K1"
    )
    Diem_Ren_Luyen_K1: float = Field(
        ..., ge=DRL_MIN, le=DRL_MAX, allow_inf_nan=False, description="Điểm rèn luyện K1"
    )

    gpa2: float = Field(..., ge=GPA_MIN, le=GPA_MAX, allow_inf_nan=False, description="GPA kỳ 2 (0.0 - 4.0)")
    Tin_Chi_K2: float = Field(
        ..., ge=CREDITS_MIN, le=CREDITS_MAX, allow_inf_nan=False, description="Số tín chỉ tích lũy K2"
    )
    So_Gio_Tu_Hoc_K2: float = Field(
        ..., ge=STUDY_HOURS_MIN, le=STUDY_HOURS_MAX, allow_inf_nan=False, description="Số giờ tự học/tuần K2"
    )
    So_Lan_Tham_Gia_HD_K2: float = Field(
        ..., ge=ACTIVITIES_MIN, le=ACTIVITIES_MAX, allow_inf_nan=False, description="Số lần tham gia hoạt động K2"
    )
    Diem_Ren_Luyen_K2: float = Field(
        ..., ge=DRL_MIN, le=DRL_MAX, allow_inf_nan=False, description="Điểm rèn luyện K2"
    )

    Tin_Chi_K3: float = Field(
        DEFAULT_API_THIRD_SEMESTER_CREDITS,
        ge=CREDITS_MIN,
        le=CREDITS_MAX,
        allow_inf_nan=False,
        description="Số tín chỉ đăng ký kỳ 3",
    )
    Diem_Ren_Luyen_K3: Optional[float] = Field(
        None,
        ge=DRL_MIN,
        le=DRL_MAX,
        allow_inf_nan=False,
        description="Điểm rèn luyện kỳ 3 dự kiến (tuỳ chọn)",
    )
    selected_model: Literal[
        "Linear Regression (Scratch GD)",
        "Linear Regression (sklearn)",
        "Ridge Regression",
        "Random Forest",
    ] = Field(
        MODEL_SCRATCH_GD,
        description="Mô hình hồi quy được lựa chọn",
    )

    @field_validator(
        "gpa1",
        "Tin_Chi_K1",
        "So_Gio_Tu_Hoc_K1",
        "So_Lan_Tham_Gia_HD_K1",
        "Diem_Ren_Luyen_K1",
        "gpa2",
        "Tin_Chi_K2",
        "So_Gio_Tu_Hoc_K2",
        "So_Lan_Tham_Gia_HD_K2",
        "Diem_Ren_Luyen_K2",
        "Tin_Chi_K3",
        "Diem_Ren_Luyen_K3",
    )
    @classmethod
    def check_finite(cls, value: Optional[float]) -> Optional[float]:
        if value is not None and not math.isfinite(value):
            raise ValueError("Giá trị số phải hữu hạn (không nhận NaN hoặc Infinity).")
        return value


@app.get("/api/health")
def health_check(manager: MLModelManager = Depends(get_engine)) -> dict[str, Any]:
    return {"status": "ok", "models_loaded": manager.is_trained}


@app.post("/api/predict")
def predict_student(
    payload: StudentInput,
    manager: MLModelManager = Depends(get_engine),
) -> dict[str, Any]:
    try:
        data = payload.model_dump() if hasattr(payload, "model_dump") else payload.dict()
        return manager.predict_student(data, selected_model=payload.selected_model)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        logger.exception("Model manager not ready during prediction")
        raise HTTPException(status_code=503, detail="Mô hình chưa sẵn sàng.") from exc
    except Exception as exc:
        logger.exception("Unexpected error during student prediction")
        raise HTTPException(status_code=500, detail="Lỗi nội bộ khi dự đoán kết quả.") from exc


@app.get("/api/equation")
def get_equation(manager: MLModelManager = Depends(get_engine)) -> dict[str, Any]:
    """Lấy phương trình hồi quy và trọng số các đặc trưng."""
    try:
        return manager.get_regression_equation()
    except RuntimeError as exc:
        logger.exception("Model manager not ready when fetching equation")
        raise HTTPException(status_code=503, detail="Mô hình chưa sẵn sàng.") from exc
    except Exception as exc:
        logger.exception("Unexpected error fetching regression equation")
        raise HTTPException(status_code=500, detail="Không thể truy xuất phương trình hồi quy.") from exc


def _training_table(report: str, section: int) -> list[dict[str, str]]:
    """Read a table from the Markdown written by scripts.train_models."""
    body = report.split(f"\n## {section}. ", 1)[1].split("\n## ", 1)[0]
    header, _, *rows = [
        [cell.strip() for cell in line.strip().strip("|").split("|")]
        for line in body.splitlines() if line.startswith("|")
    ]
    if not rows:
        raise ValueError("Bảng kết quả rỗng.")
    return [dict(zip(header, row, strict=True)) for row in rows]


def _read_model_summaries(report: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    regression_types = {
        "Self-Implemented LR (GD)": "Tự cài đặt",
        "Linear Regression": "Thư viện OLS",
        "Ridge Regression": "L2",
        "Lasso Regression": "L1",
        "ElasticNet": "L1 + L2",
        "Random Forest": "Bagging",
        "Gradient Boosting": "Boosting",
        "SVR": "Kernel RBF",
        "XGBoost": "Boosting",
        "Decision Tree": "Cây quyết định",
    }

    regression = []
    for row in _training_table(report, 1):
        name = row["Model"]
        regression.append({
            "model": "Linear Regression (sklearn)" if name == "Linear Regression" else name,
            "is_core": name in {"Self-Implemented LR (GD)", "Linear Regression"},
            "type": regression_types.get(name, "Đối chứng"),
            "r2_train": float(row["R² Train"]),
            "r2_test": float(row["R² Test"]),
            "r2_cv": row["R² CV (5-fold)"],
            "rmse": float(row["RMSE"]),
            "mae": float(row["MAE"]),
            "mape": float(row["MAPE (%)"]),
        })
    rank = [
        {"model": row["Model"], "accuracy": float(row["Accuracy"]),
         "f1_weighted": float(row["F1-Score (Weighted)"]),
         "cv_acc": row["CV Accuracy (5-fold)"]}
        for row in _training_table(report, 4)
    ]
    leave = [
        {"model": row["Model"], "accuracy": float(row["Accuracy"]),
         "precision": float(row["Precision"]), "recall": float(row["Recall"]),
         "f1_score": float(row["F1-Score"]), "auc": float(row["AUC-ROC"])}
        for row in _training_table(report, 3)
    ]
    return regression, rank, leave


@app.get("/api/models-summary")
def get_models_summary() -> dict[str, Any]:
    """Lấy kết quả thực nghiệm đã lưu từ báo cáo huấn luyện."""
    try:
        report = TRAINING_REPORT_PATH.read_text(encoding="utf-8")
        if f"`{DATASET_CSV.name}`" not in report:
            raise ValueError("Báo cáo không khớp dataset hiện tại.")
        regression, rank, leave = _read_model_summaries(report)
    except (OSError, ValueError, IndexError, KeyError) as exc:
        raise HTTPException(status_code=503, detail="Chưa có bảng kết quả phù hợp với dataset.") from exc

    for models, metric in ((rank, "accuracy"), (leave, "f1_score")):
        best = max(models, key=lambda row: row[metric])
        for row in models:
            row["best"] = row is best
    return {"regression": regression, "classification_rank": rank, "classification_leave": leave}


@app.get("/api/test-samples")
def get_test_samples(
    page: int = Query(1, ge=1),
    page_size: int = Query(15, ge=5, le=100),
    filter_result: Optional[str] = Query(None, description="Lọc: ĐÚNG, LỆCH hoặc all"),
    search: Optional[str] = Query(None, description="Tìm theo ID"),
) -> dict[str, Any]:
    """Lấy danh sách dữ liệu kiểm chứng."""
    normalized_filter: Optional[str] = None
    if filter_result is not None:
        normalized_filter = filter_result.strip().lower()
        if normalized_filter not in ALLOWED_TEST_SAMPLE_FILTERS:
            raise HTTPException(
                status_code=422,
                detail="filter_result phải là 'ĐÚNG', 'LỆCH' hoặc 'all'.",
            )

    if not COMPARE_CSV.exists():
        raise HTTPException(status_code=404, detail="File bảng so sánh không tồn tại.")

    df = pd.read_csv(COMPARE_CSV)
    total_records = len(df)
    correct_count = int((df["Ket_Qua_Hoc_Luc"] == "ĐÚNG").sum())
    accuracy_rate = round((correct_count / total_records) * 100, 2) if total_records else 0.0
    avg_mae = round(float(df["Do_Lech_GPA"].mean()), 3) if total_records else 0.0

    filtered_df = df.copy()

    if normalized_filter in {"đúng", "lệch"}:
        filtered_df = filtered_df[filtered_df["Ket_Qua_Hoc_Luc"] == normalized_filter.upper()]

    if search:
        search_str = str(search).strip()
        filtered_df = filtered_df[
            filtered_df["stud_id"].astype(str).str.contains(search_str, regex=False, na=False)
        ]

    total_filtered = len(filtered_df)
    total_pages = max(1, int(np.ceil(total_filtered / page_size)))
    page = min(page, total_pages)
    start_idx = (page - 1) * page_size
    end_idx = start_idx + page_size
    paged_df = filtered_df.iloc[start_idx:end_idx]

    return {
        "summary": {
            "total_test_students": total_records,
            "correct_rank_count": correct_count,
            "rank_accuracy_pct": accuracy_rate,
            "mean_gpa_error": avg_mae,
        },
        "pagination": {
            "page": page,
            "page_size": page_size,
            "total_pages": total_pages,
            "total_filtered": total_filtered,
        },
        "records": paged_df.to_dict(orient="records"),
    }


@app.get("/api/student-detail/{stud_id}")
def get_student_detail(
    stud_id: int = Path(..., ge=1, description="Mã sinh viên (>= 1)"),
) -> dict[str, Any]:
    """Lấy dữ liệu gốc chi tiết của sinh viên từ dataset để nạp vào Form kiểm thử."""
    if not DATASET_CSV.exists():
        raise HTTPException(status_code=404, detail="Không tìm thấy dataset.")
    df = pd.read_csv(DATASET_CSV)
    match = df[df["stud_id"] == stud_id]
    if match.empty:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy sinh viên #{stud_id}.")
    row = match.iloc[0]
    values = {name: float(row[name]) for name in [*BASE_FEATURES_REG, "Diem_Ren_Luyen_K3"]}
    return {"stud_id": int(row["stud_id"]), **values, "actual_gpa3": float(row["gpa3"])}


@app.get("/download/report")
def download_report() -> FileResponse:
    """Tải file Báo cáo Word."""
    if not REPORT_DOCX.exists():
        raise HTTPException(status_code=404, detail="File báo cáo DOCX chưa được tạo.")
    return FileResponse(
        path=REPORT_DOCX,
        filename="BaoCao_DoAn_HocMay_NhomLocLoi.docx",
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )


@app.get("/download/compare-csv")
def download_compare_csv() -> FileResponse:
    """Tải file CSV kết quả so sánh kiểm thử."""
    if not COMPARE_CSV.exists():
        raise HTTPException(status_code=404, detail="File CSV chưa được tạo.")
    return FileResponse(
        path=COMPARE_CSV,
        filename="bang_so_sanh_du_doan.csv",
        media_type="text/csv",
    )


# Mount static and figures
app.mount("/figures", StaticFiles(directory=str(FIGURES_DIR)), name="figures")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
def index():
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        return HTMLResponse("<h1>Loading Web App... Please refresh</h1>")
    return FileResponse(index_file)
