"""
Script train model churn.

Các bước:
1. Đọc data Telco, bỏ customerID + dòng trùng, ép TotalCharges sang số.
2. Chia train/test 80/20, stratify theo Churn để hai tập có cùng tỷ lệ.
3. GridSearchCV 5-fold cho 3 model, thêm Dummy làm mốc so sánh.
4. Lấy model có CV ROC-AUC cao nhất rồi tune ngưỡng phân loại trên out-of-fold.
5. Tính permutation importance để giải thích model.
6. Lưu pipeline + metadata vào models/.

Chạy:
    python scripts/train_model.py --overwrite
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn import set_config
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
TARGET_COLUMN = "Churn"
DECISION_THRESHOLD = 0.50

DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "telco_churn.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "models"

ARTIFACT_FILENAMES = {
    "full_pipeline": "churn_full_pipeline.joblib",
    "raw_feature_names": "raw_feature_names.joblib",
    "reference_values": "reference_values.joblib",
    "model_metadata": "model_metadata.json",
}

ID_COLUMNS = ["customerID"]
CATEGORICAL_COLUMNS = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]
NUMERIC_COLUMNS = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Huấn luyện mô hình churn Telco.")
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Ghi đè artifacts đã tồn tại (mặc định sẽ dừng để tránh mất kết quả cũ).",
    )
    parser.add_argument(
        "--no-export",
        action="store_true",
        help="Chỉ huấn luyện và in kết quả, không ghi artifacts.",
    )
    return parser.parse_args()


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def resolve_path(path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def load_and_clean_data(data_path: Path) -> pd.DataFrame:
    if not data_path.exists():
        raise FileNotFoundError(f"Không tìm thấy dữ liệu huấn luyện: {data_path}")

    df = pd.read_csv(data_path)
    logging.info("Đã đọc %s dòng từ %s", len(df), data_path)

    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Dữ liệu phải có cột mục tiêu '{TARGET_COLUMN}'.")

    df = df.drop(columns=[col for col in ID_COLUMNS if col in df.columns])
    df = df.drop_duplicates().copy()

    # TotalCharges có thể là chuỗi rỗng với khách hàng mới (tenure = 0) nên phải ép sang số
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    before = len(df)
    df = df.dropna(subset=[TARGET_COLUMN]).copy()
    if len(df) != before:
        logging.warning("Đã loại %s dòng thiếu nhãn mục tiêu", before - len(df))

    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(str).str.strip()

    logging.info("Hình dạng dữ liệu sau làm sạch: %s", df.shape)
    logging.info("Tỷ lệ churn tổng thể: %.2f%%", (df[TARGET_COLUMN] == "Yes").mean() * 100)
    return df


def build_preprocessor() -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False, drop="first"),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_COLUMNS),
            ("cat", categorical_pipeline, CATEGORICAL_COLUMNS),
        ],
        remainder="drop",
    )


def build_candidates() -> dict[str, Any]:
    return {
        "Dummy (baseline)": DummyClassifier(strategy="prior"),
        "Logistic Regression": LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=3,
            class_weight="balanced",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "Hist Gradient Boosting": HistGradientBoostingClassifier(
            learning_rate=0.06,
            max_depth=4,
            max_iter=250,
            random_state=RANDOM_STATE,
        ),
    }


def build_search_spaces(preprocessor: ColumnTransformer) -> list[tuple[str, Pipeline, dict[str, list[Any]]]]:
    return [
        (
            "Logistic Regression",
            Pipeline([("preprocess", preprocessor), ("model", LogisticRegression(
                max_iter=3000, class_weight="balanced", random_state=RANDOM_STATE
            ))]),
            {"model__C": [0.05, 0.1, 0.5, 1.0, 3.0]},
        ),
        (
            "Random Forest",
            Pipeline([("preprocess", preprocessor), ("model", RandomForestClassifier(
                n_estimators=300, min_samples_leaf=3, class_weight="balanced",
                n_jobs=-1, random_state=RANDOM_STATE
            ))]),
            {"model__max_depth": [6, 10, None], "model__min_samples_leaf": [1, 3, 5]},
        ),
        (
            "Hist Gradient Boosting",
            Pipeline([("preprocess", preprocessor), ("model", HistGradientBoostingClassifier(
                learning_rate=0.06, max_iter=250, random_state=RANDOM_STATE
            ))]),
            {"model__max_depth": [3, 4, 6], "model__max_iter": [200, 300]},
        ),
    ]


def evaluate(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float = DECISION_THRESHOLD,
) -> dict[str, Any]:
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()

    return {
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "pr_auc": float(average_precision_score(y_test, probabilities)),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
    }


def compare_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[pd.DataFrame, dict[str, Pipeline], dict[str, Any], Pipeline]:
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    rows: list[dict[str, Any]] = []
    fitted: dict[str, Pipeline] = {}
    best_params: dict[str, Any] = {}
    best_pipeline: Pipeline | None = None
    best_score = -np.inf

    for name, search_pipeline, grid in build_search_spaces(build_preprocessor()):
        logging.info("Đang tinh chỉnh: %s", name)
        search = GridSearchCV(
            estimator=search_pipeline,
            param_grid=grid,
            scoring="roc_auc",
            cv=cv,
            n_jobs=-1,
            error_score="raise",
        )
        search.fit(X_train, y_train)
        model = search.best_estimator_
        fitted[name] = model
        best_params[name] = search.best_params_
        metrics = evaluate(model, X_test, y_test)

        rows.append(
            {
                "model": name,
                "cv_roc_auc": float(search.best_score_),
                **{key: metrics[key] for key in ["roc_auc", "pr_auc", "accuracy", "precision", "recall", "f1"]},
            }
        )

        if search.best_score_ > best_score:
            best_score = float(search.best_score_)
            best_pipeline = model

    # Dummy chỉ để làm mốc so sánh cho biết model học được gì, không cho vào vòng chọn model
    dummy = build_candidates()["Dummy (baseline)"]
    dummy_pipeline = Pipeline([("preprocess", build_preprocessor()), ("model", dummy)])
    dummy_pipeline.fit(X_train, y_train)
    fitted["Dummy (baseline)"] = dummy_pipeline
    dummy_metrics = evaluate(dummy_pipeline, X_test, y_test)
    rows.append(
        {
            "model": "Dummy (baseline)",
            "cv_roc_auc": float(
                cross_val_score(dummy_pipeline, X_train, y_train, cv=cv, scoring="roc_auc").mean()
            ),
            **{key: dummy_metrics[key] for key in ["roc_auc", "pr_auc", "accuracy", "precision", "recall", "f1"]},
        }
    )

    if best_pipeline is None:
        raise RuntimeError("Không chọn được mô hình tốt nhất.")

    results = pd.DataFrame(rows).sort_values("cv_roc_auc", ascending=False).reset_index(drop=True)
    logging.info("Bảng so sánh mô hình:\n%s", results.to_string(index=False))
    return results, fitted, best_params, best_pipeline


def tune_threshold(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> float:
    """
    Chọn ngưỡng tối đa hoá F1, dùng dự đoán out-of-fold trên tập train.

    Cố tình không dùng tập test để chọn ngưỡng, không thì thành rò rỉ dữ liệu, báo cáo sai hết.
    """
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    oof_probabilities = cross_val_predict(
        pipeline, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]

    best_threshold = DECISION_THRESHOLD
    best_f1 = -1.0
    for threshold in np.arange(0.20, 0.81, 0.01):
        f1 = f1_score(y_train, (oof_probabilities >= threshold).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1 = float(f1)
            best_threshold = float(threshold)

    logging.info("Ngưỡng tối ưu theo F1 (out-of-fold): %.2f | F1 = %.4f", best_threshold, best_f1)
    return round(best_threshold, 2)


def compare_tuned_thresholds(
    fitted: dict[str, Pipeline],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> pd.DataFrame:
    """Bảng 4 trong báo cáo: cả 3 mô hình cùng chọn ngưỡng theo F1 trên out-of-fold."""
    rows = []
    for name in ["Hist Gradient Boosting", "Random Forest", "Logistic Regression"]:
        pipeline = fitted[name]
        threshold = tune_threshold(pipeline, X_train, y_train)
        m = evaluate(pipeline, X_test, y_test, threshold=threshold)
        rows.append(
            {
                "model": name,
                "threshold": threshold,
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
            }
        )
    tuned = pd.DataFrame(rows)
    print("=== BANG 4 (model | nguong | precision | recall | F1) ===")
    for r in rows:  # in sẵn dạng dấu phẩy để chép vào Word
        print(
            f"{r['model']} | {r['threshold']:.2f} | {r['precision']:.4f} | "
            f"{r['recall']:.4f} | {r['f1']:.4f}".replace(".", ",")
        )
    return tuned


def compute_feature_importance(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> pd.DataFrame:
    result = permutation_importance(
        pipeline,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=10,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    importance = (
        pd.DataFrame(
            {
                "feature": X_test.columns,
                "importance_mean": result.importances_mean,
                "importance_std": result.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )
    return importance


def build_reference_values(df: pd.DataFrame) -> dict[str, Any]:
    reference: dict[str, Any] = {}
    for col in NUMERIC_COLUMNS:
        reference[col] = float(df[col].median())
    for col in CATEGORICAL_COLUMNS:
        reference[col] = str(df[col].mode(dropna=True).iloc[0])
    return reference


def build_metadata(
    data_path: Path,
    df: pd.DataFrame,
    results: pd.DataFrame,
    best_params: dict[str, Any],
    best_model_name: str,
    metrics: dict[str, Any],
    importance: pd.DataFrame,
    raw_feature_names: list[str],
) -> dict[str, Any]:
    try:
        dataset_path = str(data_path.resolve().relative_to(PROJECT_ROOT)).replace("\\", "/")
    except ValueError:
        dataset_path = str(data_path)

    return {
        "project_name": "ChurnPredict",
        "training_date": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
        "joblib_version": joblib.__version__,
        "dataset": {
            "name": "Telco Customer Churn (IBM Sample Data)",
            "path": dataset_path,
            "rows": int(len(df)),
            "features": len(raw_feature_names),
            "churn_rate": float((df[TARGET_COLUMN] == "Yes").mean()),
        },
        "target": TARGET_COLUMN,
        "positive_class": "Yes",
        "decision_threshold": float(metrics["threshold"]),
        "final_model_name": best_model_name,
        "best_hyperparameters": best_params.get(best_model_name, {}),
        "metrics": metrics,
        "model_comparison": results.to_dict(orient="records"),
        "feature_importance": importance.to_dict(orient="records"),
        "raw_feature_names": raw_feature_names,
        "limitation_note": (
            "Mô hình được huấn luyện trên dữ liệu mẫu Telco công khai, phục vụ mục đích "
            "học thuật. Kết quả không nên dùng để ra quyết định kinh doanh thực tế khi chưa "
            "kiểm định lại trên dữ liệu của doanh nghiệp."
        ),
    }


def export_artifacts(
    output_dir: Path,
    pipeline: Pipeline,
    raw_feature_names: list[str],
    reference_values: dict[str, Any],
    metadata: dict[str, Any],
    overwrite: bool,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {key: output_dir / name for key, name in ARTIFACT_FILENAMES.items()}

    if not overwrite:
        existing = [path for path in paths.values() if path.exists()]
        if existing:
            formatted = "\n".join(f"  - {path}" for path in existing)
            raise FileExistsError(
                "Artifacts đã tồn tại. Dùng --overwrite để ghi đè:\n" + formatted
            )

    joblib.dump(pipeline, paths["full_pipeline"])
    joblib.dump(raw_feature_names, paths["raw_feature_names"])
    joblib.dump(reference_values, paths["reference_values"])

    with paths["model_metadata"].open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    logging.info("Đã lưu artifacts vào %s", output_dir)


def main() -> None:
    configure_logging()
    set_config(transform_output="pandas")

    args = parse_args()
    data_path = resolve_path(args.data_path)
    output_dir = resolve_path(args.output_dir)

    df = load_and_clean_data(data_path)
    raw_feature_names = list(df.columns.drop(TARGET_COLUMN))

    X = df[raw_feature_names]
    y = (df[TARGET_COLUMN] == "Yes").astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    logging.info("Train: %s | Test: %s", X_train.shape, X_test.shape)

    results, fitted, best_params, best_pipeline = compare_models(X_train, y_train, X_test, y_test)
    best_model_name = str(results.iloc[0]["model"])

    logging.info("Mô hình được chọn: %s", best_model_name)
    threshold = tune_threshold(best_pipeline, X_train, y_train)
    metrics = evaluate(best_pipeline, X_test, y_test, threshold=threshold)
    metrics["threshold"] = threshold
    logging.info("Chỉ số trên tập test: %s", json.dumps(metrics, indent=2))

    tuned = compare_tuned_thresholds(fitted, X_train, y_train, X_test, y_test)
    logging.info("Bảng 4 (ngưỡng riêng từng mô hình):\n%s", tuned.to_string(index=False))

    importance = compute_feature_importance(best_pipeline, X_test, y_test)
    logging.info(
        "Top 5 đặc trưng quan trọng:\n%s",
        importance.head(5).to_string(index=False),
    )

    metadata = build_metadata(
        data_path=data_path,
        df=df,
        results=results,
        best_params=best_params,
        best_model_name=best_model_name,
        metrics=metrics,
        importance=importance,
        raw_feature_names=raw_feature_names,
    )

    if args.no_export:
        logging.info("Bỏ qua bước ghi artifacts vì có --no-export.")
        return

    export_artifacts(
        output_dir=output_dir,
        pipeline=best_pipeline,
        raw_feature_names=raw_feature_names,
        reference_values=build_reference_values(df),
        metadata=metadata,
        overwrite=args.overwrite,
    )

    # Smoke test: load lại file vừa lưu rồi dự đoán thử một dòng, lỗi là biết ngay
    loaded = joblib.load(output_dir / ARTIFACT_FILENAMES["full_pipeline"])
    sample = X_test.iloc[[0]]
    probability = float(loaded.predict_proba(sample)[0, 1])
    logging.info(
        "Smoke test: xác suất churn = %.4f | nhãn thực tế = %s",
        probability,
        "Churn" if int(y_test.iloc[0]) == 1 else "Stay",
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # pragma: no cover - nhánh này chỉ chạy khi gọi từ terminal
        logging.exception("Huấn luyện thất bại: %s", exc)
        raise
