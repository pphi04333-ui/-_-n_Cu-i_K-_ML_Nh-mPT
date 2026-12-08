"""Check dữ liệu đầu vào trước khi cho model dự đoán.

Thứ tự check: đủ cột chưa -> có ô trống không -> giá trị số có nằm trong khoảng cho phép không
-> biến phân loại có đúng danh sách giá trị không. Bước nào sai thì báo lỗi luôn bước đó.
"""

import pandas as pd

from src.config import CATEGORICAL_OPTIONS, NUMERIC_RANGES


def validate_required_columns(df: pd.DataFrame, required_columns: list[str]) -> dict:
    missing_columns = [col for col in required_columns if col not in df.columns]
    extra_columns = [col for col in df.columns if col not in required_columns]
    return {"missing_columns": missing_columns, "extra_columns": extra_columns}


def validate_numeric_ranges(df: pd.DataFrame) -> list[str]:
    errors = []
    for col, (min_val, max_val) in NUMERIC_RANGES.items():
        if col not in df.columns:
            continue

        series = pd.to_numeric(df[col], errors="coerce")
        if series.isna().any():
            errors.append(f"Cột '{col}' có giá trị không phải số.")
            continue

        invalid_mask = (series < min_val) | (series > max_val)
        if invalid_mask.any():
            errors.append(f"Cột '{col}' phải nằm trong khoảng {min_val} đến {max_val}.")

    return errors


def validate_categorical_values(df: pd.DataFrame) -> list[str]:
    errors = []
    for col, valid_options in CATEGORICAL_OPTIONS.items():
        if col not in df.columns:
            continue

        actual_values = set(df[col].dropna().astype(str).str.strip().unique())
        invalid_values = sorted(actual_values - set(valid_options))
        if invalid_values:
            errors.append(
                f"Cột '{col}' có giá trị không hợp lệ: {invalid_values}. "
                f"Giá trị cho phép: {valid_options}"
            )

    return errors


def validate_no_missing_values(df: pd.DataFrame, required_columns: list[str]) -> list[str]:
    errors = []
    for col in required_columns:
        if col in df.columns and df[col].isna().any():
            errors.append(f"Cột '{col}' có giá trị bị thiếu.")
    return errors


def validate_input_dataframe(df: pd.DataFrame, required_columns: list[str]) -> dict:
    errors: list[str] = []
    warnings: list[str] = []

    column_check = validate_required_columns(df, required_columns)

    if column_check["missing_columns"]:
        errors.append(f"Thiếu các cột bắt buộc: {column_check['missing_columns']}")

    if column_check["extra_columns"]:
        warnings.append(
            f"Các cột thừa sẽ bị bỏ qua: {column_check['extra_columns']}"
        )

    if not errors:
        errors.extend(validate_no_missing_values(df, required_columns))
        errors.extend(validate_numeric_ranges(df))
        errors.extend(validate_categorical_values(df))

    return {"is_valid": len(errors) == 0, "errors": errors, "warnings": warnings}


def validate_single_input_dict(input_dict: dict, required_columns: list[str]) -> dict:
    df = pd.DataFrame([input_dict], columns=required_columns)
    return validate_input_dataframe(df, required_columns)
