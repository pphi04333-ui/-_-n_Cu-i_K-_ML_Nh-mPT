from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ENTRY_POINTS = [
    "app.py",
    "pages/1_Tổng_quan.py",
    "pages/2_Dự_đoán_khách_hàng.py",
    "pages/3_Dự_đoán_hàng_loạt.py",
    "pages/4_Phân_tích_yếu_tố.py",
    "pages/5_Về_dự_án.py",
]


@pytest.mark.parametrize("relative_path", ENTRY_POINTS)
def test_page_renders_without_exception(relative_path):
    app_test = AppTest.from_file(str(PROJECT_ROOT / relative_path), default_timeout=60)
    app_test.run()

    assert not app_test.exception, f"{relative_path} lỗi: {app_test.exception}"
