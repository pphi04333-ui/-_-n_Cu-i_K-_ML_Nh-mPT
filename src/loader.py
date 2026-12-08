"""Nạp dữ liệu, metadata, CSS cho các trang Streamlit.

Mấy hàm ở đây đều bọc cache của Streamlit nên đổi trang hay rerun cũng không phải đọc lại file.
"""

import os

import pandas as pd
import streamlit as st

from src.artifact_loader import load_model_assets as load_backend_model_assets
from src.config import CSS_PATH, DATA_PATH, METADATA_PATH


@st.cache_resource
def load_model_assets():
    return load_backend_model_assets()


@st.cache_data
def load_dataset():
    if os.path.exists(DATA_PATH):
        return pd.read_csv(DATA_PATH)
    return None


@st.cache_data
def load_metadata():
    assets = load_model_assets()
    return assets.metadata or {}


def load_css():
    if os.path.exists(CSS_PATH):
        with open(CSS_PATH, "r", encoding="utf-8") as f:
            return f.read()
    return ""
