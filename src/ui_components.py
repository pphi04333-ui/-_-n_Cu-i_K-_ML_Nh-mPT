"""Mấy khối HTML dùng chung cho giao diện: header, hero, KPI card, card CTA...

Để riêng một file để các trang chỉ cần gọi hàm, khỏi copy paste đống HTML dài ngoằng.
"""

import streamlit as st


def render_page_header(title: str, subtitle: str, badge_text: str | None = None):
    kicker = badge_text or "Không gian phân tích ChurnPredict"
    st.markdown(
        (
            "<div class='ep-page-header'>"
            f"<div class='ep-page-kicker'><span class='ep-kicker-dot'></span>{kicker}</div>"
            f"<h1 class='ep-page-title'>{title}</h1>"
            f"<p class='ep-page-subtitle'>{subtitle}</p>"
            "</div>"
        ),
        unsafe_allow_html=True,
    )


def render_hero_section(
    title: str,
    subtitle: str,
    badge: str | None = None,
    meta: list[str] | None = None,
):
    badge_html = f"<div class='ep-hero-badge'>{badge}</div>" if badge else ""
    meta_html = ""
    if meta:
        chips = "".join(f"<span>{item}</span>" for item in meta)
        meta_html = f"<div class='ep-hero-meta'>{chips}</div>"

    st.markdown(
        f"""
        <section class="ep-hero">
            {badge_html}
            <h1 class="ep-hero-title">{title}</h1>
            <p class="ep-hero-subtitle">{subtitle}</p>
            {meta_html}
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_section_title(title: str, caption: str | None = None):
    st.markdown(f"<h2 class='ep-section-title'>{title}</h2>", unsafe_allow_html=True)
    if caption:
        st.markdown(f"<p class='ep-section-caption'>{caption}</p>", unsafe_allow_html=True)


def render_kpi_cards(kpis: list[tuple[str, str]]):
    cols = st.columns(len(kpis), gap="medium")
    for col, (label, value) in zip(cols, kpis):
        with col:
            st.markdown(
                f"""
                <div class="ep-kpi-card">
                    <div class="ep-kpi-label">{label}</div>
                    <div class="ep-kpi-value">{value}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_feature_cards(cards: list[tuple[str, str, str]]):
    cols = st.columns(len(cards), gap="medium")
    for col, (icon, title, desc) in zip(cols, cards):
        with col:
            st.markdown(
                f"""
                <div class="ep-feature-card">
                    <div class="ep-feature-icon">{icon}</div>
                    <div class="ep-feature-title">{title}</div>
                    <div class="ep-feature-desc">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_text_cards(cards: list[tuple[str, str]]):
    cols = st.columns(len(cards), gap="medium")
    for col, (title, desc) in zip(cols, cards):
        with col:
            st.markdown(
                f"""
                <div class="ep-text-card">
                    <div class="ep-text-card-title">{title}</div>
                    <div class="ep-text-card-desc">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_cta_card(title: str, desc: str, page_path: str, link_label: str):
    button_key = f"cta_{page_path}_{link_label}".replace("/", "_").replace(" ", "_")

    st.markdown(
        f"""
        <div class="ep-cta-card">
            <div class="ep-cta-title">{title}</div>
            <div class="ep-cta-desc">{desc}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button(link_label, key=button_key, width="stretch"):
        try:
            st.switch_page(page_path)
        except Exception:
            st.caption(f"Mở mục {link_label} từ thanh bên trái.")


def render_workflow_strip(steps: list[str]):
    step_html = []
    for index, step in enumerate(steps):
        step_html.append(f"<span class='ep-flow-step'>{step}</span>")
        if index < len(steps) - 1:
            step_html.append("<span class='ep-flow-arrow'>&rarr;</span>")

    st.markdown(
        f"<div class='ep-flow-row'>{''.join(step_html)}</div>",
        unsafe_allow_html=True,
    )


def render_probability_card(probability: float, risk_band: str, color: str, threshold: float):
    percent = probability * 100
    st.markdown(
        f"""
        <div class="cp-prob-card">
            <div class="cp-prob-label">Xác suất khách hàng rời bỏ</div>
            <div class="cp-prob-value" style="color:{color};">{percent:.1f}%</div>
            <div class="cp-prob-band" style="color:{color};">Mức rủi ro: {risk_band}</div>
            <div class="cp-bar-track">
                <div class="cp-bar-fill" style="width:{min(percent, 100):.1f}%; background:{color};"></div>
            </div>
            <div class="cp-prob-caption">Ngưỡng quyết định của mô hình: {threshold * 100:.0f}%</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_factor_list(factors: list[dict], max_items: int = 6):
    if not factors:
        render_empty_state("Chưa có dữ liệu giải thích cho hồ sơ này.")
        return

    for factor in factors[:max_items]:
        contribution = float(factor["contribution"])
        is_up = contribution > 0
        sign = "+" if is_up else "−"
        css_class = "cp-factor-up" if is_up else "cp-factor-down"
        st.markdown(
            f"""
            <div class="cp-factor-row">
                <div class="cp-factor-name">{factor['label']}</div>
                <div class="cp-factor-value {css_class}">{sign}{abs(contribution) * 100:.1f} điểm %</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_empty_state(message: str):
    st.markdown(f"<div class='ep-empty-state'>{message}</div>", unsafe_allow_html=True)


def render_root_welcome():
    render_hero_section(
        "Dự đoán khách hàng rời bỏ dịch vụ",
        (
            "ChurnPredict phân tích hành vi sử dụng, hợp đồng và thanh toán để ước lượng "
            "xác suất một khách hàng rời bỏ dịch vụ, kèm yếu tố ảnh hưởng và gợi ý giữ chân."
        ),
        badge="Telco Customer Churn · Machine Learning",
        meta=[
            "7.021 khách hàng",
            "19 đặc trưng",
            "Dự đoán đơn & hàng loạt",
            "Giải thích yếu tố ảnh hưởng",
        ],
    )

    render_workflow_strip(["Nhập hồ sơ", "Kiểm tra dữ liệu", "Dự đoán churn", "Đề xuất giữ chân"])

    col1, col2, col3 = st.columns(3, gap="large")

    with col1:
        render_cta_card(
            "Dự đoán một khách hàng",
            "Nhập hồ sơ sử dụng dịch vụ và nhận xác suất rời bỏ kèm mức rủi ro.",
            "pages/2_Dự_đoán_khách_hàng.py",
            "Mở dự đoán đơn",
        )

    with col2:
        render_cta_card(
            "Dự đoán hàng loạt",
            "Tải file CSV danh sách khách hàng, chấm điểm toàn bộ và xuất kết quả.",
            "pages/3_Dự_đoán_hàng_loạt.py",
            "Mở dự đoán hàng loạt",
        )

    with col3:
        render_cta_card(
            "Phân tích yếu tố ảnh hưởng",
            "Xem yếu tố nào đẩy rủi ro churn lên cao và nhóm khách hàng nào dễ rời bỏ.",
            "pages/4_Phân_tích_yếu_tố.py",
            "Mở phân tích",
        )


def render_sidebar_summary(feature_count: int | None = None, model_name: str | None = None):
    model_line = model_name or "Đang tải mô hình"
    feature_line = (
        f"{feature_count} đặc trưng đầu vào" if feature_count is not None else "Đang tải cấu trúc dữ liệu"
    )

    with st.sidebar:
        st.markdown(
            """
            <div class="ep-sidebar-brand">
                <div class="ep-sidebar-logo">CP</div>
                <div>
                    <div class="ep-sidebar-title">ChurnPredict</div>
                    <div class="ep-sidebar-subtitle">Dự đoán khách hàng rời bỏ</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("---")
        st.markdown(
            f"""
            <div class="ep-sidebar-mini">
                <div><strong>Mô hình</strong><br>{model_line}</div>
                <div><strong>Dữ liệu</strong><br>{feature_line}</div>
                <div><strong>Kết quả</strong><br>Xác suất churn &amp; mức rủi ro</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
