from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "dropout_pipeline.joblib"

st.set_page_config(
    page_title="Prediksi Dropout Siswa",
    page_icon="graduation-cap",
    layout="wide",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background: #f4f7fb;
    }

    [data-testid="stHeader"] {
        background: rgba(244, 247, 251, 0.85);
    }

    [data-testid="stSidebar"] {
        border-right: 1px solid #e8edf5;
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3 {
        margin-bottom: 4px;
    }

    [data-testid="stCheckbox"] [role="checkbox"] {
        min-width: 38px !important;
        min-height: 20px !important;
        background: #cbd5e1 !important;
        border: 1px solid #64748b !important;
        border-radius: 999px !important;
    }

    [data-testid="stCheckbox"] [role="checkbox"][aria-checked="true"] {
        background: #2563eb !important;
        border-color: #2563eb !important;
    }

    [data-testid="stCheckbox"] [role="checkbox"] > div {
        width: 16px !important;
        height: 16px !important;
        background: #ffffff !important;
        border-radius: 50% !important;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.35) !important;
    }

    [data-testid="stToolbar"] {
        right: 1rem;
    }

    .block-container {
        max-width: 1320px;
        padding-top: 1.5rem;
        padding-bottom: 3rem;
    }

    /* Keep native controls consistent even when OS/browser uses dark mode. */
    [data-testid="stAppViewContainer"],
    [data-testid="stMainBlockContainer"] {
        background: #f4f7fb;
        color: #172554;
    }

    [data-testid="stSidebar"],
    [data-testid="stSidebarNav"] {
        background: #ffffff;
    }

    [data-baseweb="select"] > div,
    [data-baseweb="input"] > div,
    [data-baseweb="base-input"],
    [data-baseweb="input"] input,
    [data-baseweb="textarea"] textarea,
    input,
    select {
        background: #ffffff !important;
        color: #172554 !important;
        border-color: #cbd5e1 !important;
    }

    [data-testid="stNumberInput"] [data-testid="stNumberInputContainer"] {
        background: #ffffff !important;
        border: 1px solid #cbd5e1 !important;
        border-radius: 10px !important;
        min-height: 42px !important;
        box-shadow: none !important;
        overflow: hidden !important;
        transition: border-color 0.15s ease, box-shadow 0.15s ease;
    }

    [data-testid="stNumberInput"] [data-testid="stNumberInputContainer"]:focus-within {
        border-color: #2563eb !important;
        box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.12) !important;
    }

    [data-testid="stNumberInput"] [data-baseweb="input"],
    [data-testid="stNumberInput"] [data-baseweb="base-input"] {
        border: none !important;
        box-shadow: none !important;
        background: #ffffff !important;
    }

    [data-testid="stNumberInputContainer"] button {
        background: #eef4ff !important;
        color: #1d4ed8 !important;
        border: none !important;
        border-left: 1px solid #dbe4ef !important;
    }

    [data-testid="stNumberInputContainer"] button:hover {
        background: #dbeafe !important;
        color: #1e40af !important;
    }

    [data-testid="stNumberInputContainer"] button svg {
        fill: #1d4ed8 !important;
        color: #1d4ed8 !important;
    }

    [data-testid="stTooltipIcon"] button,
    [data-testid="stTooltipHoverTarget"] {
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
    }

    [data-testid="stSelectbox"] [data-baseweb="select"] > div {
        background: #ffffff !important;
        border: 1px solid #cbd5e1 !important;
        border-radius: 10px !important;
        min-height: 42px !important;
        box-shadow: none !important;
        transition: border-color 0.15s ease, box-shadow 0.15s ease;
    }

    [data-testid="stSelectbox"] [data-baseweb="select"] > div > div,
    [data-testid="stSelectbox"] [data-baseweb="select"] div[aria-hidden],
    [data-testid="stSelectbox"] [data-baseweb="select"] svg {
        background: transparent !important;
    }

    [data-testid="stSelectbox"] [data-baseweb="select"] svg {
        fill: #475569 !important;
        color: #475569 !important;
    }

    [data-testid="stTooltipIcon"] svg,
    [data-testid="stTooltipHoverTarget"] svg,
    .stTooltipHoverTarget > svg {
        fill: none !important;
        stroke: #2563eb !important;
        color: #2563eb !important;
    }

    [data-testid="stSelectbox"] [data-baseweb="select"]:focus-within > div {
        border-color: #2563eb !important;
        box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.12) !important;
    }

    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li,
    [data-testid="stWidgetLabel"] p,
    label {
        color: #334155 !important;
    }

    [data-testid="stSlider"] [data-baseweb="slider"] {
        background: transparent !important;
    }

    .hero {
        background: linear-gradient(135deg, #172554 0%, #1d4ed8 100%);
        border-radius: 22px;
        padding: 28px 34px;
        color: white;
        margin-bottom: 20px;
        box-shadow: 0 16px 40px rgba(30, 64, 175, 0.16);
    }

    .hero h1 {
        color: white;
        font-size: 30px;
        font-weight: 700;
        margin: 0 0 8px 0;
        letter-spacing: -0.03em;
    }

    .hero p {
        color: #dbeafe;
        font-size: 15px;
        margin: 0;
    }

    .hero p,
    .hero p span {
        color: #dbeafe !important;
        -webkit-text-fill-color: #dbeafe !important;
    }

    .section-card {
        background: white;
        border: 1px solid #e8edf5;
        border-radius: 18px;
        padding: 22px;
        box-shadow: 0 8px 28px rgba(15, 23, 42, 0.05);
        margin-bottom: 18px;
    }

    .section-title {
        color: #172554;
        font-size: 16px;
        font-weight: 700;
        margin-bottom: 2px;
    }

    .section-subtitle {
        color: #64748b;
        font-size: 12.5px;
        margin-bottom: 14px;
    }

    [data-testid="stForm"] {
        border: none;
        padding: 0;
    }

    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid #e8edf5;
        border-radius: 16px;
        padding: 16px;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.04);
    }

    div[data-testid="stMetricLabel"] {
        color: #64748b;
        font-size: 12px;
    }

    div[data-testid="stMetricValue"] {
        color: #172554;
        font-size: 26px;
    }

    .result-card {
        border-radius: 18px;
        padding: 24px;
        border: 1px solid #e8edf5;
        background: white;
        min-height: 210px;
    }

    .risk-badge {
        display: inline-block;
        border-radius: 999px;
        padding: 7px 12px;
        font-size: 12px;
        font-weight: 700;
        margin-bottom: 12px;
    }

    .risk-high { background: #fee2e2; color: #b91c1c; }
    .risk-medium { background: #fef3c7; color: #a16207; }
    .risk-low { background: #dcfce7; color: #15803d; }

    .risk-value {
        font-size: 46px;
        line-height: 1;
        font-weight: 800;
        letter-spacing: -0.05em;
        color: #172554;
        margin: 8px 0;
    }

    .risk-description {
        color: #64748b;
        font-size: 13px;
        line-height: 1.6;
    }

    .disclaimer {
        color: #94a3b8;
        font-size: 11.5px;
        margin-top: 12px;
    }

    .stButton > button,
    [data-testid="stFormSubmitButton"] > button {
        width: 100%;
        border: none;
        border-radius: 12px;
        background: #2563eb;
        color: #ffffff !important;
        min-height: 48px;
        font-weight: 700;
        box-shadow: 0 10px 22px rgba(37, 99, 235, 0.20);
    }

    .stButton > button *,
    [data-testid="stFormSubmitButton"] > button *,
    .stButton > button p,
    [data-testid="stFormSubmitButton"] > button p,
    .stButton > button span,
    [data-testid="stFormSubmitButton"] > button span {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
    }

    .stButton > button:hover,
    [data-testid="stFormSubmitButton"] > button:hover {
        background: #1d4ed8;
        color: white;
        border: none;
    }

    .interactive-tip {
        margin-top: 8px;
        color: #64748b;
        font-size: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### Tampilan")
    theme_choice = st.selectbox(
        "Pilih tema",
        options=["Terang", "Gelap"],
        key="theme_choice",
        label_visibility="collapsed",
    )
    st.caption("Pilihan tampilan hanya berlaku pada aplikasi ini.")

is_dark = theme_choice == "Gelap"

if is_dark:
    dynamic_css = """
    <style>
    :root { color-scheme: dark; }
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stMainBlockContainer"] {
        background: #0b1220 !important;
        color: #e2e8f0 !important;
    }
    [data-testid="stHeader"], [data-testid="stToolbar"] {
        background: rgba(11, 18, 32, 0.92) !important;
    }
    [data-testid="stSidebar"] {
        background: #111827 !important;
        border-right-color: #293548 !important;
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] label {
        color: #f8fafc !important;
    }
    [data-testid="stRadio"] {
        background: #0f172a !important;
        border: 1px solid #40506a !important;
        border-radius: 12px !important;
        padding: 4px !important;
    }
    [data-testid="stRadio"] label {
        min-height: 38px !important;
        margin: 0 !important;
        padding: 7px 12px !important;
        border: 1px solid transparent !important;
        border-radius: 9px !important;
        background: #1e293b !important;
        color: #e2e8f0 !important;
        font-weight: 700 !important;
        justify-content: center !important;
    }
    [data-testid="stRadio"] label p,
    [data-testid="stRadio"] label span,
    [data-testid="stRadio"] label div {
        color: #e2e8f0 !important;
        -webkit-text-fill-color: #e2e8f0 !important;
    }
    [data-testid="stRadio"] label:has(input:checked) {
        background: #2563eb !important;
        border-color: #2563eb !important;
    }
    [data-testid="stRadio"] label:has(input:checked) p,
    [data-testid="stRadio"] label:has(input:checked) span,
    [data-testid="stRadio"] label:has(input:checked) div {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
    }
    [data-testid="stRadio"] input {
        width: 0 !important;
        height: 0 !important;
        opacity: 0 !important;
        position: absolute !important;
    }
    [data-testid="stPills"] button,
    [data-testid="stPills"] [role="button"] {
        min-height: 38px !important;
        border: 1px solid #40506a !important;
        border-radius: 10px !important;
        background: #1e293b !important;
        color: #e2e8f0 !important;
        font-weight: 600 !important;
    }
    [data-testid="stPills"] button[aria-selected="true"],
    [data-testid="stPills"] [role="button"][aria-pressed="true"] {
        background: #2563eb !important;
        border-color: #2563eb !important;
        color: #ffffff !important;
    }
    [data-testid="stPills"] button[aria-selected="true"] *,
    [data-testid="stPills"] [role="button"][aria-pressed="true"] * ,
    [data-testid="stPills"] button[aria-selected="true"] span,
    [data-testid="stPills"] [role="button"][aria-pressed="true"] span {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
    }
    .section-card, .result-card, div[data-testid="stMetric"] {
        background: #111827 !important;
        border-color: #293548 !important;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.22) !important;
    }
    .section-title, .risk-value, div[data-testid="stMetricValue"] {
        color: #f8fafc !important;
    }
    .section-subtitle, .risk-description, .disclaimer, .interactive-tip,
    div[data-testid="stMetricLabel"], [data-testid="stMarkdownContainer"] p,
    [data-testid="stWidgetLabel"] p, label {
        color: #aab7c8 !important;
    }
    [data-baseweb="select"] > div,
    [data-testid="stSelectbox"] [data-baseweb="select"] > div,
    [data-testid="stNumberInput"] [data-testid="stNumberInputContainer"],
    [data-testid="stNumberInput"] [data-baseweb="input"],
    [data-testid="stNumberInput"] [data-baseweb="base-input"],
    [data-testid="stNumberInput"] input {
        background: #1e293b !important;
        color: #f8fafc !important;
        -webkit-text-fill-color: #f8fafc !important;
        border-color: #40506a !important;
    }
    [data-testid="stNumberInput"] [data-baseweb="input"],
    [data-testid="stNumberInput"] [data-baseweb="base-input"] {
        border: none !important;
    }
    [data-testid="stNumberInputContainer"] button {
        background: #334155 !important;
        color: #dbeafe !important;
        border-color: #40506a !important;
    }
    [data-testid="stNumberInputContainer"] button svg {
        fill: #dbeafe !important;
        color: #dbeafe !important;
    }
    [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {
        color: #aab7c8 !important;
    }
    [data-baseweb="menu"], [data-baseweb="popover"],
    [data-baseweb="menu"] *, [data-baseweb="popover"] * {
        background: #1e293b !important;
        color: #f8fafc !important;
    }
    [data-baseweb="menu"] [role="option"]:hover,
    [data-baseweb="menu"] [aria-selected="true"] {
        background: #334155 !important;
        color: #ffffff !important;
    }
    [data-baseweb="menu"] [role="option"]:hover *,
    [data-baseweb="menu"] [aria-selected="true"] * {
        background: transparent !important;
        color: #ffffff !important;
    }
    .stButton > button, [data-testid="stFormSubmitButton"] > button {
        color: #ffffff !important;
    }
    [data-testid="stTable"], [data-testid="stDataFrame"] {
        color: #e2e8f0 !important;
    }
    [data-testid="stSelectbox"] [data-baseweb="select"] svg {
        fill: #cbd5e1 !important;
        color: #cbd5e1 !important;
    }
    [data-testid="stTooltipIcon"] svg,
    [data-testid="stTooltipHoverTarget"] svg,
    .stTooltipHoverTarget > svg {
        fill: none !important;
        stroke: #93c5fd !important;
        color: #93c5fd !important;
    }
    .stProgress div[role="progressbar"] { background: #334155 !important; }
    </style>
    """
else:
    dynamic_css = """
    <style>
    :root { color-scheme: light; }
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stMainBlockContainer"] {
        background: #f4f7fb !important;
        color: #172554 !important;
    }
    [data-testid="stHeader"], [data-testid="stToolbar"] {
        background: rgba(244, 247, 251, 0.92) !important;
    }
    [data-testid="stSidebar"] {
        background: #ffffff !important;
        border-right-color: #e8edf5 !important;
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] label {
        color: #172554 !important;
    }
    [data-testid="stRadio"] {
        background: #e9eef5 !important;
        border: 1px solid #cbd5e1 !important;
        border-radius: 12px !important;
        padding: 4px !important;
    }
    [data-testid="stRadio"] > div,
    [data-testid="stRadio"] [role="radiogroup"] {
        display: flex !important;
        gap: 4px !important;
        width: 100% !important;
    }
    [data-testid="stRadio"] label {
        min-height: 38px !important;
        margin: 0 !important;
        padding: 7px 12px !important;
        border: 1px solid transparent !important;
        border-radius: 9px !important;
        background: #ffffff !important;
        color: #334155 !important;
        font-weight: 700 !important;
        justify-content: center !important;
        cursor: pointer !important;
        box-shadow: none !important;
    }
    [data-testid="stRadio"] label p,
    [data-testid="stRadio"] label span,
    [data-testid="stRadio"] label div {
        color: #334155 !important;
        -webkit-text-fill-color: #334155 !important;
    }
    [data-testid="stRadio"] label:has(input:checked) {
        background: #2563eb !important;
        border-color: #2563eb !important;
        color: #ffffff !important;
        box-shadow: 0 3px 8px rgba(37, 99, 235, 0.20) !important;
    }
    [data-testid="stRadio"] label:has(input:checked) p,
    [data-testid="stRadio"] label:has(input:checked) span,
    [data-testid="stRadio"] label:has(input:checked) div {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
    }
    [data-testid="stRadio"] input {
        width: 0 !important;
        height: 0 !important;
        opacity: 0 !important;
        position: absolute !important;
    }
    [data-testid="stPills"] {
        background: rgba(226, 232, 240, 0.68) !important;
        border: 1px solid rgba(203, 213, 225, 0.72) !important;
        border-radius: 12px !important;
        padding: 4px !important;
        width: 100% !important;
    }
    [data-testid="stPills"] button,
    [data-testid="stPills"] [role="button"] {
        min-height: 38px !important;
        border: 1px solid transparent !important;
        border-radius: 10px !important;
        background: rgba(255, 255, 255, 0.72) !important;
        color: #334155 !important;
        font-weight: 600 !important;
    }
    [data-testid="stPills"] button *,
    [data-testid="stPills"] [role="button"] * ,
    [data-testid="stPills"] button span,
    [data-testid="stPills"] [role="button"] span {
        color: #334155 !important;
        -webkit-text-fill-color: #334155 !important;
    }
    [data-testid="stPills"] button[aria-selected="true"],
    [data-testid="stPills"] [role="button"][aria-pressed="true"] {
        background: #2563eb !important;
        border-color: #2563eb !important;
        color: #ffffff !important;
    }
    [data-testid="stToggle"], [data-testid="stToggle"] label,
    [data-testid="stToggle"] p {
        color: #172554 !important;
    }
    [data-baseweb="switch"] {
        background: #334155 !important;
        border: 1px solid #1e293b !important;
        opacity: 1 !important;
    }
    [data-baseweb="switch"][aria-checked="true"] {
        background: #2563eb !important;
        border-color: #2563eb !important;
    }
    [data-baseweb="switch"] > div {
        background: #ffffff !important;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.38) !important;
    }
    [data-testid="stCheckbox"] [role="checkbox"],
    [data-testid="stCheckbox"] [role="checkbox"] > div {
        border-color: #64748b !important;
    }
    [role="switch"], [data-testid="stToggle"] [role="switch"] {
        min-width: 38px !important;
        min-height: 20px !important;
        background: #334155 !important;
        border: 1px solid #1e293b !important;
        border-radius: 999px !important;
    }
    [role="switch"][aria-checked="true"], [data-testid="stToggle"] [role="switch"][aria-checked="true"] {
        background: #2563eb !important;
        border-color: #2563eb !important;
    }
    [role="switch"] > div,
    [data-testid="stToggle"] [role="switch"] > div {
        width: 16px !important;
        height: 16px !important;
        background: #ffffff !important;
        border-radius: 50% !important;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.35) !important;
    }
    .section-card, .result-card, div[data-testid="stMetric"] {
        background: #ffffff !important;
        border-color: #e8edf5 !important;
        box-shadow: 0 8px 28px rgba(15, 23, 42, 0.05) !important;
    }
    .section-title, .risk-value, div[data-testid="stMetricValue"] {
        color: #172554 !important;
    }
    .section-subtitle, .risk-description, .disclaimer, .interactive-tip,
    div[data-testid="stMetricLabel"], [data-testid="stMarkdownContainer"] p,
    [data-testid="stWidgetLabel"] p, label {
        color: #64748b !important;
    }
    [data-baseweb="select"] > div,
    [data-baseweb="input"] > div,
    [data-baseweb="base-input"],
    [data-testid="stNumberInput"] input {
        background: #ffffff !important;
        color: #172554 !important;
        -webkit-text-fill-color: #172554 !important;
        border-color: #cbd5e1 !important;
    }
    [data-testid="stNumberInput"] [data-testid="stNumberInputContainer"] {
        background: #ffffff !important;
        border: 1px solid #cbd5e1 !important;
        border-radius: 10px !important;
    }
    [data-testid="stNumberInput"] [data-baseweb="input"],
    [data-testid="stNumberInput"] [data-baseweb="base-input"] {
        background: #ffffff !important;
        border: none !important;
    }
    [data-testid="stNumberInputContainer"] button {
        background: #eef4ff !important;
        color: #1d4ed8 !important;
        border-left: 1px solid #dbe4ef !important;
    }
    [data-testid="stNumberInputContainer"] button *,
    [data-testid="stNumberInputContainer"] button svg {
        background: transparent !important;
        color: #1d4ed8 !important;
        fill: #1d4ed8 !important;
    }
    [data-testid="stSelectbox"] [data-baseweb="select"],
    [data-testid="stSelectbox"] [data-baseweb="select"] > div,
    [data-testid="stSelectbox"] [role="combobox"] {
        background: #ffffff !important;
        color: #172554 !important;
        border-color: #cbd5e1 !important;
        box-shadow: none !important;
    }
    [data-testid="stSelectbox"] [data-baseweb="select"] > div * {
        background: transparent !important;
        color: #172554 !important;
    }
    [data-testid="stSelectbox"] [data-baseweb="select"] svg {
        fill: #475569 !important;
        color: #475569 !important;
    }
    [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {
        color: #64748b !important;
    }
    [data-baseweb="menu"], [data-baseweb="popover"],
    [data-baseweb="menu"] *, [data-baseweb="popover"] * {
        background: #ffffff !important;
        color: #172554 !important;
    }
    [data-baseweb="menu"] [role="option"]:hover,
    [data-baseweb="menu"] [aria-selected="true"] {
        background: #eef4ff !important;
        color: #1d4ed8 !important;
    }
    [data-baseweb="menu"] [role="option"]:hover *,
    [data-baseweb="menu"] [aria-selected="true"] * {
        background: transparent !important;
        color: #1d4ed8 !important;
    }
    .stButton > button, [data-testid="stFormSubmitButton"] > button {
        color: #ffffff !important;
        background: #2563eb !important;
    }
    .stButton > button *,
    [data-testid="stFormSubmitButton"] > button *,
    .stButton > button p,
    [data-testid="stFormSubmitButton"] > button p,
    .stButton > button span,
    [data-testid="stFormSubmitButton"] > button span,
    .stButton > button:hover *,
    [data-testid="stFormSubmitButton"] > button:hover * {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
    }
    [data-testid="stTable"], [data-testid="stDataFrame"] {
        color: #172554 !important;
    }
    [data-testid="stSelectbox"] [data-baseweb="select"] svg { fill: #475569 !important; }
    [data-testid="stTooltipIcon"] svg,
    [data-testid="stTooltipHoverTarget"] svg,
    .stTooltipHoverTarget > svg {
        fill: none !important;
        stroke: #2563eb !important;
        color: #2563eb !important;
    }
    .stProgress div[role="progressbar"] { background: #dbe4ef !important; }
    </style>
    """

st.markdown(dynamic_css, unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


if not MODEL_PATH.exists():
    st.error("Model belum tersedia. Jalankan seluruh cell notebook hingga tahap Evaluation.")
    st.stop()

bundle = load_model()
pipeline = bundle["pipeline"]
feature_columns = bundle["feature_columns"]
course_map = {int(k): v for k, v in bundle["course_map"].items()}
defaults = bundle["defaults"]
risk_bands = bundle.get("risk_bands", {"medium": 0.40, "high": 0.60})
medium_threshold = float(risk_bands.get("medium", 0.40))
high_threshold = float(risk_bands.get("high", 0.60))

course_options = sorted(course_map.keys(), key=lambda code: course_map[code])
default_course = int(defaults.get("Course", course_options[0]))
default_course_index = course_options.index(default_course) if default_course in course_options else 0

FEATURE_LABELS = {
    "Course": "Program Studi",
    "Scholarship_holder": "Penerima Beasiswa",
    "Tuition_fees_up_to_date": "Status Pembayaran UKT",
    "Debtor": "Status Tunggakan",
    "Age_at_enrollment": "Usia Saat Masuk",
    "Curricular_units_1st_sem_enrolled": "SKS Diambil Semester 1",
    "Curricular_units_1st_sem_approved": "SKS Lulus Semester 1",
    "Curricular_units_1st_sem_grade": "Rata-rata Nilai Semester 1",
    "Curricular_units_2nd_sem_enrolled": "SKS Diambil Semester 2",
    "Curricular_units_2nd_sem_approved": "SKS Lulus Semester 2",
    "Curricular_units_2nd_sem_grade": "Rata-rata Nilai Semester 2",
}


def predict_dropout_probability(values):
    input_df = pd.DataFrame([{col: values[col] for col in feature_columns}])
    return float(pipeline.predict_proba(input_df)[0, 1])


st.markdown(
    """
    <div class="hero">
        <h1>Prediksi Risiko Dropout Siswa</h1>
        <p>Masukkan data akademik dan administrasi untuk mendapatkan estimasi risiko serta rekomendasi tindak lanjut awal.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.form("prediction_form"):
    left, right = st.columns([1.55, 1], gap="large")

    with left:
        st.markdown(
            '<div class="section-card">'
            '<div class="section-title">Profil Siswa</div>'
            '<div class="section-subtitle">Informasi dasar dan kondisi administrasi</div>',
            unsafe_allow_html=True,
        )
        course_code = st.selectbox(
            "Program studi",
            options=course_options,
            index=default_course_index,
            format_func=lambda code: course_map.get(code, str(code)),
            help="Program studi di-encode dengan OneHotEncoder pada pipeline model karena setiap prodi memiliki karakteristik beban studi dan tingkat dropout berbeda.",
        )
        c1, c2, c3 = st.columns(3)
        with c1:
            age_input = st.number_input(
                "Usia saat masuk",
                min_value=15,
                max_value=80,
                value=int(defaults["Age_at_enrollment"]),
                step=1,
                help="Usia dapat membantu melihat konteks personal, tetapi bukan faktor utama keputusan model.",
            )
        with c2:
            scholarship_choice = st.selectbox(
                "Penerima beasiswa",
                ["Tidak", "Ya"],
                help="Beasiswa dapat menjadi penanda dukungan finansial yang membantu keberlanjutan studi.",
            )
        with c3:
            tuition_choice = st.selectbox(
                "Uang kuliah lunas",
                ["Ya", "Tidak"],
                help="Status pembayaran memiliki hubungan kuat dengan risiko dropout pada data historis.",
            )
            debtor_choice = st.selectbox(
                "Memiliki tunggakan",
                ["Tidak", "Ya"],
                help="Tunggakan menandai hambatan administratif atau finansial yang perlu ditangani.",
            )
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown(
            '<div class="section-card">'
            '<div class="section-title">Performa Akademik</div>'
            '<div class="section-subtitle">Kondisi mata kuliah dan nilai pada kedua semester</div>',
            unsafe_allow_html=True,
        )
        sem1, sem2 = st.columns(2)
        with sem1:
            st.caption("Semester 1")
            semester1_enrolled_input = st.number_input(
                "Jumlah SKS diambil",
                min_value=0,
                max_value=30,
                value=int(defaults["Curricular_units_1st_sem_enrolled"]),
                step=1,
                key="sem1_enrolled_input",
                help="Jumlah mata kuliah/SKS yang diambil pada semester 1.",
            )
            semester1_approved_input = st.number_input(
                "Jumlah SKS lulus",
                min_value=0,
                max_value=30,
                value=int(defaults["Curricular_units_1st_sem_approved"]),
                step=1,
                key="sem1_approved_input",
                help="Semakin banyak mata kuliah lulus, semakin kuat sinyal kelangsungan studi.",
            )
            semester1_grade_input = st.number_input(
                "Rata-rata nilai",
                min_value=0.0,
                max_value=20.0,
                value=round(float(defaults["Curricular_units_1st_sem_grade"]), 2),
                step=0.1,
                format="%.2f",
                key="sem1_grade_input",
                help="Rata-rata nilai semester 1 digunakan untuk membaca konsistensi akademik.",
            )
        with sem2:
            st.caption("Semester 2")
            semester2_enrolled_input = st.number_input(
                "Jumlah SKS diambil",
                min_value=0,
                max_value=30,
                value=int(defaults["Curricular_units_2nd_sem_enrolled"]),
                step=1,
                key="sem2_enrolled_input",
                help="Jumlah mata kuliah/SKS yang diambil pada semester 2.",
            )
            semester2_approved_input = st.number_input(
                "Jumlah SKS lulus",
                min_value=0,
                max_value=30,
                value=int(defaults["Curricular_units_2nd_sem_approved"]),
                step=1,
                key="sem2_approved_input",
                help="Performa semester 2 merupakan salah satu indikator paling berpengaruh.",
            )
            semester2_grade_input = st.number_input(
                "Rata-rata nilai",
                min_value=0.0,
                max_value=20.0,
                value=round(float(defaults["Curricular_units_2nd_sem_grade"]), 2),
                step=0.1,
                format="%.2f",
                key="sem2_grade_input",
                help="Rata-rata nilai yang rendah dapat menjadi sinyal kebutuhan pendampingan.",
            )
        st.markdown("</div>", unsafe_allow_html=True)

        predict_button = st.form_submit_button("Analisis Risiko Siswa")

    with right:
        st.markdown(
            '<div class="section-card">'
            '<div class="section-title">Simulasi Tindak Lanjut</div>'
            '<div class="section-subtitle">Ubah skenario untuk memperkirakan dampak pendampingan</div>',
            unsafe_allow_html=True,
        )
        scenario_choice = st.selectbox(
            "Skenario status pembayaran",
            ["Tetap pada kondisi awal", "Asumsikan lunas"],
            help="Simulasikan dampak pembayaran lunas tanpa mengubah data akademik siswa.",
        )
        st.markdown(
            '<div class="interactive-tip">Skenario digunakan saat tombol analisis ditekan.</div>',
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown(
            '<div class="section-card">'
            '<div class="section-title">Ringkasan Prediksi</div>'
            '<div class="section-subtitle">Hasil akan muncul setelah data dianalisis</div>'
            '</div>',
            unsafe_allow_html=True,
        )

if predict_button:
    age = int(age_input)
    scholarship = 1 if scholarship_choice == "Ya" else 0
    tuition_paid = 1 if tuition_choice == "Ya" else 0
    debtor = 1 if debtor_choice == "Ya" else 0
    semester1_enrolled = int(semester1_enrolled_input)
    semester1_approved = int(semester1_approved_input)
    semester1_grade = float(semester1_grade_input)
    semester2_enrolled = int(semester2_enrolled_input)
    semester2_approved = int(semester2_approved_input)
    semester2_grade = float(semester2_grade_input)

    invalid_semester1 = semester1_approved > semester1_enrolled
    invalid_semester2 = semester2_approved > semester2_enrolled
    if invalid_semester1 or invalid_semester2:
        st.error(
            "Periksa kembali jumlah SKS: jumlah SKS lulus tidak boleh melebihi jumlah SKS diambil."
        )
        st.stop()

    input_values = {
        "Course": int(course_code),
        "Scholarship_holder": scholarship,
        "Tuition_fees_up_to_date": tuition_paid,
        "Debtor": debtor,
        "Age_at_enrollment": age,
        "Curricular_units_1st_sem_enrolled": semester1_enrolled,
        "Curricular_units_1st_sem_approved": semester1_approved,
        "Curricular_units_1st_sem_grade": semester1_grade,
        "Curricular_units_2nd_sem_enrolled": semester2_enrolled,
        "Curricular_units_2nd_sem_approved": semester2_approved,
        "Curricular_units_2nd_sem_grade": semester2_grade,
    }

    probability = predict_dropout_probability(input_values)

    scenario_values = dict(input_values)
    scenario_values["Tuition_fees_up_to_date"] = (
        tuition_paid if scenario_choice == "Tetap pada kondisi awal" else 1
    )
    scenario_probability = predict_dropout_probability(scenario_values)
    risk_change = scenario_probability - probability

    if probability >= high_threshold:
        risk_label = "Risiko Tinggi"
        risk_class = "risk-high"
        recommendation = "Segera jadwalkan pendampingan akademik dan evaluasi kondisi pembayaran."
    elif probability >= medium_threshold:
        risk_label = "Risiko Sedang"
        risk_class = "risk-medium"
        recommendation = "Lakukan pemantauan berkala serta diskusi preventif dengan dosen pembimbing."
    else:
        risk_label = "Risiko Rendah"
        risk_class = "risk-low"
        recommendation = "Pertahankan perkembangan akademik dan tetap lakukan pemantauan rutin."

    with right:
        st.markdown(
            f"""
            <div class="result-card">
                <span class="risk-badge {risk_class}">{risk_label}</span>
                <div class="risk-value">{probability:.1%}</div>
                <div class="risk-description">
                    <strong>{recommendation}</strong>
                </div>
                <div class="disclaimer">
                    Probabilitas merupakan estimasi pendukung keputusan, bukan kepastian atau penilaian tunggal.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.progress(min(max(probability, 0.0), 1.0))

        st.markdown('<div class="section-title" style="margin-top:18px;">Ringkasan Kondisi</div>', unsafe_allow_html=True)
        m1, m2 = st.columns(2)
        m1.metric("Rata-rata Nilai", f"{semester2_grade:.2f}")
        m2.metric(
            "Tingkat Kelulusan",
            f"{semester2_approved / semester2_enrolled:.0%}" if semester2_enrolled else "0%",
        )

        st.markdown('<div class="section-title" style="margin-top:18px;">Hasil Simulasi</div>', unsafe_allow_html=True)
        s1, s2 = st.columns(2)
        s1.metric("Risiko Awal", f"{probability:.1%}")
        s2.metric("Risiko Skenario", f"{scenario_probability:.1%}", f"{risk_change:+.1%}")

        st.markdown('<div class="section-title" style="margin-top:18px;">Faktor Paling Berpengaruh</div>', unsafe_allow_html=True)
        importance = bundle.get("feature_importance", {})
        if importance:
            top = pd.Series(importance).sort_values(ascending=False).head(5)
            max_imp = float(top.max()) if float(top.max()) > 0 else 1.0
            for factor_name, factor_value in top.items():
                display_name = FEATURE_LABELS.get(factor_name, factor_name.replace("_", " ").title())
                st.write(display_name)
                st.progress(min(max(float(factor_value) / max_imp, 0.0), 1.0))

        st.markdown('<div class="section-title" style="margin-top:18px;">Mengapa Skor Ini Didapat?</div>', unsafe_allow_html=True)
        reasons = []
        if not tuition_paid:
            reasons.append("Status pembayaran belum lunas meningkatkan sinyal risiko.")
        if debtor:
            reasons.append("Adanya tunggakan menjadi faktor hambatan administrasi.")
        approval_ratio = semester2_approved / semester2_enrolled if semester2_enrolled else 0
        if approval_ratio < 0.6:
            reasons.append("Rasio kelulusan SKS semester 2 masih di bawah 60%.")
        elif approval_ratio >= 0.8:
            reasons.append("Rasio kelulusan SKS semester 2 tergolong tinggi.")
        if semester2_grade < 10:
            reasons.append("Rata-rata nilai semester 2 rendah dan membutuhkan intervensi.")
        elif semester2_grade >= 12:
            reasons.append("Rata-rata nilai semester 2 mendukung kemungkinan kelangsungan studi.")
        if scholarship:
            reasons.append("Penerimaan beasiswa memberikan dukungan tambahan yang positif.")

        if not reasons:
            reasons.append("Profil saat ini tidak menunjukkan satu sinyal risiko dominan.")

        for reason in reasons[:5]:
            st.markdown(f"- {reason}")
