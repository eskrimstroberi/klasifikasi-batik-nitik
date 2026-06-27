import os
import pickle
import base64
import zipfile
import numpy as np
import pandas as pd
import streamlit as st
import cv2
from io import BytesIO
from PIL import Image as PILImage
from sklearn.metrics.pairwise import cosine_similarity
from utils import preprocess_image, extract_features

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "Batik Nitik 960")
MODEL_DIR = os.path.join(BASE_DIR, "models")
FEATURES_DIR = os.path.join(BASE_DIR, "features")

if not os.path.isdir(DATASET_PATH):
    zip_path = os.path.join(BASE_DIR, "Batik Nitik 960.zip")
    if os.path.isfile(zip_path):
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(BASE_DIR)

PRIMARY = "#0B1120"
ACCENT = "#F59E0B"
ACCENT2 = "#2563EB"
BG_PAGE = "#F8FAFC"
CARD_BG = "#FFFFFF"
TEXT_DARK = "#0F172A"
TEXT_MUTED = "#64748B"
BORDER = "#E2E8F0"

GLOBAL_CSS = f"""
<link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.1/css/all.min.css">
<style>
:root {{
    --side-pad: clamp(1.5rem, 5vw, 4rem);
}}
html, body, .stApp, [data-testid="stAppViewContainer"] {{
    background: {BG_PAGE} !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
}}
.block-container {{
    padding: 0 var(--side-pad) 4rem !important;
    max-width: 1200px !important;
    margin: 0 auto !important;
}}
.hero-fullbleed {{
    margin: 0 calc(-1 * var(--side-pad)) !important;
    width: calc(100% + 2 * var(--side-pad)) !important;
}}
h1, h2, h3, h4, h5, h6 {{
    font-family: 'Plus Jakarta Sans', sans-serif !important;
}}
#MainMenu, footer, header, .stAppToolbar {{ visibility: hidden; }}
.stAppDeployButton {{ display: none !important; }}
section[data-testid="stSidebar"] {{ display: none !important; }}



div[data-testid="stFileUploader"] {{
    background: #FFFFFF !important;
    padding: 1.5rem 2rem 2rem 2rem !important;
    border-radius: 0 0 16px 16px !important;
    box-shadow: 0 10px 40px rgba(0,0,0,0.08) !important;
    max-width: 760px;
    margin: -0.5rem auto 2rem !important;
    position: relative;
    z-index: 10;
    border: none !important;
}}
div[data-testid="stFileUploadDropzone"] {{
    border: 2px dashed #CBD5E1 !important;
    border-radius: 16px !important;
    padding: 2rem 2rem !important;
    display: flex !important;
    flex-direction: column !important;
    align-items: center !important;
    background: #FAFAF9 !important;
    transition: all 0.3s ease !important;
}}
div[data-testid="stFileUploadDropzone"]:hover {{
    border-color: {ACCENT} !important;
    background: #FFFBEB !important;
}}
div[data-testid="stFileUploadDropzone"] button {{
    background-color: {PRIMARY} !important;
    color: #FFFFFF !important;
    border-radius: 8px !important;
    padding: 0.5rem 1.8rem !important;
    font-weight: 600 !important;
    border: none !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    transition: all 0.2s !important;
}}
div[data-testid="stFileUploadDropzone"] button:hover {{
    background-color: {ACCENT} !important;
    color: {PRIMARY} !important;
}}
div[data-testid="stFileUploader"] small {{
    color: {ACCENT} !important;
    font-weight: 500 !important;
}}
div[data-testid="stFileUploader"] [data-testid="stText"],
div[data-testid="stFileUploader"] [data-testid="stText"] span,
div[data-testid="stFileUploader"] [data-testid="stText"] p {{
    color: {ACCENT} !important;
    font-weight: 500 !important;
}}
div[data-testid="stFileUploader"] > div:not([data-testid="stFileUploaderDropzone"]) * {{
    color: {ACCENT} !important;
}}
.step-card {{
    background: #FFFFFF;
    border-radius: 16px;
    padding: 2rem;
    box-shadow: 0 4px 20px rgba(0,0,0,0.02);
    border: 1px solid #F1F5F9;
    height: 100%;
    transition: transform 0.3s ease;
}}
.step-card:hover {{
    transform: translateY(-5px);
    box-shadow: 0 10px 30px rgba(0,0,0,0.05);
}}
.step-icon {{
    width: 48px;
    height: 48px;
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.2rem;
    color: #64748B;
    margin-bottom: 1.5rem;
}}
.step-title {{
    font-weight: 700;
    font-size: 1.1rem;
    color: {TEXT_DARK};
    margin-bottom: 0.5rem;
}}
.step-desc {{
    color: {TEXT_MUTED};
    font-size: 0.9rem;
    line-height: 1.6;
}}
.section-header-title {{
    color: {ACCENT} !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 1.4rem !important;
    font-weight: 700 !important;
    white-space: nowrap !important;
}}
.section-header-title * {{
    color: {ACCENT} !important;
}}
</style>
"""

FOOTER_HTML = f"""<div style="text-align:center;padding:1.5rem 0 0.5rem;border-top:1px solid {BORDER};margin-top:3rem;font-family:'Plus Jakarta Sans',sans-serif;">
<span style="font-size:0.8rem;letter-spacing:0.3px;color:{ACCENT2} !important;">
<i class="fas fa-users" style="margin-right:0.4rem;color:{ACCENT2} !important;"></i> Kelompok 2 &nbsp;&middot;&nbsp; Data Mining &nbsp;&middot;&nbsp; Klasifikasi Motif Batik Nitik dengan GLCM &amp; LBP
</span>
</div>"""


def get_image_base64(path):
    try:
        with open(path, "rb") as f:
            data = f.read()
        return base64.b64encode(data).decode()
    except:
        return ""


def img_array_to_base64(img_rgb):
    try:
        buf = BytesIO()
        PILImage.fromarray(img_rgb).save(buf, format="JPEG", quality=85)
        return base64.b64encode(buf.getvalue()).decode()
    except:
        return ""


@st.cache_resource
def load_model():
    with open(os.path.join(MODEL_DIR, "best_model.pkl"), "rb") as f:
        model = pickle.load(f)
    with open(os.path.join(MODEL_DIR, "scaler.pkl"), "rb") as f:
        scaler = pickle.load(f)
    with open(os.path.join(MODEL_DIR, "label_encoder.pkl"), "rb") as f:
        le = pickle.load(f)
    return model, scaler, le


@st.cache_data
def load_retrieval_data():
    feature_vectors = np.load(os.path.join(FEATURES_DIR, "feature_vectors.npy"))
    metadata = pd.read_pickle(os.path.join(FEATURES_DIR, "retrieval_metadata.pkl"))
    return feature_vectors, metadata


def section_header(title: str):
    st.markdown(f"""<div style="display:flex;align-items:center;gap:0.8rem;margin:2.5rem 0 1.5rem 0;">
<span class="section-header-title">{title}</span>
<div style="flex:1;height:2px;background:linear-gradient(90deg,{ACCENT},{BORDER});border-radius:2px;"></div>
</div>""", unsafe_allow_html=True)


def render_nav_bar(current_page):
    st.markdown("""<div style="display:flex;flex-direction:column;align-items:center;padding:1.2rem 0 0.75rem;">
<p style="color:#94A3B8;font-size:0.7rem;font-weight:600;letter-spacing:3px;text-transform:uppercase;margin:0 0 0.75rem 0;font-family:'Plus Jakarta Sans',sans-serif;">Pilih Menu</p>
</div>""", unsafe_allow_html=True)

    col1, col2 = st.columns(2, gap="medium", vertical_alignment="center")

    with col1:
        if st.button(
            "🎨 Klasifikasi Batik",
            key="nav_klasifikasi",
            use_container_width=True,
            type="primary" if current_page == "klasifikasi" else "secondary"
        ):
            st.session_state.page = "klasifikasi"
            st.rerun()

    with col2:
        if st.button(
            "📊 Performa Model",
            key="nav_performa",
            use_container_width=True,
            type="primary" if current_page == "performa" else "secondary"
        ):
            st.session_state.page = "performa"
            st.rerun()

    st.markdown("""<style>
button[kind="primary"] {
    background: #0B1120 !important;
    color: #F59E0B !important;
    border: 1.5px solid #0B1120 !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 0.9rem !important;
    padding: 0.55rem 1.5rem !important;
    box-shadow: 0 3px 10px rgba(11,17,32,0.18) !important;
}
button[kind="secondary"] {
    background: #FFFFFF !important;
    color: #64748B !important;
    border: 1.5px solid #E2E8F0 !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 0.9rem !important;
    padding: 0.55rem 1.5rem !important;
    transition: all 0.2s ease !important;
}
button[kind="secondary"]:hover {
    border-color: #F59E0B !important;
    background: #FFFBEB !important;
    color: #0F172A !important;
}
</style>""", unsafe_allow_html=True)


def render_footer():
    st.markdown(FOOTER_HTML, unsafe_allow_html=True)


def render_error_card(message: str):
    st.markdown(f"""<div style="background:#FEF2F2;border:1px solid #FECACA;border-radius:12px;padding:1.5rem;text-align:center;">
<p style="color:#DC2626;font-weight:600;margin:0;"><i class="fas fa-exclamation-triangle" style="margin-right:0.5rem;"></i>{message}</p>
</div>""", unsafe_allow_html=True)