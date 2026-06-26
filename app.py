import os
import pickle
import numpy as np
import pandas as pd
import streamlit as st
import cv2
from sklearn.metrics.pairwise import cosine_similarity
from utils import preprocess_image, extract_features

# ---------- KONFIGURASI ----------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "Batik Nitik 960")
MODEL_DIR = os.path.join(BASE_DIR, "models")
FEATURES_DIR = os.path.join(BASE_DIR, "features")

# PALET MODERN
PRIMARY   = "#0B1120"
ACCENT    = "#F59E0B"
ACCENT2   = "#2563EB"
BG_PAGE   = "#F8FAFC"
CARD_BG   = "#FFFFFF"
TEXT_DARK = "#0F172A"
TEXT_MUTED= "#64748B"
BORDER    = "#E2E8F0"

st.set_page_config(
    page_title="Klasifikasi Batik Nitik",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="collapsed"
)

import base64
from io import BytesIO
from PIL import Image as PILImage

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

batik_bg_base64 = get_image_base64(os.path.join(DATASET_PATH, "1 Sekar Kemuning 1.jpg"))

# ---------- CSS ----------
st.markdown(f"""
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
    border-color: #F59E0B !important;
    background: #FFFBEB !important;
}}
div[data-testid="stFileUploadDropzone"] button {{
    background-color: #0F172A !important;
    color: #FFFFFF !important;
    border-radius: 8px !important;
    padding: 0.5rem 1.8rem !important;
    font-weight: 600 !important;
    border: none !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    transition: all 0.2s !important;
}}
div[data-testid="stFileUploadDropzone"] button:hover {{
    background-color: #F59E0B !important;
    color: #0F172A !important;
}}
div[data-testid="stFileUploader"] small {{
    color: #F59E0B !important;
    font-weight: 500 !important;
}}
div[data-testid="stFileUploader"] [data-testid="stText"],
div[data-testid="stFileUploader"] [data-testid="stText"] span,
div[data-testid="stFileUploader"] [data-testid="stText"] p {{
    color: #F59E0B !important;
    font-weight: 500 !important;
}}
div[data-testid="stFileUploader"] > div:not([data-testid="stFileUploaderDropzone"]) * {{
    color: #F59E0B !important;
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
    color: #0F172A;
    margin-bottom: 0.5rem;
}}
.step-desc {{
    color: #64748B;
    font-size: 0.9rem;
    line-height: 1.6;
}}
.section-header-title {{
    color: #F59E0B !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 1.4rem !important;
    font-weight: 700 !important;
    white-space: nowrap !important;
}}
.section-header-title * {{
    color: #F59E0B !important;
}}
</style>
""", unsafe_allow_html=True)

# ---------- HERO SECTION ----------
st.markdown(f"""<div class="hero-fullbleed" style="background: #0B1120; background-image: radial-gradient(rgba(255,255,255,0.1) 1px, transparent 1px); background-size: 30px 30px; padding: 3rem 3rem 5rem;">

<div style="text-align:center;">
<p style="color:#F59E0B;font-weight:700;font-size:0.85rem;letter-spacing:2px;margin-bottom:1rem;text-transform:uppercase;">Data Mining - Kelompok 2</p>
<h1 style="color:#FFFFFF;font-size:clamp(2rem, 5vw, 3.5rem);font-weight:800;margin-bottom:2rem;line-height:1.2;">Klasifikasi Motif <span style="color:#F59E0B;">Batik Nitik</span></h1>

</div>
</div>
""", unsafe_allow_html=True)

# ---------- CARA KERJA SISTEM ----------
st.markdown("""<div style="text-align: center; margin-top: 3rem; margin-bottom: 2.5rem;">
<h2 style="color: #0F172A; font-size: 2rem; font-weight: 800; margin-bottom: 0.5rem;">Cara Kerja Sistem</h2>
<div style="width: 60px; height: 4px; background-color: #F59E0B; margin: 0 auto; border-radius: 2px;"></div>
</div>
""", unsafe_allow_html=True)

c1, c2, c3 = st.columns(3, gap="medium")
with c1:
    st.markdown("""<div class="step-card">
<div class="step-icon"><i class="fas fa-arrow-up-from-bracket"></i></div>
<div class="step-title">1. Upload</div>
<div class="step-desc">Pengguna mengunggah citra batik nitik yang ingin diklasifikasikan ke dalam sistem kami.</div>
</div>
""", unsafe_allow_html=True)
with c2:
    st.markdown("""<div class="step-card">
<div class="step-icon"><i class="fas fa-image"></i></div>
<div class="step-title">2. Analisis</div>
<div class="step-desc">Sistem mengekstraksi fitur tekstur menggunakan GLCM dan LBP untuk memproses pola unik Nitik.</div>
</div>
""", unsafe_allow_html=True)
with c3:
    st.markdown("""<div class="step-card">
<div class="step-icon"><i class="fas fa-bullseye"></i></div>
<div class="step-title">3. Hasil</div>
<div class="step-desc">Identifikasi kelas motif ditampilkan beserta persentase kemiripan (Cosine Similarity).</div>
</div>
""", unsafe_allow_html=True)

# ---------- UPLOAD GAMBAR ----------
st.markdown("""<div style="background:#FFFFFF;padding:2rem 2rem 0.5rem 2rem;border-radius:16px 16px 0 0;box-shadow:0 10px 40px rgba(0,0,0,0.08);max-width:760px;margin:3rem auto 0 auto;text-align:center;">
<div style="color:#F59E0B;font-size:1.6rem;font-weight:700;font-family:'Plus Jakarta Sans',sans-serif;margin-bottom:0.5rem;">Upload Gambar Batik</div>
<p style="color:#64748B;font-size:0.95rem;max-width:500px;margin:0 auto 0 auto;line-height:1.6;font-family:'Plus Jakarta Sans',sans-serif;">
Pilih foto motif batik nitik yang ingin diklasifikasikan. Sistem akan menganalisis tekstur dan mencocokkan dengan 960 gambar dataset.
</p>
</div>
""", unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    label="",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=False,
    key="batik_upload"
)

# ---------- LOAD MODEL ----------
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

def section_header(title: str, color: str = ACCENT2):
    st.markdown(f"""<div style="display:flex;align-items:center;gap:0.8rem;margin:2.5rem 0 1.5rem 0;">
<span class="section-header-title">{title}</span>
<div style="flex:1;height:2px;background:linear-gradient(90deg,#F59E0B,#E2E8F0);border-radius:2px;"></div>
</div>
""", unsafe_allow_html=True)

model, scaler, le = load_model()
feature_vectors, retrieval_metadata = load_retrieval_data()

# ---------- PROSES SETELAH UPLOAD ----------
if uploaded_file is not None:
    temp_path = os.path.join(BASE_DIR, "temp_upload.jpg")
    with open(temp_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    try:
        img_color, img_gray = preprocess_image(temp_path)
        features = np.array(extract_features(img_gray)).reshape(1, -1)
        features_scaled = scaler.transform(features)

        pred_encoded = model.predict(features_scaled)[0]
        pred_label = le.inverse_transform([pred_encoded])[0]

        # HEADER HASIL KLASIFIKASI (warna oranye)
        section_header('<i class="fas fa-search" style="color:#F59E0B;"></i> Hasil Klasifikasi', color=ACCENT)

        col_img, col_result = st.columns([1, 2], gap="large")

        with col_img:
            uploaded_b64 = img_array_to_base64(img_color)
            st.markdown(f"""<div style="background:{CARD_BG};border-radius:16px;overflow:hidden;border:1px solid {BORDER};box-shadow:0 4px 20px rgba(15,23,42,0.04);">
<div style="background:{PRIMARY};padding:0.6rem 1.2rem;font-size:0.7rem;font-weight:600;letter-spacing:1.5px;text-transform:uppercase;color:#94A3B8;">
<i class='fas fa-camera' style='margin-right:0.5rem;'></i>Gambar yang Diupload
</div>
<img src="data:image/jpeg;base64,{uploaded_b64}" style="width:100%;display:block;">
</div>
""", unsafe_allow_html=True)

        with col_result:
            st.markdown(f"""<div style="background:{PRIMARY};border-radius:16px;padding:2rem;border:1px solid rgba(245,158,11,0.2);box-shadow:0 8px 30px rgba(15,23,42,0.12);margin-bottom:1.5rem;">
<p style="color:#F59E0B;font-size:0.7rem;font-weight:600;letter-spacing:2.5px;text-transform:uppercase;margin:0 0 0.4rem 0;">Motif Terdeteksi</p>
<p style="color:#FFFFFF;font-size:2.2rem;font-weight:800;margin:0 0 0.8rem 0;line-height:1.2;">{pred_label}</p>
<span style="background:rgba(245,158,11,0.15);border:1px solid rgba(245,158,11,0.3);color:#FCD34D;padding:0.3rem 1rem;border-radius:30px;font-size:0.75rem;font-weight:500;">
<i class='fas fa-cog' style='margin-right:0.4rem;'></i>Model: {type(model).__name__}
</span>
</div>
""", unsafe_allow_html=True)

            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(features_scaled)[0]
                top3_idx = np.argsort(probs)[::-1][:3]

                rows_html = ""
                for rank, idx in enumerate(top3_idx, 1):
                    motif_name = le.inverse_transform([idx])[0]
                    pct = probs[idx] * 100
                    rows_html += f"""<div style="margin-bottom:0.9rem;">
<div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:0.3rem;">
<span style="font-size:0.9rem;font-weight:600;color:{PRIMARY};">{rank}. {motif_name}</span>
<span style="font-size:0.8rem;font-weight:700;color:{ACCENT};">{pct:.1f}%</span>
</div>
<div style="background:{BG_PAGE};border-radius:6px;height:8px;overflow:hidden;">
<div style="width:{min(pct,100):.1f}%;height:100%;background:linear-gradient(90deg,{ACCENT},{ACCENT2});border-radius:6px;"></div>
</div>
</div>
"""

                st.markdown(f"""<div style="background:{CARD_BG};border-radius:16px;padding:1.25rem 1.5rem;border:1px solid {BORDER};box-shadow:0 2px 12px rgba(15,23,42,0.04);">
<p style="font-size:0.7rem;font-weight:600;letter-spacing:1.5px;text-transform:uppercase;color:{TEXT_MUTED};margin:0 0 1rem 0;padding-bottom:0.6rem;border-bottom:1px solid {BORDER};">
<i class='fas fa-chart-bar' style='margin-right:0.4rem;'></i>Top 3 Prediksi
</p>
{rows_html}
</div>
""", unsafe_allow_html=True)

        # HEADER MOTIF PALING MIRIP (warna oranye)
        section_header('<i class="fas fa-trophy" style="color:#F59E0B;"></i> 5 Motif Paling Mirip', color=ACCENT)

        st.markdown(f"""<p style="color:{TEXT_MUTED};font-size:0.9rem;margin:-0.5rem 0 1.5rem 0;line-height:1.6;">
Diurutkan berdasarkan kemiripan fitur tekstur <strong style="color:{PRIMARY};">GLCM + LBP</strong> menggunakan <em>cosine similarity</em>.
</p>
""", unsafe_allow_html=True)

        similarities = cosine_similarity(features_scaled, feature_vectors)[0]
        top5_indices = np.argsort(similarities)[::-1][:5]

        rank_labels = [
            '<span style="display:inline-flex;align-items:center;justify-content:center;width:26px;height:26px;border-radius:50%;background:#F59E0B;color:#0F172A;font-weight:800;font-size:0.8rem;">1</span>',
            '<span style="display:inline-flex;align-items:center;justify-content:center;width:26px;height:26px;border-radius:50%;background:#94A3B8;color:#0F172A;font-weight:800;font-size:0.8rem;">2</span>',
            '<span style="display:inline-flex;align-items:center;justify-content:center;width:26px;height:26px;border-radius:50%;background:#CD7F32;color:#FFFFFF;font-weight:800;font-size:0.8rem;">3</span>',
            '<span style="display:inline-flex;align-items:center;justify-content:center;width:26px;height:26px;border-radius:50%;background:#1E293B;color:#FFFFFF;font-weight:800;font-size:0.8rem;">4</span>',
            '<span style="display:inline-flex;align-items:center;justify-content:center;width:26px;height:26px;border-radius:50%;background:#1E293B;color:#FFFFFF;font-weight:800;font-size:0.8rem;">5</span>',
        ]

        cols = st.columns(5, gap="medium")

        for i, idx in enumerate(top5_indices):
            row = retrieval_metadata.iloc[idx]
            img_path = os.path.join(DATASET_PATH, row["filename"])
            img = cv2.imread(img_path)
            if img is not None:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            else:
                img = np.full((200, 200, 3), 240, dtype=np.uint8)
                img = cv2.putText(img, "No Image", (30, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 100, 100), 1)

            motif_b64 = img_array_to_base64(img)

            with cols[i]:
                st.markdown(f"""<div style="background:{PRIMARY};border-radius:12px;padding:0.8rem;border:1px solid rgba(245,158,11,0.2);">
<div style="display:flex;align-items:center;justify-content:center;gap:6px;margin-bottom:0.5rem;">
{rank_labels[i]} <span style="font-weight:400;color:#94A3B8;">Rank {i+1}</span>
</div>
<img src="data:image/jpeg;base64,{motif_b64}" style="width:100%;border-radius:8px;margin-bottom:0.5rem;">
<p style="font-size:0.9rem;font-weight:700;color:#FFFFFF;margin:0 0 0.3rem 0;">{row['label']}</p>
<span style="background:rgba(255,255,255,0.1);color:#FCD34D;padding:0.15rem 0.6rem;border-radius:20px;border:1px solid rgba(245,158,11,0.3);">{similarities[idx]:.1%}</span>
</div>
""", unsafe_allow_html=True)

    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

# ---------- FOOTER ----------
st.markdown(f"""<div style="text-align:center;padding:1.5rem 0 0.5rem;border-top:1px solid {BORDER};margin-top:3rem;font-family:'Plus Jakarta Sans',sans-serif;">
<span style="font-size:0.8rem;letter-spacing:0.3px;color:{ACCENT2} !important;">
<i class="fas fa-users" style="margin-right:0.4rem;color:{ACCENT2} !important;"></i> Kelompok 2 &nbsp;&middot;&nbsp; Data Mining &nbsp;&middot;&nbsp; Klasifikasi Motif Batik Nitik dengan GLCM &amp; LBP
</span>
</div>
""", unsafe_allow_html=True)