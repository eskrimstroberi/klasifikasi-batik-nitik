import os
import numpy as np
import streamlit as st
import cv2
from datetime import datetime
from sklearn.metrics.pairwise import cosine_similarity
from shared import (
    PRIMARY, ACCENT, ACCENT2, BG_PAGE, CARD_BG, TEXT_DARK, TEXT_MUTED, BORDER,
    DATASET_PATH, BASE_DIR,
    get_image_base64, img_array_to_base64,
    load_model, load_retrieval_data, section_header
)
from utils import preprocess_image, extract_features
from filosofi import get_philosophy


def render():
    model, scaler, le = None, None, None
    feature_vectors, retrieval_metadata = None, None
    model_loaded = False

    try:
        model, scaler, le = load_model()
        feature_vectors, retrieval_metadata = load_retrieval_data()
        model_loaded = True
    except Exception as e:
        pass

    # ---------- HERO ----------
    st.markdown(f"""<div class="hero-fullbleed" style="background: {PRIMARY}; background-image: radial-gradient(rgba(255,255,255,0.1) 1px, transparent 1px); background-size: 30px 30px; padding: 2.5rem 3rem 4rem;">
<div style="text-align:center;">
<p style="color:{ACCENT};font-weight:700;font-size:0.85rem;letter-spacing:2px;margin-bottom:0.5rem;text-transform:uppercase;">Data Mining - Kelompok 2</p>
<h1 style="color:#FFFFFF;font-size:clamp(1.8rem, 4.5vw, 3.2rem);font-weight:800;margin-bottom:0.5rem;line-height:1.2;">Klasifikasi Motif <span style="color:{ACCENT};">Batik Nitik</span></h1>
<p style="color:#94A3B8;font-size:1rem;max-width:600px;margin:0 auto;">Upload gambar batik nitik, sistem akan mengenali motif dan menampilkan informasi filosofinya</p>
</div>
</div>""", unsafe_allow_html=True)

    if not model_loaded:
        st.markdown(f"""<div style="text-align:center;padding:3rem 1rem;">
<div style="background:#FEF2F2;border:1px solid #FECACA;border-radius:16px;padding:2rem;max-width:500px;margin:0 auto;">
<p style="color:#DC2626;font-size:1.1rem;font-weight:700;margin:0 0 0.5rem 0;"><i class="fas fa-exclamation-triangle" style="margin-right:0.5rem;"></i>Model Belum Tersedia</p>
<p style="color:#64748B;font-size:0.9rem;margin:0;">Jalankan <code style="background:#F1F5F9;padding:0.2rem 0.5rem;border-radius:4px;">python train.py</code> terlebih dahulu atau restore file model dengan <code style="background:#F1F5F9;padding:0.2rem 0.5rem;border-radius:4px;">git restore models/ features/</code></p>
</div>
</div>""", unsafe_allow_html=True)
        return

    # ---------- CARA KERJA ----------
    st.markdown("""<div style="text-align: center; margin-top: 2.5rem; margin-bottom: 2rem;">
<h2 style="color: #0F172A; font-size: 1.8rem; font-weight: 800; margin-bottom: 0.5rem;">Cara Kerja Sistem</h2>
<div style="width: 60px; height: 4px; background-color: #F59E0B; margin: 0 auto; border-radius: 2px;"></div>
</div>""", unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        st.markdown("""<div class="step-card">
<div class="step-icon"><i class="fas fa-arrow-up-from-bracket"></i></div>
<div class="step-title">1. Upload</div>
<div class="step-desc">Pengguna mengunggah citra batik nitik yang ingin diklasifikasikan ke dalam sistem kami.</div>
</div>""", unsafe_allow_html=True)
    with c2:
        st.markdown("""<div class="step-card">
<div class="step-icon"><i class="fas fa-image"></i></div>
<div class="step-title">2. Analisis</div>
<div class="step-desc">Sistem mengekstraksi fitur tekstur menggunakan GLCM dan LBP untuk memproses pola unik Nitik.</div>
</div>""", unsafe_allow_html=True)
    with c3:
        st.markdown("""<div class="step-card">
<div class="step-icon"><i class="fas fa-bullseye"></i></div>
<div class="step-title">3. Hasil</div>
<div class="step-desc">Identifikasi kelas motif ditampilkan beserta persentase kemiripan (Cosine Similarity) dan filosofi motif.</div>
</div>""", unsafe_allow_html=True)

    # ---------- UPLOAD ----------
    st.markdown(f"""<div style="background:#FFFFFF;padding:2rem 2rem 0.5rem 2rem;border-radius:16px 16px 0 0;box-shadow:0 10px 40px rgba(0,0,0,0.08);max-width:760px;margin:3rem auto 0 auto;text-align:center;">
<div style="color:{ACCENT};font-size:1.6rem;font-weight:700;font-family:'Plus Jakarta Sans',sans-serif;margin-bottom:0.5rem;">Upload Gambar Batik</div>
<p style="color:#64748B;font-size:0.95rem;max-width:500px;margin:0 auto 0 auto;line-height:1.6;font-family:'Plus Jakarta Sans',sans-serif;">
Pilih foto motif batik nitik yang ingin diklasifikasikan. Sistem akan menganalisis tekstur dan mencocokkan dengan 960 gambar dataset.
</p>
</div>""", unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        label="Upload gambar batik",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=False,
        key="batik_upload",
        label_visibility="collapsed"
    )

    # ---------- HISTORY (session) ----------
    if "history" not in st.session_state:
        st.session_state.history = []

    # ---------- PROSES ----------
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

            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(features_scaled)[0]
                confidence = float(np.max(probs))
            else:
                confidence = 0.0

            # ---------- SIMPAN HISTORY ----------
            st.session_state.history.append({
                "timestamp": datetime.now().strftime("%H:%M:%S"),
                "filename": uploaded_file.name,
                "motif": pred_label,
                "confidence": f"{confidence:.1%}"
            })

            # ---------- HASIL KLASIFIKASI ----------
            section_header('<i class="fas fa-search" style="color:#F59E0B;"></i> Hasil Klasifikasi')

            col_img, col_result = st.columns([1, 2], gap="large")

            with col_img:
                uploaded_b64 = img_array_to_base64(img_color)
                st.markdown(f"""<div style="background:{CARD_BG};border-radius:16px;overflow:hidden;border:1px solid {BORDER};box-shadow:0 4px 20px rgba(15,23,42,0.04);">
<div style="background:{PRIMARY};padding:0.6rem 1.2rem;font-size:0.7rem;font-weight:600;letter-spacing:1.5px;text-transform:uppercase;color:#94A3B8;">
<i class='fas fa-camera' style='margin-right:0.5rem;'></i>Gambar yang Diupload
</div>
<img src="data:image/jpeg;base64,{uploaded_b64}" style="width:100%;display:block;">
</div>""", unsafe_allow_html=True)

            with col_result:
                st.markdown(f"""<div style="background:{PRIMARY};border-radius:16px;padding:2rem;border:1px solid rgba(245,158,11,0.2);box-shadow:0 8px 30px rgba(15,23,42,0.12);margin-bottom:1.5rem;">
<p style="color:{ACCENT};font-size:0.7rem;font-weight:600;letter-spacing:2.5px;text-transform:uppercase;margin:0 0 0.4rem 0;">Motif Terdeteksi</p>
<p style="color:#FFFFFF;font-size:2rem;font-weight:800;margin:0 0 1rem 0;line-height:1.2;">{pred_label}</p>
<span style="background:rgba(245,158,11,0.15);border:1px solid rgba(245,158,11,0.3);color:#FCD34D;padding:0.3rem 1rem;border-radius:30px;font-size:0.75rem;font-weight:500;">
<i class='fas fa-cog' style='margin-right:0.4rem;'></i>Model: {type(model).__name__}
</span>
</div>""", unsafe_allow_html=True)

                # ---------- GAMBAR REFERENSI (motif dari dataset) ----------
                ref_mask = retrieval_metadata["label"] == pred_label
                ref_path = None
                if ref_mask.any():
                    ref_row = retrieval_metadata[ref_mask].iloc[0]
                    ref_path = os.path.join(DATASET_PATH, ref_row["filename"])

                # ---------- FILOSOFI (dengan gambar referensi) ----------
                philosophy = get_philosophy(pred_label)
                if philosophy:
                    ref_b64 = ""
                    if ref_path and os.path.exists(ref_path):
                        ref_b64 = get_image_base64(ref_path)

                    if ref_b64:
                        st.markdown(f"""<div style="display:flex;gap:1rem;background:linear-gradient(135deg,#FFFBEB,#FEF3C7);border:1px solid #FDE68A;border-radius:16px;padding:0;margin-bottom:1.5rem;overflow:hidden;">
<div style="flex:0 0 120px;min-height:120px;background:{PRIMARY};display:flex;align-items:center;justify-content:center;">
<img src="data:image/jpeg;base64,{ref_b64}" style="width:100%;height:120px;object-fit:cover;display:block;">
</div>
<div style="flex:1;padding:1rem 1.25rem;">
<p style="font-size:0.65rem;font-weight:600;letter-spacing:1.5px;text-transform:uppercase;color:#B45309;margin:0 0 0.3rem 0;">
<i class="fas fa-book-open" style="margin-right:0.4rem;"></i>Filosofi Motif
</p>
<p style="color:#92400E;font-size:0.9rem;font-weight:500;margin:0;line-height:1.6;">{philosophy}</p>
</div>
</div>""", unsafe_allow_html=True)
                    else:
                        st.markdown(f"""<div style="background:linear-gradient(135deg,#FFFBEB,#FEF3C7);border:1px solid #FDE68A;border-radius:16px;padding:1rem 1.25rem;margin-bottom:1.5rem;">
<p style="font-size:0.65rem;font-weight:600;letter-spacing:1.5px;text-transform:uppercase;color:#B45309;margin:0 0 0.3rem 0;">
<i class="fas fa-book-open" style="margin-right:0.4rem;"></i>Filosofi Motif
</p>
<p style="color:#92400E;font-size:0.9rem;font-weight:500;margin:0;line-height:1.6;">{philosophy}</p>
</div>""", unsafe_allow_html=True)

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
</div>"""

                    st.markdown(f"""<div style="background:{CARD_BG};border-radius:16px;padding:1.25rem 1.5rem;border:1px solid {BORDER};box-shadow:0 2px 12px rgba(15,23,42,0.04);">
<p style="font-size:0.7rem;font-weight:600;letter-spacing:1.5px;text-transform:uppercase;color:{TEXT_MUTED};margin:0 0 1rem 0;padding-bottom:0.6rem;border-bottom:1px solid {BORDER};">
<i class='fas fa-chart-bar' style='margin-right:0.4rem;'></i>Top 3 Prediksi
</p>
{rows_html}
</div>""", unsafe_allow_html=True)

            # ---------- 5 MOTIF PALING MIRIP ----------
            section_header('<i class="fas fa-trophy" style="color:#F59E0B;"></i> 5 Motif Paling Mirip')

            st.markdown(f"""<p style="color:{TEXT_MUTED};font-size:0.9rem;margin:-0.5rem 0 1.5rem 0;line-height:1.6;">
Diurutkan berdasarkan kemiripan fitur tekstur <strong style="color:{PRIMARY};">GLCM + LBP</strong> menggunakan <em>cosine similarity</em>.
</p>""", unsafe_allow_html=True)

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
</div>""", unsafe_allow_html=True)

        except Exception as e:
            st.markdown(f"""<div style="background:#FEF2F2;border:1px solid #FECACA;border-radius:12px;padding:1rem;margin-top:1rem;text-align:center;">
<p style="color:#DC2626;font-weight:600;margin:0;"><i class="fas fa-exclamation-triangle" style="margin-right:0.5rem;"></i>Gagal memproses gambar: {e}</p>
</div>""", unsafe_allow_html=True)
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

    # ---------- HISTORY ----------
    if st.session_state.history:
        st.markdown("""<div style="margin-top:3rem;">""", unsafe_allow_html=True)
        section_header('<i class="fas fa-clock-rotate" style="color:#F59E0B;"></i> Riwayat Pengecekan')

        history_html = """<div style="background:#FFFFFF;border-radius:16px;overflow:hidden;border:1px solid #E2E8F0;box-shadow:0 2px 12px rgba(15,23,42,0.04);">
<table style="width:100%;border-collapse:collapse;font-family:'Plus Jakarta Sans',sans-serif;">
<thead>
<tr style="background:#0B1120;">
<th style="padding:0.8rem 1rem;text-align:left;color:#F59E0B;font-size:0.75rem;font-weight:600;letter-spacing:1px;text-transform:uppercase;border-bottom:1px solid rgba(245,158,11,0.2);">#</th>
<th style="padding:0.8rem 1rem;text-align:left;color:#F59E0B;font-size:0.75rem;font-weight:600;letter-spacing:1px;text-transform:uppercase;border-bottom:1px solid rgba(245,158,11,0.2);">Waktu</th>
<th style="padding:0.8rem 1rem;text-align:left;color:#F59E0B;font-size:0.75rem;font-weight:600;letter-spacing:1px;text-transform:uppercase;border-bottom:1px solid rgba(245,158,11,0.2);">File</th>
<th style="padding:0.8rem 1rem;text-align:left;color:#F59E0B;font-size:0.75rem;font-weight:600;letter-spacing:1px;text-transform:uppercase;border-bottom:1px solid rgba(245,158,11,0.2);">Motif</th>
<th style="padding:0.8rem 1rem;text-align:left;color:#F59E0B;font-size:0.75rem;font-weight:600;letter-spacing:1px;text-transform:uppercase;border-bottom:1px solid rgba(245,158,11,0.2);">Confidence</th>
</tr>
</thead>
<tbody>"""
        for i, h in enumerate(reversed(st.session_state.history), 1):
            bg = "#FFFFFF" if i % 2 == 1 else "#F8FAFC"
            history_html += f"""<tr style="background:{bg};">
<td style="padding:0.7rem 1rem;color:#64748B;font-size:0.85rem;border-bottom:1px solid #F1F5F9;">{i}</td>
<td style="padding:0.7rem 1rem;color:#0F172A;font-size:0.85rem;border-bottom:1px solid #F1F5F9;">{h['timestamp']}</td>
<td style="padding:0.7rem 1rem;color:#0F172A;font-size:0.85rem;border-bottom:1px solid #F1F5F9;">{h['filename']}</td>
<td style="padding:0.7rem 1rem;color:#0F172A;font-size:0.85rem;font-weight:600;border-bottom:1px solid #F1F5F9;">{h['motif']}</td>
<td style="padding:0.7rem 1rem;color:#F59E0B;font-size:0.85rem;font-weight:700;border-bottom:1px solid #F1F5F9;">{h['confidence']}</td>
</tr>"""
        history_html += "</tbody></table></div>"
        st.markdown(history_html, unsafe_allow_html=True)

        if st.button("🗑️ Hapus Riwayat", type="secondary", use_container_width=False):
            st.session_state.history = []
            st.rerun()
