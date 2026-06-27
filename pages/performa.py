import os
import pickle
import warnings
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay
)

from shared import (
    PRIMARY, ACCENT, ACCENT2, BG_PAGE, CARD_BG, TEXT_DARK, TEXT_MUTED, BORDER,
    DATASET_PATH, FEATURES_DIR, MODEL_DIR, BASE_DIR,
    section_header
)

warnings.filterwarnings('ignore')

sns.set_theme(style="whitegrid")
PLOT_BG = "#F8FAFC"

MODEL_CONFIGS = {
    "KNN": {
        "model": KNeighborsClassifier(n_neighbors=3, metric='manhattan'),
        "color": "#3B82F6"
    },
    "Random Forest": {
        "model": RandomForestClassifier(
            criterion='gini', max_depth=20, n_estimators=100, random_state=42
        ),
        "color": "#10B981"
    },
    "Decision Tree": {
        "model": DecisionTreeClassifier(
            criterion='entropy', max_depth=10, min_samples_split=2, random_state=42
        ),
        "color": "#F59E0B"
    },
    "Logistic Regression": {
        "model": LogisticRegression(C=10, max_iter=2000, random_state=42),
        "color": "#8B5CF6"
    }
}

@st.cache_data
def load_data_and_models():
    BASE = os.path.dirname(os.path.abspath(__file__))
    PROJ_DIR = os.path.dirname(BASE)

    features_path = os.path.join(PROJ_DIR, "features", "feature_vectors.npy")
    metadata_path = os.path.join(PROJ_DIR, "features", "retrieval_metadata.pkl")
    scaler_path = os.path.join(PROJ_DIR, "models", "scaler.pkl")
    encoder_path = os.path.join(PROJ_DIR, "models", "label_encoder.pkl")

    X = np.load(features_path)
    meta = pd.read_pickle(metadata_path)

    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)
    with open(encoder_path, "rb") as f:
        le = pickle.load(f)

    y = le.transform(meta["label"].values)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    results = []
    models_saved = {}

    for name, cfg in MODEL_CONFIGS.items():
        model = cfg["model"]
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        cm = confusion_matrix(y_test, y_pred)

        results.append({
            "name": name,
            "accuracy": acc,
            "model": model,
            "y_pred": y_pred,
            "report": report,
            "confusion_matrix": cm,
            "color": cfg["color"]
        })
        models_saved[name] = model

    results.sort(key=lambda r: r["accuracy"], reverse=True)
    best = results[0]

    return {
        "X_test": X_test,
        "y_test": y_test,
        "le": le,
        "results": results,
        "best": best,
        "models": models_saved
    }


def render():
    st.markdown(f"""<div class="hero-fullbleed" style="background: {PRIMARY}; background-image: radial-gradient(rgba(255,255,255,0.1) 1px, transparent 1px); background-size: 30px 30px; padding: 2.5rem 3rem 4rem;">
<div style="text-align:center;">
<p style="color:{ACCENT};font-weight:700;font-size:0.85rem;letter-spacing:2px;margin-bottom:0.5rem;text-transform:uppercase;">Data Team - Internal</p>
<h1 style="color:#FFFFFF;font-size:clamp(1.8rem, 4.5vw, 3.2rem);font-weight:800;margin-bottom:0.5rem;line-height:1.2;">Evaluasi <span style="color:{ACCENT};">Performa Model</span></h1>
<p style="color:#94A3B8;font-size:1rem;max-width:600px;margin:0 auto;">Halaman ini khusus untuk tim data — menampilkan metrik evaluasi, confusion matrix, dan perbandingan seluruh model</p>
</div>
</div>""", unsafe_allow_html=True)

    try:
        data = load_data_and_models()
    except Exception as e:
        st.markdown(f"""<div style="text-align:center;padding:3rem 1rem;">
<div style="background:#FEF2F2;border:1px solid #FECACA;border-radius:16px;padding:2rem;max-width:500px;margin:0 auto;">
<p style="color:#DC2626;font-size:1.1rem;font-weight:700;margin:0 0 0.5rem 0;"><i class="fas fa-exclamation-triangle" style="margin-right:0.5rem;"></i>Data Evaluasi Tidak Tersedia</p>
<p style="color:#64748B;font-size:0.9rem;margin:0;">Jalankan <code style="background:#F1F5F9;padding:0.2rem 0.5rem;border-radius:4px;">python train.py</code> terlebih dahulu atau restore file dengan <code style="background:#F1F5F9;padding:0.2rem 0.5rem;border-radius:4px;">git restore models/ features/</code></p>
</div>
</div>""", unsafe_allow_html=True)
        return

    results = data["results"]
    best = data["best"]
    le = data["le"]
    y_test = data["y_test"]

    # ---------- BEST MODEL CARD ----------
    col1, col2, col3 = st.columns(3, gap="medium")
    with col1:
        st.markdown(f"""<div style="background:{CARD_BG};border-radius:16px;padding:1.5rem;border:1px solid {BORDER};text-align:center;box-shadow:0 2px 12px rgba(15,23,42,0.04);">
<p style="font-size:0.7rem;font-weight:600;letter-spacing:1.5px;text-transform:uppercase;color:{TEXT_MUTED};margin:0 0 0.5rem 0;">Model Terbaik</p>
<p style="font-size:1.5rem;font-weight:800;color:{ACCENT};margin:0;">{best['name']}</p>
</div>""", unsafe_allow_html=True)
    with col2:
        st.markdown(f"""<div style="background:{CARD_BG};border-radius:16px;padding:1.5rem;border:1px solid {BORDER};text-align:center;box-shadow:0 2px 12px rgba(15,23,42,0.04);">
<p style="font-size:0.7rem;font-weight:600;letter-spacing:1.5px;text-transform:uppercase;color:{TEXT_MUTED};margin:0 0 0.5rem 0;">Test Accuracy</p>
<p style="font-size:1.5rem;font-weight:800;color:{PRIMARY};margin:0;">{best['accuracy']:.2%}</p>
</div>""", unsafe_allow_html=True)
    with col3:
        st.markdown(f"""<div style="background:{CARD_BG};border-radius:16px;padding:1.5rem;border:1px solid {BORDER};text-align:center;box-shadow:0 2px 12px rgba(15,23,42,0.04);">
<p style="font-size:0.7rem;font-weight:600;letter-spacing:1.5px;text-transform:uppercase;color:{TEXT_MUTED};margin:0 0 0.5rem 0;">Jumlah Kelas</p>
<p style="font-size:1.5rem;font-weight:800;color:{PRIMARY};margin:0;">{len(le.classes_)} motif</p>
</div>""", unsafe_allow_html=True)

    # ---------- CONFUSION MATRIX ----------
    section_header('<i class="fas fa-table-cells" style="color:#F59E0B;"></i> Confusion Matrix — Model Terbaik')

    cm = best["confusion_matrix"]
    n_classes = min(60, cm.shape[0])

    fig_cm, ax_cm = plt.subplots(figsize=(10, 8))
    fig_cm.patch.set_facecolor(PLOT_BG)
    ax_cm.set_facecolor(PLOT_BG)

    sns.heatmap(
        cm,
        xticklabels=False,
        yticklabels=False,
        cmap="YlOrRd",
        cbar_kws={"shrink": 0.7, "label": "Jumlah"},
        ax=ax_cm,
        annot=False
    )
    ax_cm.set_title(f"Confusion Matrix — {best['name']}", fontsize=14, fontweight="bold", pad=16)
    ax_cm.set_xlabel("Predicted Label", fontsize=11)
    ax_cm.set_ylabel("True Label", fontsize=11)

    st.pyplot(fig_cm)

    st.markdown(f"""<p style="color:{TEXT_MUTED};font-size:0.8rem;text-align:center;margin-top:0.5rem;">
Confusion matrix menampilkan jumlah prediksi benar (diagonal) vs kesalahan (off-diagonal) untuk setiap kelas
</p>""", unsafe_allow_html=True)

    # ---------- MODEL COMPARISON ----------
    section_header('<i class="fas fa-chart-simple" style="color:#F59E0B;"></i> Perbandingan Akurasi 4 Model')

    names = [r["name"] for r in results]
    accs = [r["accuracy"] * 100 for r in results]
    colors = [r["color"] for r in results]

    fig_bar, ax_bar = plt.subplots(figsize=(10, 5))
    fig_bar.patch.set_facecolor(PLOT_BG)
    ax_bar.set_facecolor(PLOT_BG)

    bars = ax_bar.bar(names, accs, color=colors, edgecolor="white", linewidth=1.5, width=0.55, zorder=3)
    for bar, acc in zip(bars, accs):
        ax_bar.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8,
                    f"{acc:.2f}%", ha="center", va="bottom", fontsize=11, fontweight="bold", color=TEXT_DARK)

    ax_bar.set_ylim(0, 105)
    ax_bar.set_ylabel("Test Accuracy (%)", fontsize=11, fontweight="semibold", color=TEXT_MUTED)
    ax_bar.tick_params(axis="x", labelsize=10)
    ax_bar.tick_params(axis="y", labelsize=9)
    ax_bar.set_axisbelow(True)
    ax_bar.yaxis.grid(True, alpha=0.3)

    sns.despine(left=True, bottom=True)
    st.pyplot(fig_bar)

    # ---------- DETAILED METRICS ----------
    section_header('<i class="fas fa-table" style="color:#F59E0B;"></i> Rincian Metrik per Model')

    metrics_data = []
    for r in results:
        report = r["report"]
        macro = report.get("macro avg", {})
        weighted = report.get("weighted avg", {})

        if not macro:
            macro = {"precision": 0, "recall": 0, "f1-score": 0}

        metrics_data.append({
            "Model": r["name"],
            "Accuracy": f"{r['accuracy']:.2%}",
            "Precision (Macro)": f"{macro.get('precision', 0):.4f}",
            "Recall (Macro)": f"{macro.get('recall', 0):.4f}",
            "F1-Score (Macro)": f"{macro.get('f1-score', 0):.4f}",
        })

    metrics_df = pd.DataFrame(metrics_data)
    metrics_html = metrics_df.to_html(index=False, escape=False, classes="metrics-table")

    st.markdown(f"""
<style>
.metrics-table {{
    width: 100%;
    border-collapse: collapse;
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 0.85rem;
    background: {CARD_BG};
    border-radius: 12px;
    overflow: hidden;
    box-shadow: 0 2px 12px rgba(15,23,42,0.04);
}}
.metrics-table thead th {{
    background: {PRIMARY};
    color: {ACCENT};
    padding: 0.8rem 1rem;
    text-align: left;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 1px;
    text-transform: uppercase;
}}
.metrics-table tbody td {{
    padding: 0.7rem 1rem;
    border-bottom: 1px solid {BORDER};
    color: {TEXT_DARK};
}}
.metrics-table tbody tr:hover {{
    background: #FFFBEB;
}}
</style>
{metrics_html}
""", unsafe_allow_html=True)

    # ---------- CLASSIFICATION REPORT (TOP 10) ----------
    section_header('<i class="fas fa-list" style="color:#F59E0B;"></i> Classification Report per Kelas — Model Terbaik')

    best_report = best["report"]
    per_class = []
    for cls_name, metrics in best_report.items():
        if cls_name in ["accuracy", "macro avg", "weighted avg"]:
            continue
        if not isinstance(metrics, dict):
            continue
        per_class.append({
            "Kelas": le.inverse_transform([int(float(cls_name))])[0] if cls_name.isdigit() else cls_name,
            "Precision": f"{metrics.get('precision', 0):.4f}",
            "Recall": f"{metrics.get('recall', 0):.4f}",
            "F1-Score": f"{metrics.get('f1-score', 0):.4f}",
            "Support": int(metrics.get('support', 0))
        })

    per_class_df = pd.DataFrame(per_class)
    per_class_df = per_class_df.sort_values("F1-Score", ascending=False).reset_index(drop=True)

    report_html = per_class_df.head(30).to_html(index=False, escape=False, classes="metrics-table")

    st.markdown(f"""
<style>
.metrics-table {{
    width: 100%;
    border-collapse: collapse;
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 0.85rem;
    background: {CARD_BG};
    border-radius: 12px;
    overflow: hidden;
    box-shadow: 0 2px 12px rgba(15,23,42,0.04);
}}
.metrics-table thead th {{
    background: {PRIMARY};
    color: {ACCENT};
    padding: 0.8rem 1rem;
    text-align: left;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 1px;
    text-transform: uppercase;
}}
.metrics-table tbody td {{
    padding: 0.7rem 1rem;
    border-bottom: 1px solid {BORDER};
    color: {TEXT_DARK};
}}
.metrics-table tbody tr:hover {{
    background: #FFFBEB;
}}
</style>
{report_html}
<p style="color:{TEXT_MUTED};font-size:0.8rem;margin-top:0.5rem;text-align:center;">Menampilkan 30 dari {len(per_class_df)} kelas (diurutkan berdasarkan F1-Score)</p>
""", unsafe_allow_html=True)

    # ---------- FEATURE IMPORTANCE (RF only) ----------
    best_model_obj = best["model"]
    if isinstance(best_model_obj, RandomForestClassifier) and hasattr(best_model_obj, "feature_importances_"):
        section_header('<i class="fas fa-ranking-star" style="color:#F59E0B;"></i> Feature Importance — Model Terbaik')

        importances = best_model_obj.feature_importances_
        n_features = len(importances)
        glcm_count = 4

        feature_names = [f"GLCM_{i}" for i in range(glcm_count)] + [f"LBP_{i}" for i in range(n_features - glcm_count)]

        imp_df = pd.DataFrame({
            "feature": feature_names,
            "importance": importances
        }).sort_values("importance", ascending=True)

        top_n = min(30, len(imp_df))
        imp_top = imp_df.tail(top_n)

        fig_imp, ax_imp = plt.subplots(figsize=(10, max(6, top_n * 0.28)))
        fig_imp.patch.set_facecolor(PLOT_BG)
        ax_imp.set_facecolor(PLOT_BG)

        bar_colors = [ACCENT if "GLCM" in f else "#3B82F6" for f in imp_top["feature"]]
        ax_imp.barh(range(len(imp_top)), imp_top["importance"].values, color=bar_colors, edgecolor="white", linewidth=0.8, zorder=3)
        ax_imp.set_yticks(range(len(imp_top)))
        ax_imp.set_yticklabels(imp_top["feature"].values, fontsize=9)
        ax_imp.set_xlabel("Importance", fontsize=11, fontweight="semibold", color=TEXT_MUTED)
        ax_imp.set_title(f"Top {top_n} Feature Importance — {best['name']}", fontsize=14, fontweight="bold", pad=15)
        ax_imp.tick_params(axis="x", labelsize=9)
        ax_imp.tick_params(axis="y", labelsize=8)
        ax_imp.set_axisbelow(True)
        ax_imp.xaxis.grid(True, alpha=0.3)
        sns.despine(left=True, bottom=True)

        st.pyplot(fig_imp)

        st.markdown(f"""<p style="color:{TEXT_MUTED};font-size:0.8rem;text-align:center;margin-top:0.5rem;">
<span style="display:inline-block;width:12px;height:12px;background:{ACCENT};border-radius:3px;margin-right:0.3rem;vertical-align:middle;"></span> GLCM
<span style="display:inline-block;width:12px;height:12px;background:#3B82F6;border-radius:3px;margin-right:0.3rem;margin-left:1rem;vertical-align:middle;"></span> LBP
</p>""", unsafe_allow_html=True)

    # ---------- DATASET INFO ----------
    section_header('<i class="fas fa-database" style="color:#F59E0B;"></i> Informasi Dataset')

    st.markdown(f"""<div style="background:{CARD_BG};border-radius:16px;padding:1.5rem 2rem;border:1px solid {BORDER};box-shadow:0 2px 12px rgba(15,23,42,0.04);">
<table style="width:100%;border-collapse:collapse;font-family:'Plus Jakarta Sans',sans-serif;font-size:0.9rem;">
<tr><td style="padding:0.5rem 1rem 0.5rem 0;color:{TEXT_MUTED};font-weight:500;">Total Gambar</td><td style="padding:0.5rem 0;color:{TEXT_DARK};font-weight:600;">960</td></tr>
<tr><td style="padding:0.5rem 1rem 0.5rem 0;color:{TEXT_MUTED};font-weight:500;">Jumlah Kelas Motif</td><td style="padding:0.5rem 0;color:{TEXT_DARK};font-weight:600;">{len(le.classes_)}</td></tr>
<tr><td style="padding:0.5rem 1rem 0.5rem 0;color:{TEXT_MUTED};font-weight:500;">Jumlah Fitur</td><td style="padding:0.5rem 0;color:{TEXT_DARK};font-weight:600;">{len(data['X_test'][0])} (4 GLCM + {len(data['X_test'][0]) - 4} LBP)</td></tr>
<tr><td style="padding:0.5rem 1rem 0.5rem 0;color:{TEXT_MUTED};font-weight:500;">Train / Test Split</td><td style="padding:0.5rem 0;color:{TEXT_DARK};font-weight:600;">80:20 (Stratified)</td></tr>
<tr><td style="padding:0.5rem 1rem 0.5rem 0;color:{TEXT_MUTED};font-weight:500;">Cross Validation</td><td style="padding:0.5rem 0;color:{TEXT_DARK};font-weight:600;">5-Fold</td></tr>
</table>
</div>""", unsafe_allow_html=True)
