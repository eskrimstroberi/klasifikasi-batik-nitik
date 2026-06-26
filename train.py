import os
import re
import pickle
import warnings
import numpy as np
import pandas as pd
import cv2
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from utils import preprocess_image, extract_glcm, extract_lbp

warnings.filterwarnings('ignore')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "Batik Nitik 960")
MODEL_DIR = os.path.join(BASE_DIR, "models")
FEATURES_DIR = os.path.join(BASE_DIR, "features")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(FEATURES_DIR, exist_ok=True)

print("=" * 50)
print("MEMUAT DATASET...")
print("=" * 50)

files = sorted([
    f for f in os.listdir(DATASET_PATH)
    if f.lower().endswith(('.jpg', '.jpeg', '.png'))
])
print(f"Jumlah gambar: {len(files)}")

records = []
errors = []
for file in files:
    img_path = os.path.join(DATASET_PATH, file)
    name = os.path.splitext(file)[0]
    name = re.sub(r'_rotate_\d+', '', name)
    name = re.sub(r'\s+\d+$', '', name).strip()

    try:
        img_color, img_gray = preprocess_image(img_path)
        glcm = extract_glcm(img_gray)
        lbp = extract_lbp(img_gray)

        records.append({
            "filename": file,
            "label": name,
            **{f"glcm_{i}": v for i, v in enumerate(glcm)},
            **{f"lbp_{i}": v for i, v in enumerate(lbp)}
        })
    except Exception as e:
        errors.append((file, str(e)))

if errors:
    print(f"Gagal memproses {len(errors)} file:")
    for f, e in errors[:5]:
        print(f"  {f}: {e}")

df = pd.DataFrame(records)
print(f"\nDataset shape: {df.shape}")
print(f"Jumlah kelas (motif unik): {df['label'].nunique()}")

print("\n" + "=" * 50)
print("SPLIT DATA & SCALING...")
print("=" * 50)

le = LabelEncoder()
y = le.fit_transform(df["label"])

feature_cols = [col for col in df.columns if col not in ['filename', 'label']]
X = df[feature_cols].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"Train size: {X_train_scaled.shape[0]}")
print(f"Test size: {X_test_scaled.shape[0]}")
print(f"Fitur per sampel: {X_train_scaled.shape[1]}")

print("\n" + "=" * 50)
print("TRAINING 4 MODEL DENGAN GRID SEARCH...")
print("=" * 50)

models_config = {
    "KNN": {
        "model": KNeighborsClassifier(),
        "params": {
            'n_neighbors': [3, 5, 7, 9, 11],
            'metric': ['euclidean', 'manhattan']
        }
    },
    "Random Forest": {
        "model": RandomForestClassifier(random_state=42),
        "params": {
            'n_estimators': [50, 100, 200],
            'max_depth': [10, 20, None],
            'criterion': ['gini', 'entropy']
        }
    },
    "Decision Tree": {
        "model": DecisionTreeClassifier(random_state=42),
        "params": {
            'criterion': ['gini', 'entropy'],
            'max_depth': [5, 10, 20, None],
            'min_samples_split': [2, 5, 10]
        }
    },
    "Logistic Regression": {
        "model": LogisticRegression(max_iter=2000, random_state=42),
        "params": {
            'C': [0.01, 0.1, 1, 10, 100]
        }
    }
}

results = []
best_accuracy = 0
best_model = None
best_model_name = None

for name, cfg in models_config.items():
    print(f"\n[{name}] Grid search...")
    grid = GridSearchCV(
        cfg["model"], cfg["params"],
        cv=5, scoring='accuracy', n_jobs=-1, verbose=0
    )
    grid.fit(X_train_scaled, y_train)

    y_pred = grid.best_estimator_.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)

    results.append({
        "Model": name,
        "Best Param": str(grid.best_params_),
        "CV Accuracy": round(grid.best_score_, 4),
        "Test Accuracy": round(acc, 4)
    })

    print(f"  Best params: {grid.best_params_}")
    print(f"  CV Accuracy: {grid.best_score_:.4f}")
    print(f"  Test Accuracy: {acc:.4f}")

    if acc > best_accuracy:
        best_accuracy = acc
        best_model = grid.best_estimator_
        best_model_name = name

results_df = pd.DataFrame(results)
print("\n" + "=" * 50)
print("HASIL PERBANDINGAN MODEL")
print("=" * 50)
print(results_df.to_string(index=False))
print(f"\nModel TERBAIK: {best_model_name}")
print(f"Test Accuracy: {best_accuracy:.4f}")

print("\n" + "=" * 50)
print("MENYIMPAN MODEL & FITUR...")
print("=" * 50)

with open(os.path.join(MODEL_DIR, "best_model.pkl"), "wb") as f:
    pickle.dump(best_model, f)
print(f"  best_model.pkl  ({type(best_model).__name__})")

with open(os.path.join(MODEL_DIR, "scaler.pkl"), "wb") as f:
    pickle.dump(scaler, f)

with open(os.path.join(MODEL_DIR, "label_encoder.pkl"), "wb") as f:
    pickle.dump(le, f)

X_all_scaled = scaler.transform(X)
np.save(os.path.join(FEATURES_DIR, "feature_vectors.npy"), X_all_scaled)
print(f"  feature_vectors.npy  ({X_all_scaled.shape})")

retrieval_df = df[["filename", "label"]].copy()
retrieval_df.to_pickle(os.path.join(FEATURES_DIR, "retrieval_metadata.pkl"))

print("\n[OK] Semua berhasil disimpan!")
print(f"  - Model: {MODEL_DIR}")
print(f"  - Features: {FEATURES_DIR}")
