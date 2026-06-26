import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

IMG_SIZE = 128


def preprocess_image(image_path):
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Cannot read image: {image_path}")

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    return img, gray


def extract_glcm(gray):
    glcm = graycomatrix(
        gray, distances=[1], angles=[0],
        levels=256, symmetric=True, normed=True
    )

    contrast = graycoprops(glcm, 'contrast')[0, 0]
    correlation = graycoprops(glcm, 'correlation')[0, 0]
    energy = graycoprops(glcm, 'energy')[0, 0]
    homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]

    return [contrast, correlation, energy, homogeneity]


def extract_lbp(gray, P=8, R=1, method='uniform'):
    lbp = local_binary_pattern(gray, P, R, method=method)
    n_bins = int(lbp.max() + 1)
    hist, _ = np.histogram(
        lbp.ravel(), bins=n_bins,
        range=(0, n_bins), density=True
    )
    return list(hist)


def extract_features(gray):
    glcm = extract_glcm(gray)
    lbp = extract_lbp(gray)
    return glcm + lbp
