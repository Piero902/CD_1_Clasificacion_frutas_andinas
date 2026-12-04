import json
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from skimage.feature import hog, local_binary_pattern, graycomatrix, graycoprops

st.set_page_config(
    page_title="Clasificador de Frutas y Cultivos Andinos - PC3",
    page_icon="🌱",
    layout="centered",
)

BASE_DIR = Path(__file__).parent
MODELS_DIR = BASE_DIR / "models"


def find_artifact(filename: str) -> Path | None:
    for candidate in (MODELS_DIR / filename, BASE_DIR / filename):
        if candidate.exists():
            return candidate
    return None


def feat_rgb(rgb: np.ndarray) -> np.ndarray:
    partes = []
    for canal in range(3):
        h = cv2.calcHist([rgb], [canal], None, [16], [0, 256]).ravel()
        partes.append(h / (h.sum() + 1e-12))
    return np.concatenate(partes).astype(np.float32)


def feat_hog(gris: np.ndarray) -> np.ndarray:
    return hog(
        gris,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    ).astype(np.float32)


def feat_lbp(gris: np.ndarray) -> np.ndarray:
    lbp = local_binary_pattern(gris, P=8, R=1, method="uniform")
    h, _ = np.histogram(lbp.ravel(), bins=np.arange(11), range=(0, 10))
    return (h / (h.sum() + 1e-12)).astype(np.float32)


def feat_glcm(gris: np.ndarray) -> np.ndarray:
    props = ["contrast", "homogeneity", "energy", "correlation", "dissimilarity"]
    q = (gris // 16).astype(np.uint8)
    m = graycomatrix(
        q,
        distances=[1],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=16,
        symmetric=True,
        normed=True,
    )
    return np.concatenate([graycoprops(m, p).ravel() for p in props]).astype(np.float32)


def build_single_classic_feature(img_pil: Image.Image, rep_name: str, size: tuple[int, int]) -> np.ndarray:
    rgb = np.asarray(img_pil.convert("RGB").resize(size, Image.Resampling.BILINEAR), dtype=np.uint8)
    gris = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if rep_name == "RGB":
        return feat_rgb(rgb).reshape(1, -1)
    if rep_name == "HOG":
        return feat_hog(gris).reshape(1, -1)
    if rep_name == "LBP":
        return feat_lbp(gris).reshape(1, -1)
    if rep_name == "GLCM":
        return feat_glcm(gris).reshape(1, -1)
    if rep_name == "COMBINADO":
        return np.hstack([feat_rgb(rgb), feat_hog(gris), feat_lbp(gris), feat_glcm(gris)]).reshape(1, -1)
    raise ValueError(f"Representación no soportada para inferencia en Streamlit: {rep_name}")


@st.cache_resource
def load_artifacts():
    meta_path = find_artifact("metadata_pc3.json")
    if meta_path is None:
        return None, None
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    if meta["winner_type"] == "cnn":
        model_path = find_artifact("cnn_pc3_frutas_andinas.keras")
        if model_path is None:
            return meta, None
        import tensorflow as tf
        model = tf.keras.models.load_model(model_path)
    else:
        model_path = find_artifact("modelo_pc3_frutas_andinas.joblib")
        if model_path is None:
            return meta, None
        artefacto = joblib.load(model_path)
        model = artefacto["modelo"] if isinstance(artefacto, dict) and "modelo" in artefacto else artefacto
    return meta, model


st.title("Clasificador de Frutas y Cultivos Andinos Peruanos")
st.markdown(
    "Sistema de visión por computador (**Práctica Calificada 3**) que compara descriptores visuales "
    "tradicionales (RGB, HOG, LBP, GLCM, SIFT-BoVW) y una Red Neuronal Convolucional (CNN) para "
    "clasificar **lúcuma, chirimoya, aguaymanto, ají amarillo, rocoto y maíz morado**."
)

meta, model = load_artifacts()

with st.sidebar:
    st.header("Equipo de Trabajo")
    st.markdown(
        "- **Orellana Nolasco, Piero** — 20221409\n"
        "- **Sanchez Villena, Estefany** — 20221417\n"
        "- **Peraltilla Parraguez, Angel** — 20221413\n"
        "- **Morales Carlos, Mauricio** — 20221407"
    )
    if meta:
        st.divider()
        st.subheader("Modelo ganador cargado")
        st.write(f"**Enfoque:** {meta['winner_label']}")
        winner_f1 = meta["f1_macro_cnn"] if meta["winner_type"] == "cnn" else meta["f1_macro_ml"]
        winner_acc = meta["accuracy_cnn"] if meta["winner_type"] == "cnn" else meta["accuracy_ml"]
        st.write(f"**F1 Macro (Test):** {winner_f1:.4f}")
        st.write(f"**Accuracy (Test):** {winner_acc:.4f}")
        st.caption(
            f"Comparativa Test — CNN: F1 {meta['f1_macro_cnn']:.4f} | "
            f"{meta['ml_algorithm']} + {meta['ml_representation']}: F1 {meta['f1_macro_ml']:.4f}"
        )

if meta is None or model is None:
    st.warning(
        "No se encontraron los artefactos del modelo en `models/` ni en la raíz del proyecto. "
        "Copia `metadata_pc3.json` junto con `cnn_pc3_frutas_andinas.keras` (o "
        "`modelo_pc3_frutas_andinas.joblib`) dentro de la carpeta `models/`."
    )
    st.stop()

uploaded = st.file_uploader("Sube una fotografía del producto", type=["jpg", "jpeg", "png", "webp"])

if uploaded is not None:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Imagen cargada", use_container_width=True)

    size = tuple(meta["img_size"])
    if meta["winner_type"] == "cnn":
        # La capa Rescaling(1./255) forma parte del modelo Keras guardado; no dividir nuevamente entre 255.
        arr = np.asarray(image.resize(size, Image.Resampling.BILINEAR), dtype=np.float32)
        probs = model.predict(np.expand_dims(arr, axis=0), verbose=0)[0]
    else:
        feat = build_single_classic_feature(image, meta["ml_representation"], size)
        probs = model.predict_proba(feat)[0]

    classes = meta["classes"]
    trad = meta.get("trad", {c: c for c in classes})
    pred_idx = int(np.argmax(probs))
    pred_code = classes[pred_idx]
    pred_label = trad.get(pred_code, pred_code)
    confidence = float(probs[pred_idx]) * 100

    st.success(f"**Categoría predicha:** {pred_label} ({confidence:.2f}% de confianza)")

    df_probs = pd.DataFrame({
        "Categoría": [trad.get(c, c) for c in classes],
        "Probabilidad (%)": np.round(probs * 100, 2),
    }).sort_values("Probabilidad (%)", ascending=True)

    st.subheader("Distribución de probabilidades por clase")
    st.bar_chart(df_probs.set_index("Categoría"))
