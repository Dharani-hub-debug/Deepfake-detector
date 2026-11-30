import cv2
import numpy as np
import streamlit as st
import torch
from PIL import Image
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
    ViTForImageClassification,
    ViTImageProcessor,
)

st.set_page_config(page_title="Deepfake Detector", page_icon="🔍", layout="wide")

# -------------------------------------------------
# 1. Available models
#    real_ids: which class numbers mean "Real"
#    (None = work it out from the label names)
# -------------------------------------------------
MODELS = {
    "AI-Generated Image Detector (NYUAD) - modern AI images": {
        "id": "NYUAD-ComNets/NYUAD_AI-generated_images_detector",
        "real_ids": None,
        "crop_face": False,
    },
    "Face Deepfake Detector (ashish-001) - GAN faces / face swaps": {
        "id": "ashish-001/deepfake-detection-using-ViT",
        "real_ids": [1],          # model card: 0 = Fake, 1 = Real
        "crop_face": True,
    },
}

REAL_WORDS = ("real", "human", "authentic", "realism", "natural")


# -------------------------------------------------
# 2. Loading (cached so it only happens once)
# -------------------------------------------------
@st.cache_resource
def load_model(model_id):
    # Image processor: use the model's own settings if it has them,
    # otherwise fall back to the standard ViT settings (224x224, same normalisation)
    try:
        processor = AutoImageProcessor.from_pretrained(model_id)
    except (ValueError, OSError):
                processor = ViTImageProcessor(
            size={"height": 224, "width": 224},
            image_mean=[0.5, 0.5, 0.5],
            image_std=[0.5, 0.5, 0.5],
        )

    # Model: same idea, fall back to loading it directly as a ViT classifier
    try:
        model = AutoModelForImageClassification.from_pretrained(model_id)
    except (ValueError, OSError):
        model = ViTForImageClassification.from_pretrained(model_id)

    model.eval()
    return processor, model


@st.cache_resource
def load_face_detector():
    try:
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        return cv2.CascadeClassifier(path)
    except Exception:
        return None   # OpenCV not working: app will analyse the whole image


# -------------------------------------------------
# 3. Face cropping
# -------------------------------------------------
def crop_face(image, detector, margin=0.2):
    if detector is None:
        return None
    img = np.array(image)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    mx, my = int(w * margin), int(h * margin)
    x1, y1 = max(x - mx, 0), max(y - my, 0)
    x2, y2 = min(x + w + mx, img.shape[1]), min(y + h + my, img.shape[0])
    return Image.fromarray(img[y1:y2, x1:x2])


# -------------------------------------------------
# 4. Prediction
# -------------------------------------------------
def predict(image, processor, model, real_ids):
    inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=1)[0].tolist()

    id2label = model.config.id2label
    all_scores = {id2label[i]: p for i, p in enumerate(probs)}

    if real_ids is None:
        real_ids = [i for i, name in id2label.items()
                    if any(w in str(name).lower() for w in REAL_WORDS)]
    if not real_ids:
        return None, None, None, all_scores   # could not identify the "real" class

    real_prob = sum(probs[i] for i in real_ids)
    fake_prob = 1.0 - real_prob
    label = "Real" if real_prob >= fake_prob else "Fake"
    return label, fake_prob, real_prob, all_scores


# -------------------------------------------------
# 5. User interface
# -------------------------------------------------
st.title("🔍 AI-Powered Deepfake Image Detector")

choice = st.sidebar.selectbox("Choose a detection model", list(MODELS.keys()))
cfg = MODELS[choice]
st.sidebar.caption(f"Model: `{cfg['id']}`")
st.sidebar.caption("Face crop: " + ("ON" if cfg["crop_face"] else "OFF (whole image)"))

with st.spinner("Loading the AI model... (first time downloads ~340 MB)"):
    processor, model = load_model(cfg["id"])
    detector = load_face_detector()

uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "webp"])

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file).convert("RGB")
    except Exception:
        st.error("Could not read this file. Please upload a valid image.")
        st.stop()

    face = crop_face(image, detector) if cfg["crop_face"] else None

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Uploaded image")
        st.image(image, width=300)
        if cfg["crop_face"]:
            if face is not None:
                st.subheader("Detected face (sent to the model)")
                st.image(face, width=200)
            else:
                st.warning("No face detected. The whole image will be analysed.")

    with col2:
        st.subheader("Analysis")

        if st.button("Analyse Image", type="primary"):
            to_analyse = face if face is not None else image

            with st.spinner("Analysing..."):
                label, fake_prob, real_prob, all_scores = predict(
                    to_analyse, processor, model, cfg["real_ids"]
                )

            if label is None:
                st.error("Could not tell which class means 'Real' for this model. "
                         "Raw labels are shown below. Please send them to your guide.")
            else:
                if label == "Fake":
                    st.error("Prediction: **FAKE** (likely AI-generated or manipulated)")
                else:
                    st.success("Prediction: **REAL** (likely a genuine photo)")

                confidence = max(fake_prob, real_prob)
                st.metric("Confidence", f"{confidence * 100:.2f}%")
                st.write(f"Fake: {fake_prob * 100:.2f}%")
                st.progress(fake_prob)
                st.write(f"Real: {real_prob * 100:.2f}%")
                st.progress(real_prob)

                if confidence < 0.70:
                    st.warning("Low confidence: the model is unsure about this image.")

            with st.expander("Raw model output (all classes)"):
                for name, p in all_scores.items():
                    st.write(f"{name}: {p * 100:.2f}%")
else:
    st.info("👆 Upload an image to begin.")

st.divider()
st.caption("Note: These are research models. Results are predictions, not proof.")