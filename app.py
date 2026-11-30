import streamlit as st
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

# -------------------------------------------------
# 1. Page settings
# -------------------------------------------------
st.set_page_config(page_title="Deepfake Detector", page_icon="🔍", layout="wide")

MODEL_NAME = "ashish-001/deepfake-detection-using-ViT"

# The model card says: class 0 = Fake, class 1 = Real
LABELS = {0: "Fake", 1: "Real"}


# -------------------------------------------------
# 2. Load the model once and reuse it
#    (@st.cache_resource stops it reloading on every click)
# -------------------------------------------------
@st.cache_resource
def load_model():
    processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
    model = AutoModelForImageClassification.from_pretrained(MODEL_NAME)
    model.eval()
    return processor, model


# -------------------------------------------------
# 3. Prediction function
# -------------------------------------------------
def predict(image, processor, model):
    # Convert the image into the numbers the model expects
    inputs = processor(images=image, return_tensors="pt")

    # Run the neural network (no_grad = prediction only, faster)
    with torch.no_grad():
        outputs = model(**inputs)

    logits = outputs.logits                       # raw scores, shape [1, 2]
    probs = torch.softmax(logits, dim=1)[0]       # convert to probabilities

    fake_prob = probs[0].item()
    real_prob = probs[1].item()
    pred_class = int(torch.argmax(probs).item())

    return LABELS[pred_class], fake_prob, real_prob


# -------------------------------------------------
# 4. User interface
# -------------------------------------------------
st.title("🔍 AI-Powered Deepfake Image Detector")
st.write(
    "Upload a face image. A pretrained **Vision Transformer (ViT)** model "
    "will predict whether it is **Real** or **Fake** (AI-generated / manipulated)."
)

with st.spinner("Loading the AI model..."):
    processor, model = load_model()

uploaded_file = st.file_uploader(
    "Choose an image", type=["jpg", "jpeg", "png", "webp"]
)

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file).convert("RGB")
    except Exception:
        st.error("Could not read this file. Please upload a valid image.")
        st.stop()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Uploaded image")
        st.image(image, width=350)
        st.caption(f"Size: {image.width} × {image.height} pixels")

    with col2:
        st.subheader("Analysis")

        if st.button("Analyse Image", type="primary"):
            with st.spinner("Analysing..."):
                label, fake_prob, real_prob = predict(image, processor, model)

            confidence = max(fake_prob, real_prob)

            if label == "Fake":
                st.error(f"Prediction: **FAKE** (likely AI-generated or manipulated)")
            else:
                st.success(f"Prediction: **REAL** (likely a genuine photo)")

            st.metric("Confidence", f"{confidence * 100:.2f}%")

            st.write("**Class probabilities**")
            st.write(f"Fake: {fake_prob * 100:.2f}%")
            st.progress(fake_prob)
            st.write(f"Real: {real_prob * 100:.2f}%")
            st.progress(real_prob)

            if confidence < 0.70:
                st.warning(
                    "Low confidence: the model is unsure about this image. "
                    "Treat this result with extra caution."
                )
else:
    st.info("👆 Upload an image to begin.")

st.divider()
st.caption(
    "Note: This is a research model. Its result is a prediction, "
    "not proof that an image is real or fake."
)