import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

IMG_SIZE = 224
CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

st.set_page_config(page_title="Waste Classification CNN", page_icon="♻️")


@st.cache_resource
def load_model():
    return tf.keras.models.load_model("waste_classification_cnn.keras")


st.title("♻️ Waste Classification Using CNN")
st.write(
    "Deep Learning mini project using **MobileNetV2 transfer learning**. "
    "Upload a waste image and the model predicts its category."
)
st.caption("Classes: cardboard, glass, metal, paper, plastic, trash")

model = load_model()

uploaded = st.file_uploader("Upload a waste image", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    img = Image.open(uploaded).convert("RGB")
    st.image(img, caption="Uploaded image", use_container_width=True)

    arr = np.array(img.resize((IMG_SIZE, IMG_SIZE)), dtype="float32")
    arr = np.expand_dims(arr, axis=0)

    probs = model.predict(arr, verbose=0)[0]
    idx = int(np.argmax(probs))

    st.subheader(f"Predicted Waste: {CLASS_NAMES[idx].upper()}")
    st.metric("Confidence", f"{probs[idx] * 100:.2f} %")

    st.write("Class probabilities")
    st.bar_chart({name: float(p) * 100 for name, p in zip(CLASS_NAMES, probs)})

st.markdown("---")
st.caption("Made by Janani D | Deep Learning Mini Project (Ex.No 9)")
