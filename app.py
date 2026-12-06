"""
Waste Classification Using CNN - Streamlit web app
Deep Learning Mini Project (Ex.No 9) | MobileNetV2 transfer learning
Author: Janani D
"""
import os
import random

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

# ---------------------------------------------------------------- config
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "waste_classification_cnn.keras")
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
SHOT_DIR = os.path.join(BASE_DIR, "screenshots")

IMG_SIZE = 224
CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

# Values from the lab record (update if you retrain the model)
TRAIN_ACC = 89.52
VAL_ACC = 88.71

INFO = {
    "cardboard": ("📦", "Dry / recyclable bin", "Flatten boxes and keep them dry before recycling."),
    "glass": ("🍾", "Glass recycling bin", "Rinse bottles and jars; remove caps. Do not mix with ceramics."),
    "metal": ("🥫", "Metal recycling bin", "Rinse cans and tins. Metal is infinitely recyclable."),
    "paper": ("📄", "Paper recycling bin", "Keep paper clean and dry. Greasy or wet paper is not recyclable."),
    "plastic": ("🧴", "Plastic recycling bin", "Rinse containers and check the recycling number on the label."),
    "trash": ("🗑️", "General waste bin", "Non-recyclable items go to general waste. Reduce and reuse first."),
}

st.set_page_config(page_title="Waste Classification CNN", page_icon="♻️", layout="wide")

if "history" not in st.session_state:
    st.session_state.history = []
if "last" not in st.session_state:
    st.session_state.last = None
if "sample_path" not in st.session_state:
    st.session_state.sample_path = None


# ---------------------------------------------------------------- helpers
@st.cache_resource(show_spinner="Loading model...")
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)


def predict_images(model, images):
    batch = np.stack(
        [np.array(im.convert("RGB").resize((IMG_SIZE, IMG_SIZE)), dtype="float32") for im in images]
    )
    return model.predict(batch, verbose=0)


def dataset_available():
    return os.path.isdir(DATASET_DIR) and any(
        os.path.isdir(os.path.join(DATASET_DIR, c)) for c in CLASS_NAMES
    )


def class_images(cls):
    folder = os.path.join(DATASET_DIR, cls)
    if not os.path.isdir(folder):
        return []
    return sorted(
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    )


@st.cache_data(show_spinner="Evaluating on the validation split...")
def evaluate_validation():
    model = load_model()
    ds = tf.keras.utils.image_dataset_from_directory(
        DATASET_DIR, validation_split=0.2, subset="validation", seed=42,
        image_size=(IMG_SIZE, IMG_SIZE), batch_size=32,
    )
    y_true, y_pred = [], []
    for x, y in ds:
        p = model.predict(x, verbose=0)
        y_true.extend(y.numpy().tolist())
        y_pred.extend(np.argmax(p, axis=1).tolist())
    return np.array(y_true), np.array(y_pred), list(ds.class_names)


def show_result(res, min_conf, show_probs, show_tip):
    probs = res["probs"]
    idx = int(np.argmax(probs))
    name = CLASS_NAMES[idx]
    conf = float(probs[idx]) * 100
    emoji, bin_name, tip = INFO[name]

    c1, c2 = st.columns([1, 1])
    with c1:
        st.image(res["image"], caption=res["source"], use_container_width=True)
    with c2:
        st.subheader(f"{emoji} Predicted: {name.upper()}")
        st.metric("Confidence", f"{conf:.2f} %")
        st.progress(min(int(conf), 100))
        if conf < min_conf:
            st.warning(
                f"Confidence is below your minimum of {min_conf}%. "
                "The result is uncertain - try a clearer photo."
            )
        else:
            st.success(f"Confident prediction. Suggested bin: **{bin_name}**")
        if show_tip:
            st.info(f"♻️ {tip}")
        top3 = np.argsort(probs)[::-1][:3]
        st.write("**Top 3 predictions**")
        for i in top3:
            st.write(f"{INFO[CLASS_NAMES[i]][0]} {CLASS_NAMES[i].capitalize()} - {probs[i] * 100:.2f}%")
    if show_probs:
        df = pd.DataFrame({"Probability (%)": probs * 100}, index=[c.capitalize() for c in CLASS_NAMES])
        st.write("**All class probabilities**")
        st.bar_chart(df)


# ---------------------------------------------------------------- model
if not os.path.exists(MODEL_PATH):
    st.error(
        "Model file `waste_classification_cnn.keras` not found. "
        "Upload it to the same folder as `app.py` in the GitHub repository."
    )
    st.stop()

model = load_model()

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("## ♻️ Waste Classifier")
    st.caption("MobileNetV2 + Transfer Learning · TensorFlow/Keras")
    min_conf = st.slider(
        "Minimum confidence", 0, 100, 70,
        help="Predictions below this confidence are flagged as uncertain.",
    )
    show_probs = st.toggle("Show all class probabilities", value=True)
    show_tip = st.toggle("Show recycling tip", value=True)
    st.divider()
    st.metric("Validation accuracy", f"{VAL_ACC:.2f}%")
    st.caption(f"Model parameters: {model.count_params():,}")
    st.caption(f"Classes: {len(CLASS_NAMES)}")
    st.caption(f"Input size: {IMG_SIZE} x {IMG_SIZE}")
    st.divider()
    if st.button("Clear prediction history", use_container_width=True):
        st.session_state.history = []
        st.session_state.last = None
        st.session_state.sample_path = None
        st.rerun()

# ---------------------------------------------------------------- header
st.title("♻️ Waste Classification Using CNN")
st.caption(
    "Classify waste images as cardboard, glass, metal, paper, plastic or trash "
    "with confidence scores and recycling tips."
)

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["🔍 Classify image", "📁 Batch classification", "📊 Model performance",
     "🗂️ Dataset explorer", "ℹ️ About"]
)

# ---------------------------------------------------------------- tab 1
with tab1:
    if dataset_available():
        st.write("**Try a sample image or upload your own:**")
        cols = st.columns(len(CLASS_NAMES))
        for col, cls in zip(cols, CLASS_NAMES):
            if col.button(f"{INFO[cls][0]} {cls.capitalize()} sample", use_container_width=True, key=f"s_{cls}"):
                imgs = class_images(cls)
                if imgs:
                    st.session_state.sample_path = random.choice(imgs)

    uploaded = st.file_uploader("Upload a waste image", type=["jpg", "jpeg", "png"], key="single")

    image, source = None, None
    if uploaded is not None:
        image, source = Image.open(uploaded).convert("RGB"), uploaded.name
    elif st.session_state.sample_path:
        p = st.session_state.sample_path
        image, source = Image.open(p).convert("RGB"), f"Sample: {os.path.basename(p)}"

    if image is not None:
        st.image(image, caption=source, width=260)
        if st.button("Classify waste", type="primary"):
            probs = predict_images(model, [image])[0]
            st.session_state.last = {"probs": probs, "image": image, "source": source}
            idx = int(np.argmax(probs))
            st.session_state.history.append(
                {"Source": source, "Prediction": CLASS_NAMES[idx],
                 "Confidence (%)": round(float(probs[idx]) * 100, 2)}
            )

    if st.session_state.last is not None:
        st.divider()
        show_result(st.session_state.last, min_conf, show_probs, show_tip)

    if st.session_state.history:
        with st.expander(f"Prediction history ({len(st.session_state.history)})"):
            st.dataframe(pd.DataFrame(st.session_state.history), use_container_width=True)

# ---------------------------------------------------------------- tab 2
with tab2:
    st.write("Upload several images and classify them all at once.")
    files = st.file_uploader(
        "Upload waste images", type=["jpg", "jpeg", "png"],
        accept_multiple_files=True, key="batch",
    )
    if files and st.button("Classify all images", type="primary"):
        images = [Image.open(f).convert("RGB") for f in files]
        probs = predict_images(model, images)
        rows = []
        for f, p in zip(files, probs):
            i = int(np.argmax(p))
            conf = float(p[i]) * 100
            rows.append({
                "File": f.name,
                "Prediction": CLASS_NAMES[i],
                "Confidence (%)": round(conf, 2),
                "Status": "Confident" if conf >= min_conf else "Low confidence",
            })
        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True)
        st.write("**Predictions by class**")
        st.bar_chart(df["Prediction"].value_counts())
        st.download_button(
            "Download results as CSV", df.to_csv(index=False).encode("utf-8"),
            "waste_predictions.csv", "text/csv",
        )
        gcols = st.columns(4)
        for n, (im, r) in enumerate(zip(images, rows)):
            gcols[n % 4].image(im, caption=f"{r['Prediction']} ({r['Confidence (%)']}%)", use_container_width=True)

# ---------------------------------------------------------------- tab 3
with tab3:
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Training accuracy", f"{TRAIN_ACC:.2f}%")
    m2.metric("Validation accuracy", f"{VAL_ACC:.2f}%")
    m3.metric("Parameters", f"{model.count_params():,}")
    m4.metric("Classes", len(CLASS_NAMES))

    g1, g2 = st.columns(2)
    acc_png = os.path.join(SHOT_DIR, "accuracy_graph.png")
    loss_png = os.path.join(SHOT_DIR, "loss_graph.png")
    if os.path.exists(acc_png):
        g1.image(acc_png, caption="Training vs validation accuracy", use_container_width=True)
    if os.path.exists(loss_png):
        g2.image(loss_png, caption="Training vs validation loss", use_container_width=True)

    with st.expander("Model architecture & training"):
        st.markdown(
            """
- **Input:** 224 x 224 RGB image
- **Augmentation:** random horizontal flip, rotation (0.1), zoom (0.1)
- **Rescaling:** pixels scaled to [-1, 1]
- **Base:** MobileNetV2 (ImageNet weights), frozen first, then last 20 layers fine-tuned
- **Head:** GlobalAveragePooling2D → Dense(128, ReLU) → Dropout(0.3) → Dense(6, Softmax)
- **Training:** Adam (lr 0.001, then 0.00001 for fine-tuning), sparse categorical cross-entropy
- **Callbacks:** EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
- **Split:** 80% training / 20% validation (seed 42)
            """
        )

    st.subheader("Live evaluation on validation split")
    if dataset_available():
        if st.button("Run evaluation (confusion matrix)"):
            y_true, y_pred, names = evaluate_validation()
            acc = float((y_true == y_pred).mean()) * 100
            st.metric("Measured validation accuracy", f"{acc:.2f}%")

            n = len(names)
            cm = np.zeros((n, n), dtype=int)
            for t, p in zip(y_true, y_pred):
                cm[t, p] += 1
            fig, ax = plt.subplots(figsize=(6, 5))
            ax.imshow(cm, cmap="Blues")
            ax.set_xticks(range(n)); ax.set_xticklabels(names, rotation=45, ha="right")
            ax.set_yticks(range(n)); ax.set_yticklabels(names)
            ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
            ax.set_title("Confusion matrix")
            for i in range(n):
                for j in range(n):
                    ax.text(j, i, cm[i, j], ha="center", va="center",
                            color="white" if cm[i, j] > cm.max() / 2 else "black")
            st.pyplot(fig)

            rows = []
            for i, nm in enumerate(names):
                tp = cm[i, i]
                prec = tp / cm[:, i].sum() if cm[:, i].sum() else 0
                rec = tp / cm[i, :].sum() if cm[i, :].sum() else 0
                f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0
                rows.append({"Class": nm, "Precision": round(prec, 3),
                             "Recall": round(rec, 3), "F1-score": round(f1, 3),
                             "Samples": int(cm[i, :].sum())})
            st.dataframe(pd.DataFrame(rows), use_container_width=True)
    else:
        st.info("Dataset folder not found, so live evaluation is unavailable.")

# ---------------------------------------------------------------- tab 4
with tab4:
    if not dataset_available():
        st.info("Dataset folder not found in the repository.")
    else:
        counts = {c: len(class_images(c)) for c in CLASS_NAMES}
        d1, d2 = st.columns([2, 1])
        with d1:
            st.write("**Images per class**")
            st.bar_chart(pd.DataFrame({"Images": counts}))
        with d2:
            st.metric("Total images", sum(counts.values()))
            st.metric("Classes", len(CLASS_NAMES))
        cls = st.selectbox("Browse a class", CLASS_NAMES, format_func=str.capitalize)
        files = class_images(cls)
        if files:
            if "seed" not in st.session_state:
                st.session_state.seed = 0
            if st.button("Show different images"):
                st.session_state.seed += 1
            rnd = random.Random(st.session_state.seed)
            picks = rnd.sample(files, min(8, len(files)))
            gcols = st.columns(4)
            for n, pth in enumerate(picks):
                gcols[n % 4].image(Image.open(pth), caption=os.path.basename(pth), use_container_width=True)

# ---------------------------------------------------------------- tab 5
with tab5:
    st.markdown(
        """
### Waste Classification Using Convolutional Neural Network (CNN)
Deep Learning Mini Project (Ex.No 9) - Mini Project on Real World Applications

**Problem statement:** Waste classification is important for proper waste management
and recycling. Manual classification is time-consuming and may cause errors. This project
classifies waste images automatically into cardboard, glass, metal, paper, plastic and trash.

**Objectives**
- Study image classification using Deep Learning and understand how a CNN works
- Train a model using waste images and classify new images automatically
- Display the predicted category and confidence
- Evaluate the model using training and validation accuracy

**Tech stack:** Python · TensorFlow/Keras · MobileNetV2 (transfer learning) · NumPy · Matplotlib · Streamlit

**Dataset:** Garbage Classification Dataset (2527 images, 6 classes)

**Future scope**
- Add more waste categories and use larger datasets
- Detect multiple waste objects in one image
- Real-time camera-based system
- Integration with smart waste bins

**Author:** Janani D
        """
    )
