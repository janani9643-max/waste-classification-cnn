"""
EcoSort AI - Waste Classification Using CNN (MobileNetV2 transfer learning)
Deep Learning Mini Project (Ex.No 9) | Author: Janani D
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

# ------------------------------------------------------------------ config
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "waste_classification_cnn.keras")
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
SHOT_DIR = os.path.join(BASE_DIR, "screenshots")

IMG_SIZE = 224
CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
TRAIN_ACC = 89.52   # from lab record
VAL_ACC = 88.71     # from lab record

COLORS = {
    "cardboard": "#b45309", "glass": "#0284c7", "metal": "#475569",
    "paper": "#ca8a04", "plastic": "#db2777", "trash": "#4b5563",
}
INFO = {
    "cardboard": ("📦", "Dry recycling bin", "Flatten boxes and keep them dry before recycling."),
    "glass": ("🍾", "Glass recycling bin", "Rinse bottles and jars and remove the caps."),
    "metal": ("🥫", "Metal recycling bin", "Rinse cans and tins. Metal can be recycled again and again."),
    "paper": ("📄", "Paper recycling bin", "Keep paper clean and dry. Greasy paper is not recyclable."),
    "plastic": ("🧴", "Plastic recycling bin", "Rinse containers and check the recycling number on the label."),
    "trash": ("🗑️", "General waste bin", "Non-recyclable items go to general waste. Reduce and reuse first."),
}
PAGES = ["🏠 Home", "📷 Scan", "🧪 Batch Lab", "📈 Insights", "🖼️ Gallery"]

st.set_page_config(page_title="EcoSort AI", page_icon="♻️", layout="wide",
                   initial_sidebar_state="collapsed")

st.markdown(
    """
<style>
[data-testid="stSidebar"], [data-testid="collapsedControl"] {display:none;}
.block-container {padding-top: 1.2rem; max-width: 1150px;}
.hero {background: linear-gradient(120deg,#14532d 0%,#16a34a 55%,#2dd4bf 100%);
  border-radius: 22px; padding: 38px 40px; color: #fff; margin-bottom: 18px;}
.hero h1 {color:#fff; margin:0; font-size: 2.6rem;}
.hero p {color:#e8fff1; font-size:1.1rem; margin:8px 0 0 0;}
.chip {display:inline-block; background:rgba(255,255,255,.18); border-radius:30px;
  padding:4px 14px; margin:14px 8px 0 0; font-size:.85rem; color:#fff;}
.stat {background:#fff; border:1px solid #cfe8d8; border-radius:16px; padding:16px 18px;
  text-align:center; box-shadow:0 2px 8px rgba(20,83,45,.06);}
.stat .v {font-size:1.9rem; font-weight:700; color:#15803d;}
.stat .l {font-size:.85rem; color:#4b6455;}
.step {background:#fff; border-radius:16px; padding:18px; border-left:6px solid #16a34a;
  box-shadow:0 2px 8px rgba(20,83,45,.06); color:#12301d;}
.cat {background:#fff; border-radius:16px; padding:14px; text-align:center; color:#12301d;
  box-shadow:0 2px 8px rgba(20,83,45,.06); margin-bottom:12px;}
.cat .e {font-size:2rem;}
.rcard {border-radius:20px; padding:22px; text-align:center; color:#12301d;}
.rcard .big {font-size:3.4rem; line-height:1.1;}
.rcard .nm {font-size:1.8rem; font-weight:800; letter-spacing:1px;}
.rcard .cf {font-size:2.4rem; font-weight:800;}
.meter {background:#e5e7eb; border-radius:20px; height:14px; overflow:hidden; margin:8px 0 14px 0;}
.meter div {height:100%; border-radius:20px;}
.pb {display:flex; align-items:center; gap:10px; margin:6px 0; color:#12301d;}
.pbl {width:120px; font-size:.9rem;}
.pbt {flex:1; background:#e5e7eb; border-radius:10px; height:12px; overflow:hidden;}
.pbf {height:100%; border-radius:10px;}
.pbv {width:55px; text-align:right; font-size:.85rem;}
.foot {text-align:center; color:#5b7566; font-size:.85rem; margin-top:30px;}
</style>
""",
    unsafe_allow_html=True,
)


def html(s):
    st.markdown(s.replace("\n", " "), unsafe_allow_html=True)


# ------------------------------------------------------------------ state
if "page" not in st.session_state:
    st.session_state.page = PAGES[0]
if "log" not in st.session_state:
    st.session_state.log = []
if "sample_path" not in st.session_state:
    st.session_state.sample_path = None
if "shuffle" not in st.session_state:
    st.session_state.shuffle = 0


def go(page):
    st.session_state.page = page


# ------------------------------------------------------------------ helpers
@st.cache_resource(show_spinner="Loading the CNN model...")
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
        os.path.join(folder, f) for f in os.listdir(folder)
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


def result_card(probs, min_conf):
    idx = int(np.argmax(probs))
    name = CLASS_NAMES[idx]
    conf = float(probs[idx]) * 100
    emoji, bin_name, tip = INFO[name]
    color = COLORS[name]
    html(
        f'<div class="rcard" style="background:{color}22; border:2px solid {color};">'
        f'<div class="big">{emoji}</div>'
        f'<div class="nm" style="color:{color}">{name.upper()}</div>'
        f'<div class="cf">{conf:.1f}%</div>'
        f'<div class="meter"><div style="width:{conf:.1f}%; background:{color}"></div></div>'
        f'<div><b>Bin:</b> {bin_name}</div>'
        f'<div style="margin-top:6px">♻️ {tip}</div>'
        f"</div>"
    )
    if conf < min_conf:
        st.warning(f"Confidence is below {min_conf}%. Try a clearer, closer photo.")
    return name, conf


def prob_bars(probs):
    rows = ""
    for i in np.argsort(probs)[::-1]:
        n = CLASS_NAMES[i]
        p = float(probs[i]) * 100
        rows += (
            f'<div class="pb"><span class="pbl">{INFO[n][0]} {n.capitalize()}</span>'
            f'<div class="pbt"><div class="pbf" style="width:{p:.1f}%; background:{COLORS[n]}"></div></div>'
            f'<span class="pbv">{p:.1f}%</span></div>'
        )
    html(rows)


# ------------------------------------------------------------------ model
if not os.path.exists(MODEL_PATH):
    st.error("Model file `waste_classification_cnn.keras` not found in the repository.")
    st.stop()
model = load_model()
n_params = model.count_params()

# ------------------------------------------------------------------ top bar
html(
    '<div style="font-size:1.4rem; font-weight:800; color:#15803d;">♻️ EcoSort AI '
    '<span style="font-weight:400; font-size:.9rem; color:#5b7566;">· Smart Waste Classifier</span></div>'
)
st.radio("Navigation", PAGES, key="page", horizontal=True, label_visibility="collapsed")
with st.expander("⚙️ Settings"):
    min_conf = st.slider("Minimum confidence (%)", 0, 100, 70,
                         help="Predictions below this value are marked as uncertain.")
page = st.session_state.page

# ================================================================== HOME
if page == PAGES[0]:
    html(
        '<div class="hero"><h1>Sort waste with Deep Learning</h1>'
        "<p>Upload or capture a photo and a MobileNetV2 CNN tells you what it is "
        "and which bin it belongs in.</p>"
        '<span class="chip">TensorFlow / Keras</span><span class="chip">Transfer Learning</span>'
        '<span class="chip">6 waste classes</span><span class="chip">224 x 224 input</span></div>'
    )
    st.button("📷 Start scanning  →", type="primary", on_click=go, args=(PAGES[1],))

    c1, c2, c3, c4 = st.columns(4)
    for col, (v, l) in zip(
        [c1, c2, c3, c4],
        [(f"{VAL_ACC:.2f}%", "Validation accuracy"), (f"{TRAIN_ACC:.2f}%", "Training accuracy"),
         (f"{n_params / 1e6:.2f} M", "Parameters"), ("2,527", "Training images")],
    ):
        with col:
            html(f'<div class="stat"><div class="v">{v}</div><div class="l">{l}</div></div>')

    st.markdown("### How it works")
    s1, s2, s3 = st.columns(3)
    with s1:
        html('<div class="step"><b>1 · Provide an image</b><br>Upload, use the camera, or pick a dataset sample.</div>')
    with s2:
        html('<div class="step"><b>2 · CNN predicts</b><br>The image is resized to 224 x 224 and passed through MobileNetV2.</div>')
    with s3:
        html('<div class="step"><b>3 · Get the result</b><br>See the category, confidence and the right bin with a recycling tip.</div>')

    st.markdown("### Waste categories")
    cols = st.columns(6)
    for col, n in zip(cols, CLASS_NAMES):
        with col:
            html(f'<div class="cat" style="border-top:5px solid {COLORS[n]}"><div class="e">{INFO[n][0]}</div><b>{n.capitalize()}</b></div>')

    with st.expander("About this project"):
        st.markdown(
            """
**Waste Classification Using Convolutional Neural Network (CNN)** - Deep Learning Mini Project (Ex.No 9)

**Problem:** Manual waste sorting is slow and error-prone. This project classifies waste images
automatically into cardboard, glass, metal, paper, plastic and trash.

**Objectives:** study image classification with Deep Learning, understand how a CNN works,
train a model on waste images, classify new images, show the category with confidence,
and evaluate with training and validation accuracy.

**Method:** images resized to 224 x 224 → augmentation (flip, rotation, zoom) → pretrained
MobileNetV2 → GlobalAveragePooling → Dense(128) → Dropout(0.3) → Softmax(6) →
train, then fine-tune the last 20 layers.

**Dataset:** Garbage Classification Dataset (2527 images, 6 classes).

**Future scope:** more categories, multiple objects in one image, real-time camera system,
smart waste-bin integration.
            """
        )

# ================================================================== SCAN
elif page == PAGES[1]:
    left, right = st.columns(2, gap="large")
    image, source = None, None
    with left:
        st.markdown("#### Step 1 · Provide an image")
        src = st.radio("Image source", ["📤 Upload", "📷 Camera", "🎲 Dataset sample"],
                       horizontal=True, label_visibility="collapsed")
        if src == "📤 Upload":
            f = st.file_uploader("Choose a waste image", type=["jpg", "jpeg", "png"])
            if f:
                image, source = Image.open(f).convert("RGB"), f.name
        elif src == "📷 Camera":
            f = st.camera_input("Take a photo of the waste item")
            if f:
                image, source = Image.open(f).convert("RGB"), "Camera photo"
        else:
            if dataset_available():
                cls = st.selectbox("Waste class", CLASS_NAMES, format_func=lambda x: f"{INFO[x][0]} {x.capitalize()}")
                if st.button("🎲 Pick a random image"):
                    imgs = class_images(cls)
                    if imgs:
                        st.session_state.sample_path = random.choice(imgs)
                p = st.session_state.sample_path
                if p and os.path.exists(p):
                    image, source = Image.open(p).convert("RGB"), f"Sample: {os.path.basename(p)}"
            else:
                st.info("Dataset folder not found in the repository.")
        if image is not None:
            st.image(image, caption=source, use_container_width=True)

    with right:
        st.markdown("#### Step 2 · Prediction")
        if image is None:
            html('<div class="step">Add an image on the left and the result appears here instantly.</div>')
        else:
            probs = predict_images(model, [image])[0]
            name, conf = result_card(probs, min_conf)
            st.markdown("**All class probabilities**")
            prob_bars(probs)
            if st.button("➕ Save to prediction log"):
                st.session_state.log.append(
                    {"Source": source, "Prediction": name, "Confidence (%)": round(conf, 2)}
                )

    if st.session_state.log:
        with st.expander(f"Prediction log ({len(st.session_state.log)})", expanded=False):
            st.dataframe(pd.DataFrame(st.session_state.log), use_container_width=True)
            if st.button("Clear log"):
                st.session_state.log = []
                st.rerun()

# ================================================================== BATCH
elif page == PAGES[2]:
    st.markdown("#### Batch Lab · classify many images at once")
    files = st.file_uploader("Drop several waste images", type=["jpg", "jpeg", "png"],
                             accept_multiple_files=True)
    if files:
        images = [Image.open(f).convert("RGB") for f in files]
        probs = predict_images(model, images)
        rows = []
        gcols = st.columns(4)
        for n, (f, im, p) in enumerate(zip(files, images, probs)):
            i = int(np.argmax(p))
            conf = float(p[i]) * 100
            nm = CLASS_NAMES[i]
            rows.append({"File": f.name, "Prediction": nm, "Confidence (%)": round(conf, 2),
                         "Status": "Confident" if conf >= min_conf else "Low confidence"})
            with gcols[n % 4]:
                st.image(im, use_container_width=True)
                html(f'<div style="text-align:center; color:{COLORS[nm]}; font-weight:700">'
                     f'{INFO[nm][0]} {nm.upper()} · {conf:.1f}%</div>')
        df = pd.DataFrame(rows)
        st.markdown("#### Summary")
        a, b = st.columns([2, 1])
        with a:
            st.dataframe(df, use_container_width=True)
        with b:
            st.bar_chart(df["Prediction"].value_counts())
        st.download_button("⬇️ Download results (CSV)", df.to_csv(index=False).encode("utf-8"),
                           "ecosort_predictions.csv", "text/csv")
    else:
        html('<div class="step">Upload multiple images to see predictions for all of them together.</div>')

# ================================================================== INSIGHTS
elif page == PAGES[3]:
    st.markdown("#### Model insights")
    c1, c2, c3, c4 = st.columns(4)
    for col, (v, l) in zip(
        [c1, c2, c3, c4],
        [(f"{TRAIN_ACC:.2f}%", "Training accuracy"), (f"{VAL_ACC:.2f}%", "Validation accuracy"),
         (f"{n_params:,}", "Parameters"), ("6", "Classes")],
    ):
        with col:
            html(f'<div class="stat"><div class="v">{v}</div><div class="l">{l}</div></div>')

    g1, g2 = st.columns(2)
    acc_png = os.path.join(SHOT_DIR, "accuracy_graph.png")
    loss_png = os.path.join(SHOT_DIR, "loss_graph.png")
    if os.path.exists(acc_png):
        g1.image(acc_png, caption="Training vs validation accuracy", use_container_width=True)
    if os.path.exists(loss_png):
        g2.image(loss_png, caption="Training vs validation loss", use_container_width=True)

    with st.expander("Architecture and training setup", expanded=True):
        st.markdown(
            """
| Stage | Detail |
|---|---|
| Input | 224 x 224 RGB image |
| Augmentation | Random flip, rotation 0.1, zoom 0.1 |
| Rescaling | Pixel values to [-1, 1] |
| Base model | MobileNetV2 (ImageNet), frozen then last 20 layers fine-tuned |
| Head | GlobalAveragePooling → Dense 128 (ReLU) → Dropout 0.3 → Dense 6 (Softmax) |
| Optimizer | Adam (0.001, then 0.00001 for fine-tuning) |
| Loss | Sparse categorical cross-entropy |
| Callbacks | EarlyStopping, ReduceLROnPlateau, ModelCheckpoint |
| Split | 80% training / 20% validation (seed 42) |
            """
        )

    st.markdown("#### Live evaluation")
    if dataset_available():
        if st.button("▶️ Run evaluation on validation split", type="primary"):
            y_true, y_pred, names = evaluate_validation()
            acc = float((y_true == y_pred).mean()) * 100
            st.metric("Measured validation accuracy", f"{acc:.2f}%")
            n = len(names)
            cm = np.zeros((n, n), dtype=int)
            for t, p in zip(y_true, y_pred):
                cm[t, p] += 1
            fig, ax = plt.subplots(figsize=(6, 5))
            ax.imshow(cm, cmap="Greens")
            ax.set_xticks(range(n)); ax.set_xticklabels(names, rotation=45, ha="right")
            ax.set_yticks(range(n)); ax.set_yticklabels(names)
            ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title("Confusion matrix")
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
                rows.append({"Class": nm, "Precision": round(prec, 3), "Recall": round(rec, 3),
                             "F1-score": round(f1, 3), "Samples": int(cm[i, :].sum())})
            st.dataframe(pd.DataFrame(rows), use_container_width=True)
    else:
        st.info("Dataset folder not found, so live evaluation is unavailable.")

# ================================================================== GALLERY
else:
    st.markdown("#### Dataset gallery")
    if not dataset_available():
        st.info("Dataset folder not found in the repository.")
    else:
        counts = {c: len(class_images(c)) for c in CLASS_NAMES}
        a, b = st.columns([2, 1])
        with a:
            st.bar_chart(pd.DataFrame({"Images": counts}))
        with b:
            html(f'<div class="stat"><div class="v">{sum(counts.values()):,}</div><div class="l">Total images</div></div>')
        cls = st.radio("Browse class", CLASS_NAMES, horizontal=True,
                       format_func=lambda x: f"{INFO[x][0]} {x.capitalize()}")
        if st.button("🔀 Shuffle images"):
            st.session_state.shuffle += 1
        files = class_images(cls)
        if files:
            picks = random.Random(st.session_state.shuffle).sample(files, min(8, len(files)))
            gcols = st.columns(4)
            for n, pth in enumerate(picks):
                gcols[n % 4].image(Image.open(pth), caption=os.path.basename(pth), use_container_width=True)

html('<div class="foot">EcoSort AI · Deep Learning Mini Project (Ex.No 9) · Made by Janani D</div>')
