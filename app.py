import cv2
import tempfile
from datetime import datetime
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from ultralytics import YOLO

from sklearn.preprocessing import LabelEncoder
from sklearn.neighbors import NearestNeighbors
from mlxtend.frequent_patterns import apriori, association_rules

# ================================
# CONFIG
# ================================
st.set_page_config("Smart Retail Surveillance Reporter", layout="wide")

MODEL_PATH = "yolo11optimized/weights/best.pt"
EVENTS_CSV = "events.csv"

@st.cache_resource
def load_model():
    return YOLO(MODEL_PATH)

model = load_model()
CLASS_NAMES = model.names

# ================================
# HELPERS
# ================================
def iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return inter / (areaA + areaB - inter + 1e-6)

def is_trolley(label: str) -> bool:
    return label in [
        "shopping-trolley",
        "plastic-shopping-trolley"
    ]

# ================================
# SESSION STATE
# ================================
if "running" not in st.session_state:
    st.session_state.running = False

if "show_analytics" not in st.session_state:
    st.session_state.show_analytics = False

if "events" not in st.session_state:
    st.session_state.events = pd.DataFrame(
        columns=["Time", "TrackID", "Product", "Action"]
    )

if "product_state" not in st.session_state:
    st.session_state.product_state = defaultdict(dict)

# ================================
# UI
# ================================
st.title("🛒 Smart Retail Surveillance Reporter")

source_type = st.selectbox(
    "Select Input Source",
    ["Webcam", "Video", "CCTV / RTSP"]
)

uploaded_file = None
rtsp_url = None

if source_type == "Video":
    uploaded_file = st.file_uploader("Upload Video", type=["mp4", "avi"])

elif source_type == "CCTV / RTSP":
    rtsp_url = st.text_input("Enter CCTV / RTSP URL")

conf = st.slider("Confidence", 0.1, 1.0, 0.35)

# ================================
# START / STOP
# ================================
col1, col2 = st.columns(2)

with col1:
    if st.button("🚀 START"):
        st.session_state.running = True
        st.session_state.show_analytics = False
        st.session_state.events = pd.DataFrame(
            columns=["Time", "TrackID", "Product", "Action"]
        )
        st.session_state.product_state = defaultdict(dict)

with col2:
    if st.button("⏹ STOP"):
        st.session_state.running = False
        st.session_state.show_analytics = True

video_col, log_col = st.columns([2, 1])
video_ph = video_col.empty()
log_ph = log_col.empty()

# ================================
# VIDEO SOURCE
# ================================
cap = None

if st.session_state.running:
    if source_type == "Webcam":
        cap = cv2.VideoCapture(0)

    elif source_type == "Video" and uploaded_file is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_file.read())
        cap = cv2.VideoCapture(tfile.name)

    elif source_type == "CCTV / RTSP" and rtsp_url:
        cap = cv2.VideoCapture(rtsp_url)

# ================================
# MAIN LOOP
# ================================
if cap is not None and cap.isOpened():

    while st.session_state.running:
        ret, frame = cap.read()
        if not ret:
            break

        results = model.track(frame, persist=True, conf=conf, verbose=False)[0]

        if results.boxes is not None and results.boxes.id is not None:
            boxes = results.boxes.xyxy.cpu().numpy()
            ids = results.boxes.id.int().cpu().tolist()
            classes = results.boxes.cls.int().cpu().tolist()

            picked_up_boxes = []
            trolley_boxes = []

            for i, cls in enumerate(classes):
                label = CLASS_NAMES[cls].lower()
                if label == "picked up":
                    picked_up_boxes.append(boxes[i])
                elif is_trolley(label):
                    trolley_boxes.append(boxes[i])

            for i, track_id in enumerate(ids):
                label = CLASS_NAMES[classes[i]].lower()

                if label == "picked up" or is_trolley(label):
                    continue

                state = st.session_state.product_state.setdefault(
                    track_id, {"final": False}
                )

                is_picked = any(
                    iou(boxes[i], p) > 0.3
                    for p in picked_up_boxes
                )

                if not state["final"]:
                    action = "Selected" if is_picked else "Put Back"
                    st.session_state.events.loc[len(st.session_state.events)] = [
                        datetime.now().strftime("%H:%M:%S"),
                        track_id,
                        label,
                        action
                    ]
                    state["final"] = True

        video_ph.image(results.plot(), channels="BGR")
        log_ph.dataframe(st.session_state.events.tail(10))

    cap.release()

# ================================
# SAVE EVENTS
# ================================
if st.session_state.show_analytics and not st.session_state.events.empty:
    st.session_state.events.to_csv(EVENTS_CSV, index=False)

# ================================
# 📊 ANALYTICS
# ================================
if st.session_state.show_analytics:

    st.header("📊 KNN Product Similarity")

    if Path(EVENTS_CSV).exists():
        df = pd.read_csv(EVENTS_CSV)

        if len(df) >= 2:
            le_product = LabelEncoder()
            le_action = LabelEncoder()

            df["Product_enc"] = le_product.fit_transform(df["Product"])
            df["Action_enc"] = le_action.fit_transform(df["Action"])

            X = df[["Product_enc", "Action_enc"]]

            k = min(3, len(X))
            knn = NearestNeighbors(n_neighbors=k)
            knn.fit(X)

            distances, indices = knn.kneighbors(X)

            knn_results = []
            for i in range(len(X)):
                for j in range(1, k):
                    knn_results.append({
                        "Product": df.iloc[i]["Product"],
                        "Action": df.iloc[i]["Action"],
                        "Similar_Product": df.iloc[indices[i][j]]["Product"],
                        "Distance": distances[i][j]
                    })

            st.dataframe(pd.DataFrame(knn_results))
        else:
            st.info("ℹ️ Not enough data for KNN (need at least 2 events).")

    # ================================
    # 🔗 ASSOCIATION RULES
    # ================================
    st.header("🔗 Product Association Rules")

    if not st.session_state.events.empty:
        basket = (
            st.session_state.events
            .groupby(["TrackID", "Product"])["Action"]
            .count()
            .unstack()
            .fillna(0)
        )

        basket = basket.applymap(lambda x: 1 if x > 0 else 0)

        freq_items = apriori(basket, min_support=0.2, use_colnames=True)

        if not freq_items.empty:
            rules = association_rules(freq_items, metric="lift", min_threshold=1.0)
            st.dataframe(
                rules[["antecedents", "consequents", "support", "confidence", "lift"]]
            )
        else:
            st.info("ℹ️ Not enough data for association rules.")
