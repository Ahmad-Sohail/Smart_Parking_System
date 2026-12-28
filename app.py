import json
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image, ImageDraw
from torchvision import models, transforms

st.set_page_config(page_title="Smart Parking System", layout="wide")
st.title("Smart Parking System — Image Dashboard")
st.caption("MobileNetV3-Large (Empty/Occupied slot classifier) + Optional Pretrained YOLO26 (Vehicle Type)")

BASE_DIR = Path(__file__).resolve().parent
VEHICLE_CLASSES = {"bicycle", "car", "motorcycle", "bus", "truck"}
CLASS_NAMES = ["Empty", "Occupied"]

TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def resolve_model_path(raw_path: str) -> Path:
    p = Path(raw_path.strip())
    if p.is_absolute():
        return p
    candidate = BASE_DIR / p
    return candidate if candidate.exists() else p


@st.cache_resource
def load_mobilenet_classifier(model_path_str: str):
    path = Path(model_path_str)
    if not path.exists():
        raise FileNotFoundError(f"Model file nahi mili: {path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.mobilenet_v3_large(weights=None)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, 2)

    ckpt = torch.load(str(path), map_location=device, weights_only=False)
    if isinstance(ckpt, dict):
        if "model_state_dict" in ckpt:
            state_dict = ckpt["model_state_dict"]
        elif "state_dict" in ckpt:
            state_dict = ckpt["state_dict"]
        else:
            state_dict = ckpt
        model.load_state_dict(state_dict, strict=False)
    else:
        model = ckpt

    model.to(device)
    model.eval()
    return model, device


@st.cache_resource
def load_yolo_detector(weights_name: str = "yolo26n.pt"):
    from ultralytics import YOLO
    return YOLO(weights_name)


def predict_slot_status(model, device, crop_img: Image.Image):
    tensor = TRANSFORM(crop_img.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0]
        pred_idx = int(torch.argmax(probs).item())
        conf = float(probs[pred_idx].item())
    return CLASS_NAMES[pred_idx], conf


def crop_polygon_bbox(image: Image.Image, polygon: list[list[float]]) -> Image.Image:
    xs = [p[0] for p in polygon]
    ys = [p[1] for p in polygon]
    w, h = image.size
    x1 = max(0, int(min(xs)))
    y1 = max(0, int(min(ys)))
    x2 = min(w, int(max(xs)))
    y2 = min(h, int(max(ys)))
    if x2 <= x1 or y2 <= y1:
        return image
    return image.crop((x1, y1, x2, y2))


def point_in_polygon(x: float, y: float, polygon: list[list[float]]) -> bool:
    inside = False
    n = len(polygon)
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        intersects = ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / ((yj - yi) + 1e-9) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


with st.sidebar:
    st.header("Model Settings")
    model_path = st.text_input("MobileNetV3 checkpoint (.pt)", value="models/best.pt")
    use_yolo = st.checkbox("Use Pretrained YOLO26 for Vehicle Type", value=False)
    yolo_weights = st.selectbox("YOLO26 Weights", ["yolo26n.pt", "yolo26s.pt"], index=0, disabled=not use_yolo)
    yolo_conf = st.slider("YOLO Confidence", 0.1, 0.9, 0.35, 0.05, disabled=not use_yolo)
    slots_file = st.file_uploader("Parking Slots JSON (optional)", type=["json"])
    st.caption('Format: `{"A1": [[x1,y1],[x2,y2],[x3,y3],[x4,y4]], ...}`')

uploaded_image = st.file_uploader(
    "Upload parking-lot image (or single slot crop)", type=["jpg", "jpeg", "png", "webp"]
)

if uploaded_image is not None:
    image = Image.open(uploaded_image).convert("RGB")
    resolved_path = resolve_model_path(model_path)

    try:
        mobilenet, device = load_mobilenet_classifier(str(resolved_path))
    except Exception as exc:
        st.error(f"MobileNetV3 load nahi ho saka (`{model_path}`): {exc}")
        st.stop()

    # Optional YOLO26 detection
    vehicle_dets = []
    if use_yolo:
        try:
            yolo = load_yolo_detector(yolo_weights)
            results = yolo.predict(source=np.array(image), conf=yolo_conf, verbose=False)
            res = results[0]
            names = res.names or {}
            if res.boxes is not None:
                for box in res.boxes:
                    cls_id = int(box.cls[0].item())
                    label = str(names.get(cls_id, cls_id)).lower()
                    if label not in VEHICLE_CLASSES:
                        continue
                    score = float(box.conf[0].item())
                    x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                    vehicle_dets.append({
                        "label": label,
                        "conf": round(score, 3),
                        "center": ((x1 + x2) / 2.0, (y1 + y2) / 2.0),
                    })
        except Exception as exc:
            st.warning(f"YOLO26 load/run nahi ho saka: {exc}")

    # Mode 1: Full parking lot image WITH slot polygons JSON
    if slots_file is not None:
        slots_data = json.load(slots_file)
        annotated = image.copy()
        draw = ImageDraw.Draw(annotated)
        slot_rows = []

        for slot_id, poly in slots_data.items():
            crop = crop_polygon_bbox(image, poly)
            status, conf = predict_slot_status(mobilenet, device, crop)

            vehicle_type = "None"
            if status == "Occupied" and use_yolo and vehicle_dets:
                for det in vehicle_dets:
                    if point_in_polygon(det["center"][0], det["center"][1], poly):
                        vehicle_type = det["label"].title()
                        break

            color = (0, 200, 0) if status == "Empty" else (220, 40, 40)
            pts = [tuple(p) for p in poly]
            draw.polygon(pts, outline=color, width=3)
            draw.text(pts[0], f"{slot_id}: {status}", fill=color)

            slot_rows.append({
                "Parking Slot": slot_id,
                "Status": "Free" if status == "Empty" else "Occupied",
                "Vehicle Type": vehicle_type if status == "Occupied" else "None",
                "Confidence": round(conf, 3),
            })

        total_spaces = len(slot_rows)
        occupied_spaces = sum(1 for r in slot_rows if r["Status"] == "Occupied")
        free_spaces = total_spaces - occupied_spaces
        occupancy_pct = (occupied_spaces / total_spaces * 100.0) if total_spaces else 0.0

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Spaces", total_spaces)
        c2.metric("Free Spaces", free_spaces)
        c3.metric("Occupied Spaces", occupied_spaces)
        c4.metric("Occupancy %", f"{occupancy_pct:.1f}%")

        img_c1, img_c2 = st.columns(2)
        img_c1.image(image, caption="Original Image", use_container_width=True)
        img_c2.image(annotated, caption="Slot Status (Green=Free, Red=Occupied)", use_container_width=True)

        st.subheader("Parking Slot Status Table")
        st.dataframe(pd.DataFrame(slot_rows), use_container_width=True, hide_index=True)

    # Mode 2: Single slot crop / image without JSON
    else:
        status, conf = predict_slot_status(mobilenet, device, image)
        col1, col2 = st.columns([1, 1])
        col1.image(image, caption="Uploaded Image", use_container_width=True)
        with col2:
            st.subheader("Prediction Result")
            if status == "Empty":
                st.success(f"Status: **Free (Empty)** — Confidence: `{conf:.2%}`")
            else:
                st.error(f"Status: **Occupied** — Confidence: `{conf:.2%}`")
            st.info(
                "Tip: Full parking-lot image par har slot check karne ke liye sidebar se **Parking Slots JSON** upload karo."
            )
