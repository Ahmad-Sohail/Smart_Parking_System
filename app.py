import json
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

st.set_page_config(page_title="Smart Parking System", layout="wide")
st.title("Smart Parking System — Image Dashboard")
st.caption("Upload a parking-lot image to detect vehicles, estimate occupancy, and inspect slot mapping.")

VEHICLE_CLASSES = {"bicycle", "car", "motorcycle", "bus", "truck"}
BASE_DIR = Path(__file__).resolve().parent


def resolve_model_path(raw_path: str) -> Path:
    p = Path(raw_path.strip())
    if p.is_absolute():
        return p
    # Pehle app.py ke folder ke relative check karo, phir current working dir
    candidate = BASE_DIR / p
    if candidate.exists():
        return candidate
    return p


@st.cache_resource
def load_model(resolved_path_str: str) -> YOLO:
    path = Path(resolved_path_str)
    if not path.exists():
        models_dir = BASE_DIR / "models"
        found = [f.name for f in models_dir.iterdir()] if models_dir.exists() else []
        raise FileNotFoundError(
            f"File nahi mili: {path} | BASE_DIR: {BASE_DIR} | models/ files: {found}"
        )
    size_bytes = path.stat().st_size
    if size_bytes < 1024:
        raise ValueError(
            f"{path} sirf {size_bytes} bytes ki hai (shyad Git LFS pointer ya incomplete upload hai)."
        )
    return YOLO(str(path))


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
    st.header("Model & Inference Settings")

    models_dir = BASE_DIR / "models"
    pt_files = sorted(models_dir.glob("*.pt")) if models_dir.exists() else []
    default_path = "models/best.pt"
    if pt_files and not (models_dir / "best.pt").exists():
        default_path = f"models/{pt_files[0].name}"

    model_path = st.text_input("Model path (.pt)", value=default_path)
    conf = st.slider("Confidence threshold", 0.1, 0.9, 0.35, 0.05)
    total_slots_fallback = st.number_input(
        "Total parking slots (if no slot JSON uploaded)",
        min_value=1,
        max_value=1000,
        value=40,
        step=1,
    )
    slots_file = st.file_uploader("Optional parking slots JSON", type=["json"])

    with st.expander("Debug / Path Info"):
        st.write("BASE_DIR:", str(BASE_DIR))
        st.write("CWD:", str(Path.cwd()))
        st.write("models/ exists:", models_dir.exists())
        if models_dir.exists():
            files_info = [
                {"name": f.name, "size_mb": round(f.stat().st_size / (1024 * 1024), 2)}
                for f in sorted(models_dir.iterdir())
            ]
            st.dataframe(pd.DataFrame(files_info), hide_index=True)

uploaded_image = st.file_uploader(
    "Upload parking-lot image", type=["jpg", "jpeg", "png", "webp"]
)

if uploaded_image is not None:
    image = Image.open(uploaded_image).convert("RGB")
    img_np = np.array(image)

    resolved_path = resolve_model_path(model_path)
    try:
        model = load_model(str(resolved_path))
    except Exception as exc:
        st.error(f"Model load nahi ho saka (`{model_path}`): {exc}")
        st.stop()

    results = model.predict(source=img_np, conf=conf, verbose=False)
    res = results[0]
    annotated = Image.fromarray(res.plot()[:, :, ::-1])

    detections = []
    names = res.names or {}
    if res.boxes is not None:
        for box in res.boxes:
            cls_id = int(box.cls[0].item())
            label = str(names.get(cls_id, cls_id)).lower()
            score = float(box.conf[0].item())
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            detections.append(
                {
                    "label": label,
                    "conf": round(score, 3),
                    "center": (cx, cy),
                    "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                }
            )

    vehicle_dets = [d for d in detections if d["label"] in VEHICLE_CLASSES]

    # Slot mapping if polygons JSON is provided: {"A1": [[x,y], ...], "A2": [...]}
    slot_rows = []
    matched_indices = set()
    if slots_file is not None:
        slots_data = json.load(slots_file)
        for slot_id, poly in slots_data.items():
            matched_veh = None
            for idx, det in enumerate(vehicle_dets):
                cx, cy = det["center"]
                if point_in_polygon(cx, cy, poly):
                    matched_veh = det
                    matched_indices.add(idx)
                    break
            if matched_veh:
                slot_rows.append(
                    {
                        "Parking Slot": slot_id,
                        "Status": "Occupied",
                        "Vehicle Type": matched_veh["label"].title(),
                        "Confidence": matched_veh["conf"],
                    }
                )
            else:
                slot_rows.append(
                    {
                        "Parking Slot": slot_id,
                        "Status": "Free",
                        "Vehicle Type": "None",
                        "Confidence": None,
                    }
                )

        total_spaces = len(slot_rows)
        occupied_spaces = sum(1 for r in slot_rows if r["Status"] == "Occupied")
        free_spaces = total_spaces - occupied_spaces
    else:
        total_spaces = int(total_slots_fallback)
        occupied_spaces = min(len(vehicle_dets), total_spaces)
        free_spaces = max(total_spaces - occupied_spaces, 0)

    occupancy_pct = (occupied_spaces / total_spaces * 100.0) if total_spaces else 0.0

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Spaces", total_spaces)
    col2.metric("Free Spaces", free_spaces)
    col3.metric("Occupied Spaces", occupied_spaces)
    col4.metric("Occupancy %", f"{occupancy_pct:.1f}%")

    img_col1, img_col2 = st.columns(2)
    img_col1.image(image, caption="Original Image", use_container_width=True)
    img_col2.image(annotated, caption="Detected Output", use_container_width=True)

    st.subheader("Vehicle Categories Detected")
    if vehicle_dets:
        cat_counts = (
            pd.Series([d["label"].title() for d in vehicle_dets])
            .value_counts()
            .reset_index()
        )
        cat_counts.columns = ["Vehicle Category", "Count"]
        st.dataframe(cat_counts, use_container_width=True, hide_index=True)
    else:
        st.info("Is confidence threshold pr koi vehicle detect nahi hua.")

    unmatched_count = len(vehicle_dets) - len(matched_indices)
    if slots_file is not None:
        st.subheader("Parking Slot Status")
        st.dataframe(pd.DataFrame(slot_rows), use_container_width=True, hide_index=True)
        if unmatched_count > 0:
            st.warning(
                f"{unmatched_count} detected vehicle(s) kisi slot polygon k andar match nahi huay (passing/unassigned vehicles)."
            )
