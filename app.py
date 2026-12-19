import os
import tempfile
import cv2
import streamlit as st
from ultralytics import YOLO

st.set_page_config(page_title="CCTV Object Detection", page_icon="🚗", layout="wide")
st.title("🚗 Deteksi & Penghitung Kendaraan CCTV (CPU-Optimized)")
st.caption("Menggunakan YOLOv8n + ONNX Runtime untuk deteksi lalu lintas ringan di server tanpa GPU.")

# Kelas Objek pada Dataset COCO
OBJECT_CLASSES = {
    0: "person",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck"
}

MODEL_PATH = "yolov8n.onnx"

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        base_model = YOLO("yolov8n.pt")
        base_model.export(format="onnx", imgsz=640, simplify=True)
    return YOLO(MODEL_PATH, task="detect")

model = load_model()

# Sidebar Konfigurasi
with st.sidebar:
    st.header('Pengaturan Deteksi')
    source_type = st.radio(
        "Sumber Input:",
        ["Upload Video CCTV (.mp4)", "Live Stream CCTV (URL)", "Upload Gambar CCTV"]
    )
    conf_threshold = st.slider("Confidence Threshold", 0.15, 0.90, 0.35, 0.05)
    frame_skip = st.slider("Lewati Frame (Hemat CPU)", 1, 10, 3, help="Proses 1 dari setiap N frame agar lancar")
    selected_labels = st.multiselect(
        "Filter Objek CCTV",
        options=list(OBJECT_CLASSES.values()),
        default=list(OBJECT_CLASSES.values())
    )

# Konversi label terpilih kembali ke ID COCO
selected_class_ids = [k for k, o in OBJECT_CLASSES.items() if o in selected_labels]

def process_frame(frame):
    """Jalankan inferensi ONNX dan hitung jumlah kendaraan per jenis."""
    results = model.predict(
        frame,
        conf=conf_threshold,
        classes=selected_class_ids,
        imgsz=640,
        verbose=False
    )
    annotated = results[0].plot()

    counts = {v: 0 for v in OBJECT_CLASSES.values()}
    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        if cls_id in OBJECT_CLASSES:
            counts[OBJECT_CLASSES[cls_id]] += 1

    return annotated, counts

def render_metrics(placeholder, counts):
    """Tampilkan metrik jumlah kendaraan secara real-time."""
    with placeholder.container():
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        total = sum(counts.values())
        c1.metric("Total Objek", total)
        c2.metric("🚶 Orang", counts["person"])
        c3.metric("🚗 Mobil", counts["car"])
        c4.metric("🏍️ Motor", counts["motorcycle"])
        c5.metric("🚌 Bus", counts["bus"])
        c6.metric("🚚 Truk", counts["truck"])

def run_video_stream(video_source):
    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        st.error("Gagal membuka sumber video/stream CCTV. Pastikan URL aktif atau format video valid.")
        return

    metrics_placeholder = st.empty()
    frame_placeholder = st.empty()
    stop_btn = st.button("Hentikan Deteksi", type="secondary")

    frame_idx = 0
    while cap.isOpened() and not stop_btn:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        if frame_idx % frame_skip != 0:
            continue

        # Resize agar proses di CPU tetap cepat
        frame = cv2.resize(frame, (854, 480))
        annotated, counts = process_frame(frame)

        render_metrics(metrics_placeholder, counts)
        frame_placeholder.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)

    cap.release()


# Logika Utama Berdasarkan Sumber Input
if source_type == "Upload Gambar CCTV":
    uploaded_img = st.file_uploader("Unggah foto tangkapan CCTV", type=["jpg", "jpeg", "png"])
    if uploaded_img:
        import numpy as np
        file_bytes = np.asarray(bytearray(uploaded_img.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        annotated, counts = process_frame(img)
        render_metrics(st.empty(), counts)
        st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)

elif source_type == "Upload Video CCTV (.mp4)":
    uploaded_vid = st.file_uploader("Unggah rekaman video CCTV", type=["mp4", "avi", "mov"])
    if uploaded_vid:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
            tmp.write(uploaded_vid.read())
            tmp_path = tmp.name

        if st.button("Mulai Deteksi Video", type="primary"):
            run_video_stream(tmp_path)
        os.remove(tmp_path)

elif source_type == "Live Stream CCTV (URL)":
    stream_url = st.text_input(
        "Masukkan URL Stream CCTV (HLS .m3u8 atau RSTP)",
        placeholder="https://contoh-cctv-dishub.go.id/stream/jalan-raya.m3u8"
    )
    if st.button("Hubungkan & Deteksi Live", type="primary") and stream_url:
        run_video_stream(stream_url)
