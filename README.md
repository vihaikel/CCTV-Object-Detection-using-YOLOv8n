# 🚗 CCTV Object Detection & Vehicle Counter

Aplikasi web untuk mendeteksi dan menghitung kendaraan serta orang dari rekaman CCTV, memakai **YOLOv8n** yang diekspor ke **ONNX** agar ringan dijalankan di CPU (tanpa GPU).

## Tampilan UI

![Tampilan aplikasi: sidebar pengaturan, metrik jumlah objek, dan gambar CCTV dengan kotak deteksi](Demo/ui-screenshot.png)

Contoh hasil mode **Upload Gambar CCTV** dengan pengaturan bawaan. Sumber gambarnya: [Demo/videoframe_129225.png](Demo/videoframe_129225.png).

## Fitur

- Tiga sumber input: **upload video**, **live stream (URL HLS/RTSP)**, dan **upload gambar**.
- Mendeteksi 5 kelas: orang, mobil, motor, bus, truk.
- Penghitung objek per jenis, diperbarui per frame.
- Pengaturan lewat sidebar: confidence threshold, lewati frame, dan filter objek.
- Jalan di CPU: model ONNX, resize frame ke 854×480, dan frame skipping.

## Cara Akses

### Opsi 1 — Docker (disarankan)

Prasyarat: Docker dan Docker Compose.

```bash
docker compose up --build -d
```

Buka **http://localhost:8502**. Di server/VPS, ganti `localhost` dengan IP server dan pastikan port `8502` terbuka.

Perintah lain:

```bash
docker compose logs -f     # lihat log
docker compose down        # hentikan aplikasi
```

Model ONNX dibuat saat *build* image, jadi container langsung siap tanpa mengunduh model lagi.

### Opsi 2 — Jalankan lokal (tanpa Docker)

Prasyarat: Python 3.11.

```bash
python -m venv venv
venv\Scripts\activate            # Windows
# source venv/bin/activate       # Linux/macOS

pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

python export_model.py           # opsional, membuat yolov8n.onnx
streamlit run app.py --server.port=8502
```

Buka **http://localhost:8502**.

> Jika `yolov8n.onnx` belum ada, `app.py` mengunduh `yolov8n.pt` lalu mengekspornya sendiri saat pertama kali dijalankan. Langkah ini butuh koneksi internet.

## Cara Menggunakan

1. Pilih **Sumber Input** di sidebar.
2. Atur parameter deteksi:

   | Pengaturan | Fungsi | Default |
   |---|---|---|
   | Confidence Threshold | Batas minimum keyakinan deteksi (0.15–0.90) | 0.35 |
   | Lewati Frame | Proses 1 dari setiap N frame untuk menghemat CPU (1–10) | 3 |
   | Filter Objek CCTV | Kelas yang ditampilkan dan dihitung | Semua |

3. Jalankan deteksi:
   - **Upload Video CCTV**: unggah file `.mp4`, `.avi`, atau `.mov`, lalu klik **Mulai Deteksi Video**.
   - **Live Stream CCTV (URL)**: masukkan URL stream (`.m3u8` atau RTSP), lalu klik **Hubungkan & Deteksi Live**.
   - **Upload Gambar CCTV**: unggah `.jpg`, `.jpeg`, atau `.png`. Hasilnya langsung tampil.
4. Klik **Hentikan Deteksi** untuk menghentikan video atau stream.

Contoh video uji tersedia di [Demo/cctv-footage.mp4](Demo/cctv-footage.mp4).

## Cara Kerja

```
Input (video / stream / gambar)
        │
        ▼
 cv2.VideoCapture / cv2.imdecode      ← baca frame
        │
        ▼
 Frame skipping + resize 854×480      ← kurangi beban CPU
        │
        ▼
 YOLOv8n (ONNX Runtime, imgsz=640)    ← inferensi + filter kelas + confidence
        │
        ▼
 Gambar kotak deteksi + hitung per kelas
        │
        ▼
 Streamlit: metrik (6 kolom) + frame hasil
```

1. **Pemuatan model** ([app.py:22-29](app.py#L22-L29)). `load_model()` memuat `yolov8n.onnx` dan di-cache dengan `st.cache_resource`, jadi model hanya dimuat sekali. Jika file belum ada, model PyTorch `yolov8n.pt` diekspor ke ONNX terlebih dahulu.
2. **Pembacaan frame** ([app.py:80-107](app.py#L80-L107)). `cv2.VideoCapture` membaca file video atau URL stream. Hanya 1 dari setiap N frame yang diproses (sesuai slider *Lewati Frame*), lalu frame diperkecil ke 854×480.
3. **Deteksi** ([app.py:49-66](app.py#L49-L66)). `model.predict()` berjalan dengan `conf` dan `classes` sesuai pengaturan sidebar. Kelas diambil dari ID dataset COCO:

   | ID | Kelas |
   |---|---|
   | 0 | person |
   | 2 | car |
   | 3 | motorcycle |
   | 5 | bus |
   | 7 | truck |

4. **Penghitungan**. Setiap kotak hasil deteksi dihitung per kelas. Angka ini hanya jumlah objek di **frame yang sedang tampil**, bukan total kumulatif. Tidak ada object tracking, jadi kendaraan yang sama tidak dilacak antar frame.
5. **Tampilan**. Metrik (total, orang, mobil, motor, bus, truk) dan frame beranotasi diperbarui lewat placeholder `st.empty()`.

## Struktur Proyek

```
.
├── app.py               # Aplikasi Streamlit (UI + deteksi)
├── export_model.py      # Ekspor yolov8n.pt → yolov8n.onnx
├── requirements.txt     # Dependensi Python
├── Dockerfile           # Image CPU-only, ekspor model saat build
├── docker-compose.yml   # Menjalankan container di port 8502
└── Demo/                # Contoh video & screenshot
```

## Teknologi

- [Streamlit](https://streamlit.io/): antarmuka web
- [Ultralytics YOLOv8n](https://docs.ultralytics.com/): model deteksi
- [ONNX Runtime](https://onnxruntime.ai/): inferensi di CPU
- [OpenCV](https://opencv.org/) (headless): membaca video dan memproses gambar
- Docker: deployment

## Catatan

- Kinerja bergantung pada CPU. Naikkan *Lewati Frame* jika tampilan tersendat.
- Live stream hanya bekerja bila URL dapat diakses dari mesin yang menjalankan aplikasi.
- Versi `numpy` di `requirements.txt` harus cocok dengan `onnxruntime` dan `opencv`. Jika muncul error *NumPy C-API version*, sesuaikan versi NumPy.
