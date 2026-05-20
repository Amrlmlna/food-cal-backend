# %% [markdown]
# # SnapCal: Training Model Deteksi Makanan Indonesia dengan YOLOv11
#
# Notebook ini berisi pipeline lengkap untuk melatih model deteksi objek YOLOv11
# pada dataset makanan Indonesia dari Roboflow. Pipeline mencakup:
#
# 1. **Setup Environment** - Instalasi dependensi dan pengecekan GPU
# 2. **Download Dataset** - Mengambil dataset dari Roboflow
# 3. **Exploratory Data Analysis (EDA)** - Visualisasi distribusi kelas dan sampel data
# 4. **Analisis Anotasi** - Distribusi ukuran bounding box dan aspek rasio
# 5. **Visualisasi Augmentasi** - Demo augmentasi data yang diterapkan
# 6. **Baseline Inference** - Pengujian model pre-trained sebelum fine-tuning
# 7. **Training** - Fine-tuning YOLOv11n pada dataset kustom
# 8. **Visualisasi Hasil Training** - Kurva loss, confusion matrix, metrik
# 9. **Validasi** - Evaluasi model pada test set
# 10. **Analisis Per-Kelas** - Identifikasi kelas kuat dan lemah
# 11. **Inference** - Prediksi pada gambar test
# 12. **Benchmark Kecepatan** - Pengukuran FPS dan latency
# 13. **Export Model** - Konversi ke ONNX untuk deployment
#
# **Environment**: Google Colab dengan GPU T4 (1x)
# **Model**: YOLOv11n (Nano) - 2.6M parameter
# **Dataset**: SnapCal - ~260 kelas makanan Indonesia

# %%
# Instalasi semua dependensi yang dibutuhkan
# - ultralytics: framework YOLO untuk training dan inference
# - roboflow: untuk mengunduh dataset dari Roboflow
# - supervision: library visualisasi deteksi objek
# - albumentations: library augmentasi gambar

!pip install ultralytics roboflow supervision albumentations -q

# %% [markdown]
# ## 1. Cek GPU dan Setup Environment
#
# Bagian ini memverifikasi bahwa Google Colab memiliki akses ke GPU T4,
# kemudian mengkonfigurasi environment untuk training.

# %%
import os
import yaml
import json
import time
import glob
import random
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path
from collections import Counter
from IPython.display import Image as IPyImage, display

import ultralytics
from ultralytics import YOLO

# Nonaktifkan tracking ultralytics untuk privasi
!yolo settings sync=False

# Cek GPU yang tersedia
!nvidia-smi

# Verifikasi ultralytics terinstall dengan benar
ultralytics.checks()

# Konstanta HOME - direktori kerja utama
HOME = os.getcwd()
print(f"Direktori kerja: {HOME}")

# %% [markdown]
# ## 2. Download Dataset dari Roboflow
#
# Dataset SnapCal berisi gambar-gambar makanan Indonesia dengan anotasi bounding box.
# Dataset ini diunduh langsung dari Roboflow dalam format YOLOv11.
#
# **Informasi Dataset:**
# - Workspace: `cv-fast-s-workspace`
# - Project: `snapcal`
# - Format: YOLOv11 (YOLO txt format)
# - Jumlah kelas: ~260 kelas makanan Indonesia
#
# **Catatan**: Kita menggunakan `curl` langsung untuk download karena Roboflow Python SDK
# kadang menghasilkan file zip corrupt di environment Colab. Link download diambil dari
# halaman dataset di Roboflow Universe.

# %%
# Download dataset langsung via curl (lebih stabil daripada Roboflow SDK di Colab)
# Link download diambil dari: https://universe.roboflow.com/cv-fast-s-workspace/snapcal
# Format: YOLOv11, Version 1

print("Mengunduh dataset dari Roboflow...")

# Download zip dan extract ke folder snapcal-1
!mkdir -p {HOME}/snapcal-1
!curl -L "https://app.roboflow.com/ds/59WcOtyx5P?key=q2SaZgpMtP" > roboflow.zip
!unzip -qo roboflow.zip -d {HOME}/snapcal-1
!rm roboflow.zip

DATASET_LOCATION = os.path.join(HOME, 'snapcal-1')
print(f"Dataset berhasil diunduh ke: {DATASET_LOCATION}")

# Tampilkan struktur direktori dataset
!ls -la {DATASET_LOCATION}
!echo "---"
!ls {DATASET_LOCATION}/train/images/ | head -5
!echo "..."
!echo "Total gambar train: $(ls {DATASET_LOCATION}/train/images/ | wc -l)"
!echo "Total gambar valid: $(ls {DATASET_LOCATION}/valid/images/ | wc -l)"
!echo "Total gambar test: $(ls {DATASET_LOCATION}/test/images/ | wc -l)"

# %% [markdown]
# ## 3. Exploratory Data Analysis (EDA)
#
# Pada bagian ini kita akan mengeksplorasi dataset untuk memahami:
# - Jumlah kelas dan gambar pada setiap split (train/valid/test)
# - Distribusi kelas - kelas mana yang paling banyak dan paling sedikit sampelnya
# - Contoh gambar dari dataset

# %%
# Baca konfigurasi dataset (data.yaml)
data_yaml_path = os.path.join(DATASET_LOCATION, "data.yaml")
with open(data_yaml_path, 'r') as f:
    data_config = yaml.safe_load(f)

print("=" * 60)
print("KONFIGURASI DATASET")
print("=" * 60)
print(f"Path train: {data_config.get('train', 'N/A')}")
print(f"Path valid: {data_config.get('val', 'N/A')}")
print(f"Path test:  {data_config.get('test', 'N/A')}")
print(f"Jumlah kelas: {data_config.get('nc', 'N/A')}")
print(f"Nama kelas: {data_config.get('names', 'N/A')[:10]}...")
print("=" * 60)

# Hitung jumlah gambar per split
splits = {}
for split_name in ['train', 'valid', 'test']:
    img_dir = os.path.join(DATASET_LOCATION, split_name, 'images')
    if os.path.exists(img_dir):
        img_files = [f for f in os.listdir(img_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
        splits[split_name] = len(img_files)
    else:
        splits[split_name] = 0

print("\nJumlah gambar per split:")
for split, count in splits.items():
    print(f"  {split}: {count} gambar")
print(f"  Total: {sum(splits.values())} gambar")

# %% [markdown]
# ### 3.1 Distribusi Kelas pada Dataset
#
# Visualisasi berikut menunjukkan distribusi jumlah anotasi per kelas.
# Distribusi yang tidak seimbang (class imbalance) adalah tantangan umum
# dalam dataset deteksi objek dan dapat mempengaruhi performa model.

# %%
# Hitung distribusi kelas dari label files
class_names = data_config.get('names', [])
class_counts = Counter()

# Baca semua label file dari train set
train_label_dir = os.path.join(DATASET_LOCATION, 'train', 'labels')
if os.path.exists(train_label_dir):
    for label_file in os.listdir(train_label_dir):
        if label_file.endswith('.txt'):
            with open(os.path.join(train_label_dir, label_file), 'r') as f:
                for line in f.readlines():
                    parts = line.strip().split()
                    if len(parts) >= 1:
                        class_id = int(parts[0])
                        class_counts[class_id] += 1

# Sort berdasarkan jumlah (descending)
sorted_classes = sorted(class_counts.items(), key=lambda x: x[1], reverse=True)

# Tampilkan statistik
print("=" * 60)
print("STATISTIK DISTRIBUSI KELAS")
print("=" * 60)
print(f"Total kelas dengan anotasi: {len(sorted_classes)}")
print(f"Total anotasi: {sum(class_counts.values())}")
print(f"\nTop 10 kelas terbanyak:")
for class_id, count in sorted_classes[:10]:
    name = class_names[class_id] if class_id < len(class_names) else f"class_{class_id}"
    print(f"  {name}: {count} anotasi")
print(f"\nTop 10 kelas tersedikit:")
for class_id, count in sorted_classes[-10:]:
    name = class_names[class_id] if class_id < len(class_names) else f"class_{class_id}"
    print(f"  {name}: {count} anotasi")

# Visualisasi distribusi kelas (top 50)
fig, ax = plt.subplots(figsize=(14, 10))
top_n = min(50, len(sorted_classes))
top_classes = sorted_classes[:top_n]
names = [class_names[cid] if cid < len(class_names) else f"c{cid}" for cid, _ in top_classes]
counts = [count for _, count in top_classes]

bars = ax.barh(range(top_n), counts, color=plt.cm.viridis(np.linspace(0.2, 0.8, top_n)))
ax.set_yticks(range(top_n))
ax.set_yticklabels(names, fontsize=8)
ax.invert_yaxis()
ax.set_xlabel('Jumlah Anotasi', fontsize=12)
ax.set_title(f'Top {top_n} Kelas dengan Anotasi Terbanyak', fontsize=14, fontweight='bold')
ax.grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(HOME, 'class_distribution.png'), dpi=150, bbox_inches='tight')
plt.show()

# Histogram distribusi keseluruhan
fig, ax = plt.subplots(figsize=(10, 5))
all_counts = [count for _, count in sorted_classes]
ax.hist(all_counts, bins=30, color='steelblue', edgecolor='black', alpha=0.7)
ax.set_xlabel('Jumlah Anotasi per Kelas', fontsize=12)
ax.set_ylabel('Jumlah Kelas', fontsize=12)
ax.set_title('Distribusi Jumlah Anotasi per Kelas', fontsize=14, fontweight='bold')
ax.axvline(np.mean(all_counts), color='red', linestyle='--', label=f'Rata-rata: {np.mean(all_counts):.1f}')
ax.axvline(np.median(all_counts), color='orange', linestyle='--', label=f'Median: {np.median(all_counts):.1f}')
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(HOME, 'class_distribution_histogram.png'), dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# ### 3.2 Sampel Gambar dari Dataset
#
# Berikut adalah contoh-contoh gambar dari dataset training beserta
# bounding box dan label kelasnya. Ini membantu kita memahami
# kualitas data dan variasi yang ada.

# %%
import supervision as sv
import cv2

# Ambil sampel gambar dari train set
train_img_dir = os.path.join(DATASET_LOCATION, 'train', 'images')
train_lbl_dir = os.path.join(DATASET_LOCATION, 'train', 'labels')
sample_images = os.listdir(train_img_dir)[:16]  # Ambil 16 sampel

# Setup annotators
box_annotator = sv.BoxAnnotator(thickness=2)
label_annotator = sv.LabelAnnotator(text_scale=0.5, text_thickness=1)

fig, axes = plt.subplots(4, 4, figsize=(20, 20))
fig.suptitle('Sampel Gambar dari Dataset Training', fontsize=18, fontweight='bold', y=1.01)

for idx, img_name in enumerate(sample_images):
    ax = axes[idx // 4][idx % 4]

    # Baca gambar
    img_path = os.path.join(train_img_dir, img_name)
    image = cv2.imread(img_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w = image.shape[:2]

    # Baca label
    label_name = os.path.splitext(img_name)[0] + '.txt'
    label_path = os.path.join(train_lbl_dir, label_name)

    if os.path.exists(label_path):
        with open(label_path, 'r') as f:
            for line in f.readlines():
                parts = line.strip().split()
                if len(parts) >= 5:
                    cls_id = int(parts[0])
                    x_center, y_center, bw, bh = map(float, parts[1:5])

                    # Konversi YOLO format ke pixel coordinates
                    x1 = int((x_center - bw / 2) * w)
                    y1 = int((y_center - bh / 2) * h)
                    x2 = int((x_center + bw / 2) * w)
                    y2 = int((y_center + bh / 2) * h)

                    # Gambar bounding box
                    rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                            linewidth=2, edgecolor='red', facecolor='none')
                    ax.add_patch(rect)

                    # Tambah label
                    label = class_names[cls_id] if cls_id < len(class_names) else str(cls_id)
                    ax.text(x1, y1 - 5, label, color='white', fontsize=7,
                            bbox=dict(boxstyle='round,pad=0.2', facecolor='red', alpha=0.7))

    ax.imshow(image_rgb)
    ax.set_title(img_name[:20], fontsize=8)
    ax.axis('off')

plt.tight_layout()
plt.savefig(os.path.join(HOME, 'sample_images.png'), dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# ## 4. Analisis Distribusi Anotasi
#
# Bagian ini menganalisis karakteristik bounding box dalam dataset:
# - **Ukuran bounding box**: Lebar dan tinggi relatif terhadap gambar
# - **Aspek rasio**: Rasio lebar terhadap tinggi
# - **Area bounding box**: Seberapa besar objek dalam frame
#
# Informasi ini penting untuk memahami skala objek yang akan dideteksi
# dan mengoptimalkan anchor box pada model.

# %%
# Kumpulkan statistik bounding box dari semua label
bbox_widths = []
bbox_heights = []
bbox_areas = []
bbox_aspect_ratios = []

for split in ['train', 'valid', 'test']:
    lbl_dir = os.path.join(DATASET_LOCATION, split, 'labels')
    if not os.path.exists(lbl_dir):
        continue
    for label_file in os.listdir(lbl_dir):
        if label_file.endswith('.txt'):
            with open(os.path.join(lbl_dir, label_file), 'r') as f:
                for line in f.readlines():
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        _, xc, yc, w, h = parts[:5]
                        w, h = float(w), float(h)
                        bbox_widths.append(w)
                        bbox_heights.append(h)
                        bbox_areas.append(w * h)
                        if h > 0:
                            bbox_aspect_ratios.append(w / h)

print(f"Total bounding box dianalisis: {len(bbox_widths)}")
print(f"Rata-rata lebar (relatif): {np.mean(bbox_widths):.4f}")
print(f"Rata-rata tinggi (relatif): {np.mean(bbox_heights):.4f}")
print(f"Rata-rata area (relatif): {np.mean(bbox_areas):.4f}")
print(f"Rata-rata aspek rasio: {np.mean(bbox_aspect_ratios):.4f}")

# Visualisasi distribusi bounding box
fig, axes = plt.subplots(2, 2, figsize=(14, 12))
fig.suptitle('Analisis Distribusi Bounding Box', fontsize=16, fontweight='bold')

# Plot 1: Scatter lebar vs tinggi
axes[0, 0].scatter(bbox_widths, bbox_heights, alpha=0.1, s=5, color='steelblue')
axes[0, 0].set_xlabel('Lebar (relatif)', fontsize=11)
axes[0, 0].set_ylabel('Tinggi (relatif)', fontsize=11)
axes[0, 0].set_title('Lebar vs Tinggi Bounding Box', fontsize=12)
axes[0, 0].set_xlim(0, 1)
axes[0, 0].set_ylim(0, 1)
axes[0, 0].plot([0, 1], [0, 1], 'r--', alpha=0.5, label='Rasio 1:1')
axes[0, 0].legend()
axes[0, 0].grid(alpha=0.3)

# Plot 2: Histogram aspek rasio
axes[0, 1].hist(bbox_aspect_ratios, bins=50, color='coral', edgecolor='black', alpha=0.7)
axes[0, 1].set_xlabel('Aspek Rasio (lebar/tinggi)', fontsize=11)
axes[0, 1].set_ylabel('Jumlah', fontsize=11)
axes[0, 1].set_title('Distribusi Aspek Rasio', fontsize=12)
axes[0, 1].axvline(1.0, color='red', linestyle='--', label='Rasio 1:1')
axes[0, 1].legend()
axes[0, 1].grid(alpha=0.3)

# Plot 3: Histogram area
axes[1, 0].hist(bbox_areas, bins=50, color='mediumseagreen', edgecolor='black', alpha=0.7)
axes[1, 0].set_xlabel('Area Bounding Box (relatif)', fontsize=11)
axes[1, 0].set_ylabel('Jumlah', fontsize=11)
axes[1, 0].set_title('Distribusi Area Bounding Box', fontsize=12)
axes[1, 0].grid(alpha=0.3)

# Plot 4: Histogram lebar dan tinggi
axes[1, 1].hist(bbox_widths, bins=50, alpha=0.6, color='steelblue', label='Lebar', edgecolor='black')
axes[1, 1].hist(bbox_heights, bins=50, alpha=0.6, color='coral', label='Tinggi', edgecolor='black')
axes[1, 1].set_xlabel('Ukuran (relatif)', fontsize=11)
axes[1, 1].set_ylabel('Jumlah', fontsize=11)
axes[1, 1].set_title('Distribusi Lebar dan Tinggi', fontsize=12)
axes[1, 1].legend()
axes[1, 1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(HOME, 'bbox_analysis.png'), dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# ## 5. Visualisasi Augmentasi Data
#
# Augmentasi data adalah teknik penting untuk meningkatkan variasi dataset
# dan mencegah overfitting. YOLOv11 sudah memiliki augmentasi built-in
# selama training, di antaranya:
#
# - **Mosaic**: Menggabungkan 4 gambar menjadi satu
# - **MixUp**: Mencampur dua gambar secara linear
# - **Random Horizontal Flip**: Membalik gambar secara horizontal
# - **HSV Augmentasi**: Perubahan hue, saturation, value
# - **Translate**: Pergeseran gambar secara random
# - **Scale**: Perubahan skala gambar
#
# Di bawah ini kita demonstrasikan augmentasi menggunakan library `albumentations`
# untuk melihat efek visual dari setiap transformasi.

# %%
import albumentations as A
from albumentations.pytorch import ToTensorV2

# Ambil satu sampel gambar
sample_img_name = random.choice(os.listdir(train_img_dir))
sample_img_path = os.path.join(train_img_dir, sample_img_name)
sample_image = cv2.imread(sample_img_path)
sample_image_rgb = cv2.cvtColor(sample_image, cv2.COLOR_BGR2RGB)

# Definisikan berbagai augmentasi
augmentations = {
    'Original': A.Compose([]),
    'Horizontal Flip': A.HorizontalFlip(p=1.0),
    'Random Brightness/Contrast': A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=1.0),
    'Hue Saturation Value': A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=1.0),
    'CLAHE': A.CLAHE(clip_limit=4.0, tile_grid_size=(8, 8), p=1.0),
    'Gaussian Blur': A.GaussianBlur(blur_limit=(3, 7), p=1.0),
    'Random Rotate': A.Rotate(limit=15, p=1.0),
    'Color Jitter': A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=1.0),
}

# Visualisasi semua augmentasi
fig, axes = plt.subplots(2, 4, figsize=(20, 10))
fig.suptitle('Demo Augmentasi Data dengan Albumentations', fontsize=16, fontweight='bold')

for idx, (name, transform) in enumerate(augmentations.items()):
    ax = axes[idx // 4][idx % 4]
    if name == 'Original':
        augmented = image=sample_image_rgb
    else:
        augmented = transform(image=sample_image_rgb)['image']
    ax.imshow(augmented)
    ax.set_title(name, fontsize=11, fontweight='bold')
    ax.axis('off')

plt.tight_layout()
plt.savefig(os.path.join(HOME, 'augmentation_demo.png'), dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# ### 5.1 Konfigurasi Augmentasi YOLOv11
#
# YOLOv11 memiliki hyperparameter augmentasi bawaan yang bisa dikustomisasi.
# Berikut adalah konfigurasi augmentasi default yang digunakan selama training.
# Kita tidak perlu mengubahnya kecuali ada alasan spesifik.

# %%
# Tampilkan hyperparameter augmentasi default YOLOv11
default_model = YOLO("yolo11n.pt")
augment_params = {
    'hsv_h': 0.015,      # Augmentasi HSV - Hue
    'hsv_s': 0.7,        # Augmentasi HSV - Saturation
    'hsv_v': 0.4,        # Augmentasi HSV - Value
    'degrees': 0.0,      # Rotasi (derajat)
    'translate': 0.1,    # Translasi (fraksi)
    'scale': 0.5,        # Skala (gain)
    'shear': 0.0,        # Shear (derajat)
    'perspective': 0.0,  # Perspektif
    'flipud': 0.0,       # Flip atas-bawah (probabilitas)
    'fliplr': 0.5,       # Flip kiri-kanan (probabilitas)
    'bgr': 0.0,          # Saluran BGR (probabilitas)
    'mosaic': 1.0,       # Mosaic (probabilitas)
    'mixup': 0.0,        # MixUp (probabilitas)
    'copy_paste': 0.0,   # Copy-paste (probabilitas)
    'erasing': 0.4,      # Random erasing (probabilitas)
    'crop_fraction': 1.0, # Crop fraction
}

print("=" * 50)
print("HYPERPARAMETER AUGMENTASI YOLOv11 DEFAULT")
print("=" * 50)
for param, value in augment_params.items():
    print(f"  {param:20s}: {value}")
print("=" * 50)
print("\nCatatan: Parameter ini akan diterapkan otomatis selama training.")
print("Untuk dataset kecil, augmentasi yang agresif dapat membantu.")
print("Untuk dataset besar, augmentasi default biasanya sudah cukup.")

# %% [markdown]
# ## 6. Inference dengan Model Pre-trained (Baseline)
#
# Sebelum melakukan fine-tuning, kita jalankan inference menggunakan model
# YOLOv11n yang sudah di-pre-train pada dataset COCO. Ini memberikan kita
# **baseline** untuk membandingkan hasil setelah fine-tuning.
#
# Model pre-trained pada COCO sudah mengenali 80 objek umum (orang, mobil, dll),
# tetapi belum mengenali makanan Indonesia secara spesifik. Inilah mengapa
# fine-tuning diperlukan.

# %%
# Jalankan inference pada beberapa sampel gambar dari test set
test_img_dir = os.path.join(DATASET_LOCATION, 'test', 'images')
test_samples = random.sample(os.listdir(test_img_dir), min(4, len(test_img_dir)))

# Load model pre-trained
baseline_model = YOLO("yolo11n.pt")

fig, axes = plt.subplots(1, len(test_samples), figsize=(5 * len(test_samples), 5))
fig.suptitle('Inference dengan Model Pre-trained COCO (Sebelum Fine-tuning)', fontsize=14, fontweight='bold')

if len(test_samples) == 1:
    axes = [axes]

for idx, img_name in enumerate(test_samples):
    img_path = os.path.join(test_img_dir, img_name)
    results = baseline_model.predict(img_path, conf=0.25, verbose=False)

    # Plot hasil
    annotated = results[0].plot()
    annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    axes[idx].imshow(annotated_rgb)

    n_det = len(results[0].boxes)
    axes[idx].set_title(f'{img_name[:15]}...\n{n_det} deteksi', fontsize=9)
    axes[idx].axis('off')

plt.tight_layout()
plt.savefig(os.path.join(HOME, 'baseline_inference.png'), dpi=150, bbox_inches='tight')
plt.show()

print("\nCatatan: Model pre-trained COCO mendeteksi objek umum, BUKAN makanan Indonesia.")
print("Setelah fine-tuning, model akan mengenali ~260 kelas makanan Indonesia.")

# %% [markdown]
# ## 7. Konfigurasi Training
#
# Berikut adalah konfigurasi training yang dioptimasi untuk Google Colab
# dengan GPU T4 (16GB VRAM):
#
# | Parameter | Nilai | Keterangan |
# |-----------|-------|------------|
# | `model` | `yolo11n.pt` | Model Nano - 2.6M parameter, tercepat |
# | `epochs` | `100` | Jumlah epoch training |
# | `imgsz` | `640` | Ukuran input gambar |
# | `batch` | `16` | Batch size (optimal untuk T4 16GB) |
# | `device` | `0` | Single GPU T4 |
# | `optimizer` | `auto` | Optimizer otomatis (SGD/Adam) |
# | `patience` | `50` | Early stopping jika tidak ada perbaikan |
# | `plots` | `True` | Simpan visualisasi training |

# %%
# Definisikan konfigurasi training
TRAINING_CONFIG = {
    'model': 'yolo11n.pt',
    'data': os.path.join(DATASET_LOCATION, 'data.yaml'),
    'epochs': 100,
    'imgsz': 640,
    'batch': 16,          # Optimal untuk T4 (16GB VRAM)
    'device': 0,          # Single GPU T4
    'optimizer': 'auto',  # SGD/Adam/AdamW otomatis
    'patience': 50,       # Early stopping
    'plots': True,        # Simpan plot hasil training
    'project': 'snapcal_training',
    'name': 'yolov11n_indonesian_food',
    'exist_ok': True,     # Timpa jika sudah ada
    'pretrained': True,   # Gunakan bobot pre-trained
    'verbose': True,      # Tampilkan detail training
    'seed': 42,           # Reproducibility
    'cos_lr': True,       # Cosine learning rate scheduler
    'close_mosaic': 10,   # Matikan mosaic 10 epoch terakhir
    'amp': True,          # Automatic Mixed Precision untuk T4
}

print("=" * 60)
print("KONFIGURASI TRAINING")
print("=" * 60)
for key, value in TRAINING_CONFIG.items():
    print(f"  {key:15s}: {value}")
print("=" * 60)
print(f"\nModel: {TRAINING_CONFIG['model']}")
print(f"Dataset: {TRAINING_CONFIG['data']}")
print(f"Epochs: {TRAINING_CONFIG['epochs']}")
print(f"Batch Size: {TRAINING_CONFIG['batch']}")
print(f"Image Size: {TRAINING_CONFIG['imgsz']}")
print(f"GPU: T4 (device={TRAINING_CONFIG['device']})")

# %% [markdown]
# ## 8. Training YOLOv11
#
# Tahap ini melakukan fine-tuning model YOLOv11n pada dataset makanan Indonesia.
# Proses training akan:
# 1. Memuat bobot pre-trained dari COCO
# 2. Mengganti head deteksi sesuai jumlah kelas dataset (~260 kelas)
# 3. Melatih selama 100 epoch dengan augmentasi data
# 4. Menyimpan bobot terbaik (`best.pt`) dan bobot terakhir (`last.pt`)
# 5. Menghasilkan plot metrik training secara otomatis
#
# **Estimasi waktu**: ~30-60 menit untuk 100 epoch pada T4

# %%
# Load model dan mulai training
model = YOLO(TRAINING_CONFIG['model'])

print("Memulai training...")
print("=" * 60)

results = model.train(
    data=TRAINING_CONFIG['data'],
    epochs=TRAINING_CONFIG['epochs'],
    imgsz=TRAINING_CONFIG['imgsz'],
    batch=TRAINING_CONFIG['batch'],
    device=TRAINING_CONFIG['device'],
    optimizer=TRAINING_CONFIG['optimizer'],
    patience=TRAINING_CONFIG['patience'],
    plots=TRAINING_CONFIG['plots'],
    project=TRAINING_CONFIG['project'],
    name=TRAINING_CONFIG['name'],
    exist_ok=TRAINING_CONFIG['exist_ok'],
    pretrained=TRAINING_CONFIG['pretrained'],
    verbose=TRAINING_CONFIG['verbose'],
    seed=TRAINING_CONFIG['seed'],
    cos_lr=TRAINING_CONFIG['cos_lr'],
    close_mosaic=TRAINING_CONFIG['close_mosaic'],
    amp=TRAINING_CONFIG['amp'],
)

print("=" * 60)
print("Training selesai!")
print(f"Hasil disimpan di: {results.save_dir}")

# %% [markdown]
# ## 9. Visualisasi Hasil Training
#
# Ultralytics secara otomatis menyimpan berbagai plot selama training.
# Kita akan menampilkan visualisasi utama untuk menganalisis performa training:
#
# - **results.png**: Kurva loss dan metrik selama training
# - **confusion_matrix.png**: Matriks kebingungan (confusion matrix)
# - **confusion_matrix_normalized.png**: Matriks kebingungan ternormalisasi
# - **val_batch*_pred.jpg**: Contoh prediksi pada validation set

# %%
# Tentukan direktori hasil training
training_dir = os.path.join(HOME, 'snapcal_training', 'yolov11n_indonesian_food')

# Tampilkan file yang dihasilkan
print("File hasil training:")
for f in sorted(os.listdir(training_dir)):
    fpath = os.path.join(training_dir, f)
    if os.path.isfile(fpath):
        size = os.path.getsize(fpath)
        print(f"  {f:40s} ({size/1024:.1f} KB)")

# %% [markdown]
# ### 9.1 Kurva Training (Loss & Metrik)

# %%
# Tampilkan results.png
results_path = os.path.join(training_dir, 'results.png')
if os.path.exists(results_path):
    display(IPyImage(filename=results_path, width=1000))
else:
    print("File results.png tidak ditemukan")

# %% [markdown]
# ### 9.2 Confusion Matrix
#
# Confusion matrix menunjukkan seberapa baik model membedakan antar kelas.
# Diagonal utama menunjukkan prediksi yang benar, sedangkan di luar diagonal
# menunjukkan kesalahan klasifikasi.

# %%
# Tampilkan confusion matrix
cm_path = os.path.join(training_dir, 'confusion_matrix.png')
if os.path.exists(cm_path):
    display(IPyImage(filename=cm_path, width=800))

cm_norm_path = os.path.join(training_dir, 'confusion_matrix_normalized.png')
if os.path.exists(cm_norm_path):
    display(IPyImage(filename=cm_norm_path, width=800))

# %% [markdown]
# ### 9.3 Contoh Prediksi pada Validation Set
#
# Berikut adalah contoh prediksi model pada batch validation.
# Green box = ground truth, Red box = prediksi model.

# %%
# Tampilkan contoh prediksi pada validation batch
for i in range(3):
    val_path = os.path.join(training_dir, f'val_batch{i}_pred.jpg')
    if os.path.exists(val_path):
        print(f"\n--- Validation Batch {i} (Prediksi) ---")
        display(IPyImage(filename=val_path, width=800))

# Tampilkan juga ground truth
for i in range(3):
    val_gt_path = os.path.join(training_dir, f'val_batch{i}_labels.jpg')
    if os.path.exists(val_gt_path):
        print(f"\n--- Validation Batch {i} (Ground Truth) ---")
        display(IPyImage(filename=val_gt_path, width=800))

# %% [markdown]
# ## 10. Validasi Model pada Test Set
#
# Setelah training selesai, kita evaluasi model pada test set yang
# tidak pernah dilihat selama training. Metrik yang diukur:
#
# - **mAP50**: Mean Average Precision pada IoU threshold 0.50
# - **mAP50-95**: Mean Average Precision pada IoU threshold 0.50-0.95
# - **Precision**: Proporsi deteksi benar dari semua deteksi
# - **Recall**: Proporsi objek terdeteksi dari semua objek yang ada

# %%
# Load bobot terbaik
best_model_path = os.path.join(training_dir, 'weights', 'best.pt')
model = YOLO(best_model_path)

# Validasi pada test set
print("Melakukan validasi pada test set...")
val_results = model.val(
    data=os.path.join(DATASET_LOCATION, 'data.yaml'),
    split='test',
    plots=True,
)

# Tampilkan metrik utama
print("\n" + "=" * 60)
print("HASIL VALIDASI PADA TEST SET")
print("=" * 60)
print(f"mAP50      : {val_results.box.map50:.4f}")
print(f"mAP50-95   : {val_results.box.map:.4f}")
print(f"Precision  : {val_results.box.mp:.4f}")
print(f"Recall     : {val_results.box.mr:.4f}")
print(f"Jumlah kelas: {val_results.box.nc}")
print("=" * 60)

# %% [markdown]
# ### 10.1 PR Curve dan F1 Curve

# %%
# Tampilkan PR curve dan F1 curve dari validasi
val_dir = val_results.save_dir if hasattr(val_results, 'save_dir') else None

if val_dir:
    for curve_name in ['PR_curve.png', 'F1_curve.png', 'P_curve.png', 'R_curve.png']:
        curve_path = os.path.join(val_dir, curve_name)
        if os.path.exists(curve_path):
            print(f"\n--- {curve_name} ---")
            display(IPyImage(filename=curve_path, width=800))

# %% [markdown]
# ## 11. Analisis Per-Kelas
#
# Analisis performa per kelas membantu mengidentifikasi:
# - **Kelas kuat**: Kelas dengan mAP tinggi (model mengenali dengan baik)
# - **Kelas lemah**: Kelas dengan mAP rendah (perlu perhatian lebih)
#
# Kelas lemah biasanya disebabkan oleh:
# - Jumlah sampel sedikit (class imbalance)
# - Variasi visual tinggi antar sampel
# - Kemiripan dengan kelas lain

# %%
# Analisis per kelas dari hasil validasi
if hasattr(val_results, 'box') and hasattr(val_results.box, 'ap_class_index'):
    # Ambil mAP50 per kelas
    ap50_per_class = val_results.box.ap50
    class_indices = val_results.box.ap_class_index
    class_names_list = val_results.names

    # Buat mapping kelas -> mAP50
    class_map = {}
    for idx, ap50 in zip(class_indices, ap50_per_class):
        name = class_names_list.get(idx, f'class_{idx}')
        class_map[name] = ap50

    # Sort berdasarkan mAP50
    sorted_map = sorted(class_map.items(), key=lambda x: x[1], reverse=True)

    # Visualisasi top 30 dan bottom 30
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 10))

    # Top 30 kelas terbaik
    top_n = min(30, len(sorted_map))
    top_classes = sorted_map[:top_n]
    names_top = [c[0] for c in top_classes]
    maps_top = [c[1] for c in top_classes]

    bars1 = ax1.barh(range(top_n), maps_top, color='forestgreen', alpha=0.8)
    ax1.set_yticks(range(top_n))
    ax1.set_yticklabels(names_top, fontsize=8)
    ax1.invert_yaxis()
    ax1.set_xlabel('mAP50', fontsize=12)
    ax1.set_title(f'Top {top_n} Kelas Terbaik (mAP50 Tertinggi)', fontsize=13, fontweight='bold')
    ax1.set_xlim(0, 1)
    ax1.grid(axis='x', alpha=0.3)

    # Bottom 30 kelas terlemah
    bottom_n = min(30, len(sorted_map))
    bottom_classes = sorted_map[-bottom_n:]
    names_bottom = [c[0] for c in bottom_classes]
    maps_bottom = [c[1] for c in bottom_classes]

    bars2 = ax2.barh(range(bottom_n), maps_bottom, color='tomato', alpha=0.8)
    ax2.set_yticks(range(bottom_n))
    ax2.set_yticklabels(names_bottom, fontsize=8)
    ax2.invert_yaxis()
    ax2.set_xlabel('mAP50', fontsize=12)
    ax2.set_title(f'Bottom {bottom_n} Kelas Terlemah (mAP50 Terendah)', fontsize=13, fontweight='bold')
    ax2.set_xlim(0, 1)
    ax2.grid(axis='x', alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(HOME, 'per_class_analysis.png'), dpi=150, bbox_inches='tight')
    plt.show()

    # Statistik ringkas
    all_maps = [v for _, v in sorted_map]
    print(f"\nStatistik mAP50 per kelas:")
    print(f"  Rata-rata : {np.mean(all_maps):.4f}")
    print(f"  Median    : {np.median(all_maps):.4f}")
    print(f"  Min       : {np.min(all_maps):.4f} ({sorted_map[-1][0]})")
    print(f"  Max       : {np.max(all_maps):.4f} ({sorted_map[0][0]})")
    print(f"  Std       : {np.std(all_maps):.4f}")

    # Distribusi mAP50
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(all_maps, bins=30, color='steelblue', edgecolor='black', alpha=0.7)
    ax.axvline(np.mean(all_maps), color='red', linestyle='--', label=f'Rata-rata: {np.mean(all_maps):.3f}')
    ax.set_xlabel('mAP50', fontsize=12)
    ax.set_ylabel('Jumlah Kelas', fontsize=12)
    ax.set_title('Distribusi mAP50 per Kelas', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(HOME, 'map50_distribution.png'), dpi=150, bbox_inches='tight')
    plt.show()

# %% [markdown]
# ## 12. Inference pada Test Set
#
# Sekarang kita jalankan inference pada gambar-gambar test yang belum pernah
# dilihat model selama training. Ini menguji kemampuan generalisasi model
# pada data baru.

# %%
# Jalankan inference pada test set
test_img_dir = os.path.join(DATASET_LOCATION, 'test', 'images')
test_images = os.listdir(test_img_dir)

# Pilih sampel random untuk divisualisasikan
n_samples = min(9, len(test_images))
sample_test_images = random.sample(test_images, n_samples)

print(f"Menjalankan inference pada {n_samples} sampel gambar test...")

# Setup annotators
box_annotator = sv.BoxAnnotator(thickness=2)
label_annotator = sv.LabelAnnotator(text_scale=0.6, text_thickness=1)

fig, axes = plt.subplots(3, 3, figsize=(18, 18))
fig.suptitle('Hasil Inference pada Test Set (Model Fine-tuned)', fontsize=16, fontweight='bold')

for idx, img_name in enumerate(sample_test_images):
    ax = axes[idx // 3][idx % 3]
    img_path = os.path.join(test_img_dir, img_name)

    # Jalankan inference
    results = model.predict(img_path, conf=0.25, verbose=False)
    result = results[0]

    # Konversi ke supervision detections
    detections = sv.Detections.from_ultralytics(result)

    # Annotate gambar
    image = cv2.imread(img_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    annotated = box_annotator.annotate(scene=image_rgb.copy(), detections=detections)
    annotated = label_annotator.annotate(scene=annotated, detections=detections)

    n_det = len(detections)
    ax.imshow(annotated)
    ax.set_title(f'{img_name[:20]}...\n{n_det} objek terdeteksi', fontsize=9)
    ax.axis('off')

# Sembunyikan subplot kosong jika ada
for idx in range(n_samples, 9):
    axes[idx // 3][idx % 3].axis('off')

plt.tight_layout()
plt.savefig(os.path.join(HOME, 'test_inference_results.png'), dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# ## 13. Benchmark Kecepatan Inference
#
# Pengukuran kecepatan inference penting untuk deployment di production.
# Kita mengukur:
# - **Waktu inference per gambar** (milidetik)
# - **FPS** (Frames Per Second)
# - Perbandingan pada berbagai ukuran input (`imgsz`)

# %%
# Benchmark kecepatan inference
import time

benchmark_model = YOLO(best_model_path)

# Ambil sampel gambar untuk benchmark
bench_images = [os.path.join(test_img_dir, f) for f in os.listdir(test_img_dir)[:50]]

# Benchmark pada berbagai ukuran
image_sizes = [320, 480, 640]
benchmark_results = {}

for imgsz in image_sizes:
    print(f"\nBenchmark pada imgsz={imgsz}...")

    # Warmup
    for img_path in bench_images[:5]:
        benchmark_model.predict(img_path, imgsz=imgsz, verbose=False)

    # Benchmark
    times = []
    for img_path in bench_images:
        start = time.time()
        benchmark_model.predict(img_path, imgsz=imgsz, verbose=False)
        elapsed = time.time() - start
        times.append(elapsed * 1000)  # Convert ke ms

    avg_time = np.mean(times)
    fps = 1000 / avg_time
    benchmark_results[imgsz] = {'avg_ms': avg_time, 'fps': fps, 'std_ms': np.std(times)}
    print(f"  Rata-rata: {avg_time:.2f} ms | FPS: {fps:.1f} | Std: {np.std(times):.2f} ms")

# Visualisasi hasil benchmark
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

sizes = list(benchmark_results.keys())
avg_times = [benchmark_results[s]['avg_ms'] for s in sizes]
fps_values = [benchmark_results[s]['fps'] for s in sizes]

# Plot waktu inference
bars1 = ax1.bar([str(s) for s in sizes], avg_times, color='steelblue', edgecolor='black')
ax1.set_xlabel('Ukuran Input (imgsz)', fontsize=12)
ax1.set_ylabel('Waktu Inference (ms)', fontsize=12)
ax1.set_title('Waktu Inference per Gambar', fontsize=14, fontweight='bold')
for bar, val in zip(bars1, avg_times):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
             f'{val:.1f}ms', ha='center', fontsize=11, fontweight='bold')
ax1.grid(axis='y', alpha=0.3)

# Plot FPS
bars2 = ax2.bar([str(s) for s in sizes], fps_values, color='coral', edgecolor='black')
ax2.set_xlabel('Ukuran Input (imgsz)', fontsize=12)
ax2.set_ylabel('FPS', fontsize=12)
ax2.set_title('Frames Per Second (FPS)', fontsize=14, fontweight='bold')
for bar, val in zip(bars2, fps_values):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
             f'{val:.1f}', ha='center', fontsize=11, fontweight='bold')
ax2.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(HOME, 'speed_benchmark.png'), dpi=150, bbox_inches='tight')
plt.show()

# Ringkasan
print("\n" + "=" * 50)
print("RINGKASAN BENCHMARK KECEPATAN")
print("=" * 50)
for imgsz, data in benchmark_results.items():
    print(f"  imgsz={imgsz}: {data['avg_ms']:.2f} ms ({data['fps']:.1f} FPS)")
print("=" * 50)

# %% [markdown]
# ## 14. Export Model
#
# Model di-export ke format ONNX (Open Neural Network Exchange) untuk
# memudahkan deployment di berbagai platform. ONNX mendukung:
# - CPU inference
# - GPU inference
# - Mobile deployment (dengan ONNX Runtime Mobile)
# - Edge devices
#
# Selain ONNX, Ultralytics juga mendukung export ke format lain:
# - TorchScript, TensorRT, CoreML, TFLite, dll.

# %%
# Export model ke ONNX
print("Mengexport model ke ONNX...")
export_path = model.export(format="onnx")
print(f"Model berhasil di-export ke: {export_path}")

# Tampilkan ukuran file
best_pt_size = os.path.getsize(best_model_path) / (1024 * 1024)
onnx_size = os.path.getsize(export_path) / (1024 * 1024)

print(f"\nUkuran file:")
print(f"  best.pt  : {best_pt_size:.2f} MB")
print(f"  best.onnx: {onnx_size:.2f} MB")

# %% [markdown]
# ## 15. Kesimpulan dan Langkah Selanjutnya
#
# ### Ringkasan Hasil
#
# Notebook ini telah menyelesaikan pipeline lengkap training model deteksi
# makanan Indonesia menggunakan YOLOv11:
#
# 1. **Dataset**: ~260 kelas makanan Indonesia dari Roboflow
# 2. **Model**: YOLOv11n (Nano) - 2.6M parameter
# 3. **Training**: 100 epoch pada Google Colab T4
# 4. **Evaluasi**: mAP50, mAP50-95, precision, recall
# 5. **Export**: ONNX untuk deployment
#
# ### File yang Dihasilkan
#
# | File | Keterangan |
# |------|------------|
# | `snapcal_training/yolov11n_indonesian_food/weights/best.pt` | Bobot model terbaik (PyTorch) |
# | `snapcal_training/yolov11n_indonesian_food/weights/best.onnx` | Model dalam format ONNX |
# | `snapcal_training/yolov11n_indonesian_food/results.png` | Kurva training |
# | `snapcal_training/yolov11n_indonesian_food/confusion_matrix.png` | Confusion matrix |
#
# ### Langkah Selanjutnya
#
# - **Deploy model** ke API backend menggunakan FastAPI/Flask
# - **Optimasi** dengan TensorRT untuk inference lebih cepat
# - **Iterasi** dengan menambah data untuk kelas yang lemah
# - **Coba model lebih besar** (YOLOv11s, YOLOv11m) jika akurasi perlu ditingkatkan
# - **Quantization** untuk deployment di mobile/edge devices
#
# ---
# *Notebook ini dibuat untuk proyek SnapCal - Indonesian Food Calorie Tracker*
