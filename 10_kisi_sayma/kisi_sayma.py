"""
Kişi sayma: kare başına sayım + izleme (tracking) ile tekil kişi sayısı

Çalıştırma (proje kökünden):
    python 10_kisi_sayma/kisi_sayma.py
"""
from pathlib import Path

import cv2
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parent.parent
VIDEO_PATH = ROOT_DIR / "data" / "15082604_2560_1440_30fps.mp4"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

model = YOLO("yolov8n.pt")

# 1) Kare başına sayım (bbox sayısı)


# 2) İzleme: her kişiye bir ID


# 3) Tekil kişi sayısı (aynı kişiyi tekrar sayma)


# 4) Sonucu videoya yaz
