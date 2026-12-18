"""
Görev 34 için örnek tablo üretir: çizgili bir staj takip tablosu, taranmış gibi hafif bozuk

Çalıştırma (proje kökünden):
    python 25_ocr_tablo/ornek_tablo.py

Çıktılar (data/ocr/tablo/):
    tablo.png         taranmış tablo
    tablo_dogru.csv   tablodaki doğru değerler
"""
import csv
import logging
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT_DIR / "data" / "ocr" / "tablo"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

ROWS = [
    ["Ad Soyad", "Bölüm", "Başlangıç", "Gün", "Not"],
    ["Ayşe Yılmaz", "Bilgisayar", "05.01.2027", "20", "92"],
    ["Mehmet Demir", "Elektrik", "12.01.2027", "30", "85"],
    ["Zeynep Kaya", "Endüstri", "19.01.2027", "20", "78"],
    ["Ali Şahin", "Makine", "02.02.2027", "25", "88"],
    ["Elif Öztürk", "Yazılım", "09.02.2027", "30", "95"],
    ["Can Güneş", "Bilgisayar", "16.02.2027", "20", "81"],
]
COL_WIDTHS = [300, 230, 230, 110, 110]   # sütunlar farklı genişlikte
ROW_HEIGHT = 70
LEFT, TOP = 80, 160

WIDTH, HEIGHT = 1240, 860
font_title = ImageFont.truetype("arialbd.ttf", 40)
font_head = ImageFont.truetype("arialbd.ttf", 30)
font = ImageFont.truetype("arial.ttf", 30)

page = Image.new("L", (WIDTH, HEIGHT), 255)
draw = ImageDraw.Draw(page)
draw.text((LEFT, 70), "Staj Takip Tablosu - Ocak / Şubat 2027", font=font_title, fill=0)

right = LEFT + sum(COL_WIDTHS)
bottom = TOP + ROW_HEIGHT * len(ROWS)
draw.rectangle((LEFT, TOP, right, TOP + ROW_HEIGHT), fill=225)        # başlık satırı gri
for r in range(len(ROWS) + 1):                                       # yatay çizgiler
    y = TOP + r * ROW_HEIGHT
    draw.line((LEFT, y, right, y), fill=0, width=3 if r in (0, 1, len(ROWS)) else 2)
x = LEFT
for c in range(len(COL_WIDTHS) + 1):                                 # dikey çizgiler
    draw.line((x, TOP, x, bottom), fill=0, width=2)
    if c < len(COL_WIDTHS):
        x += COL_WIDTHS[c]

for r, row in enumerate(ROWS):
    x = LEFT
    for c, value in enumerate(row):
        draw.text((x + 15, TOP + r * ROW_HEIGHT + 18), value, font=font_head if r == 0 else font, fill=0)
        x += COL_WIDTHS[c]

draw.text((LEFT, bottom + 40), "Not: puanlar 100 üzerinden.", font=font, fill=60)

# tarayıcıdan geçmiş gibi: biraz eğik, gürültülü, hafif bulanık
image = np.array(page).astype(np.float32)
rotation = cv2.getRotationMatrix2D((WIDTH / 2, HEIGHT / 2), 0.6, 1.0)
image = cv2.warpAffine(image, rotation, (WIDTH, HEIGHT), borderValue=255)
image = cv2.GaussianBlur(image, (3, 3), 0) + np.random.default_rng(0).normal(0, 8, image.shape)
cv2.imwrite(str(OUTPUT_DIR / "tablo.png"), np.clip(image, 0, 255).astype(np.uint8))

with open(OUTPUT_DIR / "tablo_dogru.csv", "w", encoding="utf-8", newline="") as f:
    csv.writer(f).writerows(ROWS)
logger.info("yazıldı: %s", OUTPUT_DIR)
