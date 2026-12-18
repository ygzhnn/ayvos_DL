"""
Görev 33 için örnek form üretir: boş şablon + doldurulmuş 3 formun telefon fotoğrafı

Çalıştırma (proje kökünden):
    python 24_ocr_form/ornek_form.py

Çıktılar (data/ocr/form/):
    sablon.png          boş form (hizalamada referans)
    sablon.json         her alanın şablondaki kutusu: x, y, genişlik, yükseklik
    form_1.jpg ...      doldurulmuş, telefonla çekilmiş gibi formlar
    form_dogru.csv      formlara yazılan doğru değerler
"""
import csv
import json
import logging
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT_DIR / "data" / "ocr" / "form"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

WIDTH, HEIGHT = 1240, 1300
LABEL_X, BOX_X, BOX_W, BOX_H = 90, 420, 720, 70

# alan adı, formdaki etiket
TEXT_FIELDS = [
    ("ad_soyad", "Ad Soyad"),
    ("tc", "TC Kimlik No"),
    ("dogum_tarihi", "Doğum Tarihi"),
    ("telefon", "Telefon"),
    ("e_posta", "E-posta"),
    ("bolum", "Bölüm"),
]
# onay kutusu grubu: alan adı, etiket, seçenekler
CHOICE = ("staj_turu", "Staj Türü", ["Zorunlu", "Gönüllü"])

PEOPLE = [
    {"ad_soyad": "Ayşe Yılmaz", "tc": "10000000146", "dogum_tarihi": "14.03.1998",
     "telefon": "0532 456 78 90", "e_posta": "ayse.yilmaz@ornek.com",
     "bolum": "Bilgisayar Mühendisliği", "staj_turu": "Zorunlu"},
    {"ad_soyad": "Mehmet Demir", "tc": "12345678950", "dogum_tarihi": "02.11.2001",
     "telefon": "0544 123 45 67", "e_posta": "mehmet.demir@ornek.com",
     "bolum": "Elektrik Mühendisliği", "staj_turu": "Gönüllü"},
    {"ad_soyad": "Zeynep Kaya", "tc": "23456789012", "dogum_tarihi": "29.02.2000",
     "telefon": "0505 987 65 43", "e_posta": "zeynep.kaya@ornek.com",
     "bolum": "Endüstri Mühendisliği", "staj_turu": "Zorunlu"},
]

font_title = ImageFont.truetype("arialbd.ttf", 44)
font_label = ImageFont.truetype("arial.ttf", 30)
font_fill = ImageFont.truetype("calibri.ttf", 38)   # bilgisayarda doldurulmuş form

# ---- boş şablon
template = Image.new("L", (WIDTH, HEIGHT), 255)
draw = ImageDraw.Draw(template)
draw.text((LABEL_X, 60), "STAJ BAŞVURU FORMU", font=font_title, fill=0)
draw.text((LABEL_X, 125), "Lütfen kutuların içine okunaklı yazınız.", font=font_label, fill=90)
draw.rectangle((60, 40, WIDTH - 60, HEIGHT - 40), outline=0, width=3)

boxes = {}
y = 210
for name, label in TEXT_FIELDS:
    draw.text((LABEL_X, y + 18), label, font=font_label, fill=0)
    draw.rectangle((BOX_X, y, BOX_X + BOX_W, y + BOX_H), outline=0, width=2)
    boxes[name] = [BOX_X, y, BOX_W, BOX_H]
    y += 110

name, label, options = CHOICE
draw.text((LABEL_X, y + 18), label, font=font_label, fill=0)
x = BOX_X
for option in options:
    draw.rectangle((x, y + 15, x + 40, y + 55), outline=0, width=2)
    draw.text((x + 55, y + 18), option, font=font_label, fill=0)
    boxes[f"{name}:{option}"] = [x, y + 15, 40, 40]
    x += 260
y += 110
draw.text((LABEL_X, y + 18), "İmza", font=font_label, fill=0)
draw.rectangle((BOX_X, y, BOX_X + 400, y + 120), outline=0, width=2)

template.save(OUTPUT_DIR / "sablon.png")
(OUTPUT_DIR / "sablon.json").write_text(json.dumps(boxes, ensure_ascii=False, indent=2), encoding="utf-8")


def fill(person):
    page = template.copy()
    d = ImageDraw.Draw(page)
    for name, _ in TEXT_FIELDS:
        x, y, w, h = boxes[name]
        d.text((x + 15, y + 12), person[name], font=font_fill, fill=20)
    # seçilen kutuya çarpı
    x, y, w, h = boxes[f"{CHOICE[0]}:{person[CHOICE[0]]}"]
    d.line((x + 6, y + 6, x + w - 6, y + h - 6), fill=20, width=5)
    d.line((x + w - 6, y + 6, x + 6, y + h - 6), fill=20, width=5)
    # imza karalaması
    sx, sy = BOX_X + 40, boxes[CHOICE[0] + ":" + CHOICE[2][0]][1] + 150
    d.line([(sx + i * 25, sy + (25 if i % 2 else -15)) for i in range(12)], fill=20, width=4)
    return np.array(page)


def photograph(image, seed):
    # telefonla çekilmiş gibi: perspektif, küçültme, gölge, gürültü, bulanıklık
    rng = np.random.default_rng(seed)
    out_w, out_h = 900, 1000
    src = np.float32([[0, 0], [WIDTH, 0], [WIDTH, HEIGHT], [0, HEIGHT]])
    dst = np.float32([[60, 50], [out_w - 70, 30], [out_w - 40, out_h - 60], [40, out_h - 40]])
    dst += rng.uniform(-25, 25, dst.shape).astype(np.float32)
    matrix = cv2.getPerspectiveTransform(src, dst)
    photo = cv2.warpPerspective(image.astype(np.float32) * 0.6 + 80, matrix, (out_w, out_h),
                                borderValue=60)
    shadow = np.linspace(1.0, rng.uniform(0.55, 0.75), out_w, dtype=np.float32)[None, :]
    photo = cv2.GaussianBlur(photo * shadow, (3, 3), 0) + rng.normal(0, 8, photo.shape)
    return np.clip(photo, 0, 255).astype(np.uint8)


for i, person in enumerate(PEOPLE, start=1):
    cv2.imwrite(str(OUTPUT_DIR / f"form_{i}.jpg"), photograph(fill(person), seed=i),
                [cv2.IMWRITE_JPEG_QUALITY, 80])

with open(OUTPUT_DIR / "form_dogru.csv", "w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["dosya"] + list(PEOPLE[0]))
    writer.writeheader()
    for i, person in enumerate(PEOPLE, start=1):
        writer.writerow({"dosya": f"form_{i}.jpg", **person})

logger.info("yazıldı: %s", OUTPUT_DIR)
