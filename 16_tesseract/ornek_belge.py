"""
OCR denemeleri için örnek belge üretir: temiz tarama + telefonla çekilmiş gibi bozuk hali

Çalıştırma (proje kökünden):
    python 16_tesseract/ornek_belge.py

Çıktılar (data/ocr/):
    belge_temiz.png   düz, beyaz zemin, siyah yazı
    belge_foto.jpg    eğik, gölgeli, gürültülü, bulanık
    belge_metin.txt   belgedeki doğru metin (OCR sonucunu bununla karşılaştırıyoruz)
"""
import logging
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT_DIR / "data" / "ocr"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

LINES = [
    "BAŞVURU FORMU",
    "",
    "Ad Soyad: Ayşe Yılmaz",
    "TC Kimlik No: 12345678901",
    "Doğum Tarihi: 14.03.1998",
    "Telefon: 0532 456 78 90",
    "E-posta: ayse.yilmaz@ornek.com",
    "Adres: Çiçek Sokak No: 7 Üsküdar / İstanbul",
    "",
    "Başvuru Tarihi: 09.12.2026",
    "Pozisyon: Görüntü İşleme Stajyeri",
    "",
    "Açıklama: Öğrenim süresince bilgisayarlı görü",
    "ve derin öğrenme üzerine çalıştım. Şirketinizde",
    "staj yapmak istiyorum.",
    "",
    "İmza: Ayşe Yılmaz",
]

WIDTH, HEIGHT = 1240, 1500
font_title = ImageFont.truetype("arialbd.ttf", 44)
font = ImageFont.truetype("arial.ttf", 32)

page = Image.new("L", (WIDTH, HEIGHT), 255)
draw = ImageDraw.Draw(page)
y = 90
for line in LINES:
    draw.text((100, y), line, font=font_title if line == LINES[0] else font, fill=0)
    y += 70 if line == LINES[0] else 55

clean = np.array(page)
cv2.imwrite(str(OUTPUT_DIR / "belge_temiz.png"), clean)

# telefon fotoğrafı taklidi: kontrast düşük, eğik, gölgeli, gürültülü, bulanık
rng = np.random.default_rng(0)
photo = clean.astype(np.float32) * 0.55 + 90

center = (WIDTH / 2, HEIGHT / 2)
rotation = cv2.getRotationMatrix2D(center, 4, 1.0)
photo = cv2.warpAffine(photo, rotation, (WIDTH, HEIGHT), borderValue=200)

shadow = np.linspace(1.0, 0.45, WIDTH, dtype=np.float32)[None, :]
photo = photo * shadow

photo = cv2.GaussianBlur(photo, (3, 3), 0)
photo += rng.normal(0, 12, photo.shape)
photo = np.clip(photo, 0, 255).astype(np.uint8)
photo = cv2.resize(photo, (WIDTH // 2, HEIGHT // 2), interpolation=cv2.INTER_AREA)

cv2.imwrite(str(OUTPUT_DIR / "belge_foto.jpg"), photo, [cv2.IMWRITE_JPEG_QUALITY, 70])
(OUTPUT_DIR / "belge_metin.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")

logger.info("yazıldı: %s", OUTPUT_DIR)
