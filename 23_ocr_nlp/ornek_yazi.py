"""
Görev 32 için örnek resmi yazı üretir: etiket yok, kurum adları ve adresler serbest metnin içinde

Çalıştırma (proje kökünden):
    python 23_ocr_nlp/ornek_yazi.py

Çıktılar (data/ocr/):
    yazi_temiz.png   düz, beyaz zemin, siyah yazı
    yazi_foto.jpg    eğik, gölgeli, gürültülü, bulanık
    yazi_metin.txt   yazıdaki doğru metin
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
    "T.C.",
    "KADIKÖY KAYMAKAMLIĞI",
    "İlçe Milli Eğitim Müdürlüğü",
    "",
    "Sayı: 2026/4512                                   Tarih: 03.12.2026",
    "Konu: Staj Başvurusu",
    "",
    "Marmara Üniversitesi Bilgisayar Mühendisliği öğrencisi Ayşe",
    "Yılmaz, 05.01.2027 tarihinde Örnek Yazılım A.Ş. bünyesinde",
    "zorunlu stajına başlayacaktır. Şirketin adresi Barbaros",
    "Bulvarı No: 145 Beşiktaş / İstanbul olarak bildirilmiştir.",
    "Öğrencinin ikamet adresi Çiçek Sokak No: 7 Üsküdar / İstanbul",
    "olup sağlık işlemleri Kadıköy Devlet Hastanesi tarafından",
    "yürütülecektir. Staj sigortası Sosyal Güvenlik Kurumu",
    "üzerinden yapılacaktır.",
    "",
    "Bilgilerinize rica ederim.",
    "",
    "Mehmet Demir",
    "Şube Müdürü",
]

WIDTH, HEIGHT = 1240, 1400
font_title = ImageFont.truetype("arialbd.ttf", 36)
font = ImageFont.truetype("arial.ttf", 30)

page = Image.new("L", (WIDTH, HEIGHT), 255)
draw = ImageDraw.Draw(page)
y = 80
for i, line in enumerate(LINES):
    draw.text((90, y), line, font=font_title if i < 3 else font, fill=0)
    y += 52

clean = np.array(page)
cv2.imwrite(str(OUTPUT_DIR / "yazi_temiz.png"), clean)

# telefon fotoğrafı taklidi (ornek_belge.py ile aynı bozma)
rng = np.random.default_rng(0)
photo = clean.astype(np.float32) * 0.55 + 90
rotation = cv2.getRotationMatrix2D((WIDTH / 2, HEIGHT / 2), 3, 1.0)
photo = cv2.warpAffine(photo, rotation, (WIDTH, HEIGHT), borderValue=200)
photo = photo * np.linspace(1.0, 0.5, WIDTH, dtype=np.float32)[None, :]
photo = cv2.GaussianBlur(photo, (3, 3), 0)
photo += rng.normal(0, 10, photo.shape)
photo = np.clip(photo, 0, 255).astype(np.uint8)
photo = cv2.resize(photo, (WIDTH * 3 // 5, HEIGHT * 3 // 5), interpolation=cv2.INTER_AREA)
cv2.imwrite(str(OUTPUT_DIR / "yazi_foto.jpg"), photo, [cv2.IMWRITE_JPEG_QUALITY, 75])

(OUTPUT_DIR / "yazi_metin.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")
logger.info("yazıldı: %s", OUTPUT_DIR)
