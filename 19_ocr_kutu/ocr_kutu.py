"""
OCR + bounding box: Tesseract'ın bulduğu her kelimenin kutusunu resmin üstüne çizer.
Kutu rengi güvene göre: yeşil emin, turuncu orta, kırmızı düşük.

Çalıştırma (proje kökünden):
    python 19_ocr_kutu/ocr_kutu.py
"""

import logging
import os
import shutil
import sys
from pathlib import Path

import cv2
import pytesseract

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data" / "ocr"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# kutuların net görünmesi için temiz belgeyle başlıyoruz
IMAGE_PATH = DATA_DIR / "belge_temiz.png"

pytesseract.pytesseract.tesseract_cmd = shutil.which("tesseract") or r"C:\Program Files\Tesseract-OCR\tesseract.exe"
os.environ["TESSDATA_PREFIX"] = str(ROOT_DIR / "tessdata")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(OUTPUT_DIR / "calisma.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)

image = cv2.imread(str(IMAGE_PATH))
if image is None:
    logger.error("görüntü okunamadı: %s", IMAGE_PATH)
    sys.exit(1)

rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
# her kelime için: metin, güven ve kutu (left, top, width, height)
data = pytesseract.image_to_data(rgb, lang="tur", output_type=pytesseract.Output.DICT)
logger.info("%d kayıt döndü", len(data["text"]))

def box_color(conf):
    # OpenCV renkleri (mavi, yeşil, kırmızı) sırasıyla ister
    if conf >= 80:
        return (0, 160, 0)      # yeşil: emin
    if conf >= 60:
        return (0, 140, 255)    # turuncu: orta
    return (0, 0, 255)          # kırmızı: düşük

drawn = image.copy()
word_count = 0
for i, word in enumerate(data["text"]):
    conf = float(data["conf"][i])
    # sayfa / blok / satır kayıtlarını atla, sadece kelimeler kalsın
    if not word.strip() or conf < 0:
        continue

    x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
    color = box_color(conf)
    cv2.rectangle(drawn, (x, y), (x + w, y + h), color, 2)
    # kutunun üstüne güven puanını yaz
    cv2.putText(drawn, str(int(conf)), (x, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    word_count += 1

    if conf < 60:
        logger.warning("düşük güven (%.0f): %s", conf, word)

out_path = OUTPUT_DIR / f"{IMAGE_PATH.stem}_kutular.png"
cv2.imwrite(str(out_path), drawn)
logger.info("%d kelime kutulandı, çıktı: %s", word_count, out_path)
