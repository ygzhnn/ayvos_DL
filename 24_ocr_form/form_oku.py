"""
OCR ile form otomasyonu: fotoğrafı çekilmiş doldurulmuş formları boş şablona hizalar,
her kutuyu ayrı okur, onay kutularını kontrol eder, tüm formları tek bir CSV tablosuna yazar.

Çalıştırma (proje kökünden):
    python 24_ocr_form/ornek_form.py
    python 24_ocr_form/form_oku.py
"""
import csv
import json
import logging
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pytesseract

ROOT_DIR = Path(__file__).resolve().parent.parent
FORM_DIR = ROOT_DIR / "data" / "ocr" / "form"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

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


def align(photo, template):
    # görev 8'deki ORB: iki resimde ortak noktaları bul, fotoğrafı şablonun üstüne oturt
    orb = cv2.ORB_create(5000)
    kp_photo, des_photo = orb.detectAndCompute(photo, None)
    kp_tmpl, des_tmpl = orb.detectAndCompute(template, None)

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = sorted(matcher.match(des_photo, des_tmpl), key=lambda m: m.distance)
    matches = matches[:int(len(matches) * 0.3)]   # en iyi %30

    src = np.float32([kp_photo[m.queryIdx].pt for m in matches])
    dst = np.float32([kp_tmpl[m.trainIdx].pt for m in matches])
    homography, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)

    h, w = template.shape
    aligned = cv2.warpPerspective(photo, homography, (w, h))
    return aligned, int(mask.sum()), len(matches)


# alana göre dil ve izinli karakterler: tur modeli "@" işaretini okuyamıyor, eng okuyor
FIELD_CONFIG = {
    "tc": ("tur", "0123456789"),
    "dogum_tarihi": ("tur", "0123456789."),
    "e_posta": ("eng", None),
}
INK_DIFF = 35   # zeminden bu kadar koyu olan piksel mürekkep sayılır


def crop(image, box, margin=10):
    # kutunun çizgisi okunmasın diye kenarlardan biraz içeriden kes
    x, y, w, h = box
    return image[y + margin:y + h - margin, x + margin:x + w - margin]


def read_field(aligned, box, field):
    roi = crop(aligned, box)
    paper = np.median(roi)                 # kutunun çoğu boş kağıt: ortanca = zemin rengi
    roi = cv2.resize(roi, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    roi = cv2.GaussianBlur(roi, (5, 5), 0)
    roi = np.where(roi < paper - INK_DIFF, 0, 255).astype(np.uint8)

    lang, allowed = FIELD_CONFIG.get(field, ("tur", None))
    config = "--psm 7"                     # psm 7: resimde tek bir satır var
    if allowed:
        config += f" -c tessedit_char_whitelist={allowed}"
    return pytesseract.image_to_string(roi, lang=lang, config=config).strip()


def is_checked(aligned, box):
    roi = crop(aligned, box, margin=6)
    dark_ratio = (roi < np.median(roi) - INK_DIFF).mean()
    return dark_ratio > 0.10, dark_ratio


template = cv2.imread(str(FORM_DIR / "sablon.png"), cv2.IMREAD_GRAYSCALE)
if template is None:
    logger.error("şablon yok: %s (önce ornek_form.py çalıştır)", FORM_DIR)
    sys.exit(1)
boxes = json.loads((FORM_DIR / "sablon.json").read_text(encoding="utf-8"))
with open(FORM_DIR / "form_dogru.csv", encoding="utf-8") as f:
    truth = {row["dosya"]: row for row in csv.DictReader(f)}

rows = []
for path in sorted(FORM_DIR.glob("form_*.jpg")):
    photo = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    aligned, inliers, total = align(photo, template)
    cv2.imwrite(str(OUTPUT_DIR / f"{path.stem}_hizali.png"), aligned)
    logger.info("%s: %d / %d eşleşme hizalamaya uydu", path.name, inliers, total)

    row = {"dosya": path.name}
    choices = {}
    for key, box in boxes.items():
        if ":" in key:                       # "staj_turu:Zorunlu" gibi onay kutusu
            field, option = key.split(":")
            checked, ratio = is_checked(aligned, box)
            logger.info("    %s %s: koyu oran %.2f", field, option, ratio)
            if checked:
                choices.setdefault(field, []).append(option)
        else:
            row[key] = read_field(aligned, box, key)
    for field, selected in choices.items():
        if len(selected) > 1:
            logger.warning("    %s: birden fazla kutu işaretli: %s", field, selected)
        row[field] = ",".join(selected)
    rows.append(row)

    expected = truth.get(path.name, {})
    wrong = [k for k in row if k != "dosya" and row[k] != expected.get(k)]
    for k in wrong:
        logger.warning("    %s: okunan '%s', doğrusu '%s'", k, row.get(k), expected.get(k))
    logger.info("    %d / %d alan doğru", len(row) - 1 - len(wrong), len(row) - 1)

out_path = OUTPUT_DIR / "formlar.csv"
with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
logger.info("%d form tabloya yazıldı → %s", len(rows), out_path.name)
