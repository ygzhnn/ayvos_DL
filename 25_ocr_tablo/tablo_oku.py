"""
OCR + tablo tanıma: resimdeki tablonun çizgilerini bulur, hücreleri çıkarır,
her hücreyi ayrı OCR ile okur ve tabloyu CSV olarak kaydeder.

Çalıştırma (proje kökünden):
    python 25_ocr_tablo/ornek_tablo.py
    python 25_ocr_tablo/tablo_oku.py
"""
import csv
import logging
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pytesseract

ROOT_DIR = Path(__file__).resolve().parent.parent
TABLE_DIR = ROOT_DIR / "data" / "ocr" / "tablo"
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


def find_lines(gray):
    # yazı ve çizgiler beyaz, zemin siyah olsun
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                   cv2.THRESH_BINARY_INV, 15, 10)
    h, w = gray.shape
    # açma (erode + dilate): uzun yatay çubuğa sığmayan her şey (harfler) silinir
    horizontal = cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (w // 30, 1)))
    vertical = cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, h // 20)))
    grid = cv2.bitwise_or(horizontal, vertical)
    # hafif eğiklikte çizgiler kesik kalabilir: biraz kalınlaştırıp birleştir
    return cv2.dilate(grid, np.ones((3, 3), np.uint8))


def find_cells(grid, min_size=20):
    # çizgilerin arasında kalan kapalı alanlar hücredir
    contours, _ = cv2.findContours(255 - grid, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    h, w = grid.shape
    cells = []
    for contour in contours:
        x, y, cw, ch = cv2.boundingRect(contour)
        if min_size < cw < w * 0.9 and min_size < ch < h * 0.5:
            cells.append((x, y, cw, ch))
    return cells


def group_rows(cells):
    # üst kenarı birbirine yakın hücreler aynı satırda
    cells = sorted(cells, key=lambda c: c[1])
    median_h = np.median([c[3] for c in cells])
    rows = []
    for cell in cells:
        if rows and abs(cell[1] - rows[-1][0][1]) < median_h / 2:
            rows[-1].append(cell)
        else:
            rows.append([cell])
    return [sorted(row, key=lambda c: c[0]) for row in rows]


def read_cell(gray, cell, margin=6):
    x, y, w, h = cell
    roi = gray[y + margin:y + h - margin, x + margin:x + w - margin]
    roi = cv2.resize(roi, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    _, roi = cv2.threshold(cv2.GaussianBlur(roi, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return pytesseract.image_to_string(roi, lang="tur", config="--psm 7").strip()


image = cv2.imread(str(TABLE_DIR / "tablo.png"))
if image is None:
    logger.error("tablo yok: %s (önce ornek_tablo.py çalıştır)", TABLE_DIR)
    sys.exit(1)
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

grid = find_lines(gray)
cv2.imwrite(str(OUTPUT_DIR / "tablo_cizgiler.png"), grid)
rows = group_rows(find_cells(grid))
logger.info("%d satır, satır başına hücre: %s", len(rows), [len(r) for r in rows])

table = [[read_cell(gray, cell) for cell in row] for row in rows]

# bulunan hücreleri çiz: kontrol için
for row in rows:
    for x, y, w, h in row:
        cv2.rectangle(image, (x, y), (x + w, y + h), (0, 160, 0), 2)
cv2.imwrite(str(OUTPUT_DIR / "tablo_hucreler.png"), image)

with open(TABLE_DIR / "tablo_dogru.csv", encoding="utf-8") as f:
    truth = list(csv.reader(f))
total = sum(len(r) for r in truth)
correct = 0
for r, row in enumerate(truth):
    for c, value in enumerate(row):
        read = table[r][c] if r < len(table) and c < len(table[r]) else None
        if read == value:
            correct += 1
        else:
            logger.warning("hücre (%d, %d): okunan '%s', doğrusu '%s'", r, c, read, value)
logger.info("%d / %d hücre doğru", correct, total)

out_path = OUTPUT_DIR / "tablo.csv"
with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
    csv.writer(f).writerows(table)
logger.info("tablo yazıldı → %s", out_path.name)
