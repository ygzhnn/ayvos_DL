"""
OCR ile belge okuma uygulaması: fotoğraf / tarama -> temizleme -> OCR -> TXT + JSON
Güveni düşük satırları uyarı olarak loglar.

Çalıştırma (proje kökünden):
    python 18_belge_okuma/belge_oku.py                         (resim verilmezse data/ocr okunur)
    python 18_belge_okuma/belge_oku.py data/ocr/belge_foto.jpg
    python 18_belge_okuma/belge_oku.py data/ocr                (klasördeki bütün resimler)
    python 18_belge_okuma/belge_oku.py belge.jpg --lang=eng --no-clean
"""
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
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
LOW_CONF = 60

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


# --- temizleme (17_ocr_temizleme ile aynı adımlar) ---

def upscale(gray, target_height=2000):
    scale = max(target_height / gray.shape[0], 1.0)
    return cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)


def remove_shadow(gray):
    background = cv2.dilate(gray, np.ones((7, 7), np.uint8))
    background = cv2.medianBlur(background, 21)
    flat = cv2.divide(gray, background, scale=255)
    return cv2.normalize(flat, None, 0, 255, cv2.NORM_MINMAX)


def find_skew(gray, max_angle=10, step=0.25):
    small = cv2.resize(gray, (gray.shape[1] * 500 // gray.shape[0], 500))
    ink = 255 - cv2.adaptiveThreshold(small, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 15, 10)
    center = (ink.shape[1] / 2, ink.shape[0] / 2)
    best_angle, best_score = 0.0, -1.0
    for angle in np.arange(-max_angle, max_angle + step, step):
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(ink, matrix, (ink.shape[1], ink.shape[0]))
        score = np.var(rotated.sum(axis=1))
        if score > best_score:
            best_angle, best_score = angle, score
    return float(best_angle)


def preprocess(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = upscale(gray)
    gray = remove_shadow(gray)
    gray = cv2.fastNlMeansDenoising(gray, None, h=15, templateWindowSize=7, searchWindowSize=21)
    angle = find_skew(gray)
    center = (gray.shape[1] / 2, gray.shape[0] / 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    gray = cv2.warpAffine(gray, matrix, (gray.shape[1], gray.shape[0]),
                          flags=cv2.INTER_CUBIC, borderValue=255)
    binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    return binary, angle


# --- okuma ---

def read_lines(image, lang):
    # kelimeleri satırlarına göre topla: (blok, paragraf, satır) aynıysa aynı satır
    data = pytesseract.image_to_data(image, lang=lang, config="--psm 4",
                                     output_type=pytesseract.Output.DICT)
    lines = {}
    for i, word in enumerate(data["text"]):
        conf = float(data["conf"][i])
        if not word.strip() or conf < 0:
            continue
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        lines.setdefault(key, []).append((word, conf))

    result = []
    for key in sorted(lines):
        words = lines[key]
        result.append({
            "metin": " ".join(w for w, _ in words),
            "guven": round(sum(c for _, c in words) / len(words), 1),
        })
    return result


def read_document(path, lang, clean):
    image = cv2.imread(str(path))
    if image is None:
        logger.error("okunamadı: %s", path)
        return None

    angle = 0.0
    if clean:
        image, angle = preprocess(image)

    lines = read_lines(image, lang)
    if not lines:
        logger.warning("%s: hiç metin bulunamadı", path.name)

    mean_conf = sum(line["guven"] for line in lines) / len(lines) if lines else 0.0
    for line in lines:
        if line["guven"] < LOW_CONF:
            logger.warning("%s: düşük güven (%.0f): %s", path.name, line["guven"], line["metin"])

    return {
        "dosya": path.name,
        "dil": lang,
        "temizleme": clean,
        "egim_derece": angle,
        "ortalama_guven": round(mean_conf, 1),
        "satirlar": lines,
        "metin": "\n".join(line["metin"] for line in lines),
    }


def collect_images(args):
    paths = []
    for arg in args:
        path = Path(arg)
        if not path.is_absolute():
            path = ROOT_DIR / path
        if path.is_dir():
            paths += sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_TYPES)
        elif path.exists():
            paths.append(path)
        else:
            logger.error("bulunamadı: %s", path)
    return paths


lang = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--lang=")), "tur")
clean = "--no-clean" not in sys.argv
# resim verilmezse data/ocr klasörü okunur
args = [a for a in sys.argv[1:] if not a.startswith("--")] or ["data/ocr"]
paths = collect_images(args)

if not paths:
    logger.error("okunacak resim yok: %s", args)
    sys.exit(1)

for path in paths:
    result = read_document(path, lang, clean)
    if result is None:
        continue
    (OUTPUT_DIR / f"{path.stem}.txt").write_text(result["metin"] + "\n", encoding="utf-8")
    with open(OUTPUT_DIR / f"{path.stem}.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    logger.info("%s: %d satır, ortalama güven %.1f, eğim %.2f°",
                path.name, len(result["satirlar"]), result["ortalama_guven"], result["egim_derece"])

logger.info("%d belge okundu, çıktılar: %s", len(paths), OUTPUT_DIR)
