"""
OCR öncesi görüntü temizleme: büyütme, gölge silme, gürültü azaltma, eğim düzeltme, ikili hale getirme
Her adımdan sonra OCR doğruluğunu ölçüp hangi adımın ne kazandırdığını gösterir.

Çalıştırma (proje kökünden):
    python 17_ocr_temizleme/ocr_temizleme.py
    python 17_ocr_temizleme/ocr_temizleme.py --image=data/ocr/kendi_fotom.jpg
"""
import logging
import os
import shutil
import sys
from difflib import SequenceMatcher
from pathlib import Path

import cv2
import numpy as np
import pytesseract

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data" / "ocr"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

IMAGE_PATH = next((ROOT_DIR / a.split("=", 1)[1] for a in sys.argv if a.startswith("--image=")),
                  DATA_DIR / "belge_foto.jpg")
TRUTH_PATH = DATA_DIR / "belge_metin.txt"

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


def upscale(gray, target_height=2000):
    # tesseract küçük harfte zorlanıyor, sayfayı ~2000 px yüksekliğe getiriyoruz
    scale = max(target_height / gray.shape[0], 1.0)
    return cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)


def remove_shadow(gray):
    # yazıyı silip sadece zemini (ışık + gölge) tahmin et, sonra zemine böl
    background = cv2.dilate(gray, np.ones((7, 7), np.uint8))
    background = cv2.medianBlur(background, 21)
    flat = cv2.divide(gray, background, scale=255)
    return cv2.normalize(flat, None, 0, 255, cv2.NORM_MINMAX)


def denoise(gray):
    return cv2.fastNlMeansDenoising(gray, None, h=15, templateWindowSize=7, searchWindowSize=21)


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


def deskew(gray):
    angle = find_skew(gray)
    center = (gray.shape[1] / 2, gray.shape[0] / 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(gray, matrix, (gray.shape[1], gray.shape[0]),
                             flags=cv2.INTER_CUBIC, borderValue=255)
    return rotated, angle


def binarize_otsu(gray):
    return cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]


def binarize_adaptive(gray):
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15)


def accuracy(truth, text):
    clean = lambda s: "\n".join(line.strip() for line in s.splitlines() if line.strip())
    return SequenceMatcher(None, clean(truth), clean(text), autojunk=False).ratio()


def ocr(image):
    return pytesseract.image_to_string(image, lang="tur", config="--psm 4")


image = cv2.imread(str(IMAGE_PATH))
if image is None:
    logger.error("görüntü okunamadı: %s", IMAGE_PATH)
    sys.exit(1)
# doğru metni sadece örnek belge için biliyoruz
SAMPLE_IMAGES = ("belge_foto.jpg", "belge_temiz.png")
truth = TRUTH_PATH.read_text(encoding="utf-8") if IMAGE_PATH.name in SAMPLE_IMAGES else None


def report(name, img):
    cv2.imwrite(str(OUTPUT_DIR / f"{name}.png"), img)
    text = ocr(img)
    if truth is None:
        logger.info("%-22s %d karakter okundu", name, len(text.strip()))
    else:
        logger.info("%-22s doğruluk: %.3f", name, accuracy(truth, text))
    return text


gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
report("0_ham", gray)

gray = upscale(gray)
report("1_buyutme", gray)

gray = remove_shadow(gray)
report("2_golge_silme", gray)

gray = denoise(gray)
report("3_gurultu", gray)

gray, angle = deskew(gray)
logger.info("bulunan eğim: %.2f derece", angle)
report("4_egim", gray)

report("5a_otsu", binarize_otsu(gray))
text = report("5b_adaptif", binarize_adaptive(gray))

(OUTPUT_DIR / "son_metin.txt").write_text(text, encoding="utf-8")
logger.info("ara görüntüler ve metin: %s", OUTPUT_DIR)
