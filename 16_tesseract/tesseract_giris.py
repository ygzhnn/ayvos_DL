import logging
import os
import shutil
import sys
from difflib import SequenceMatcher
from pathlib import Path

import cv2
import pytesseract

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data" / "ocr"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

IMAGES = ["belge_temiz.png", "belge_foto.jpg"]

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


def clean_lines(text):
    return [line.strip() for line in text.splitlines() if line.strip()]


def accuracy(truth, text):
    return SequenceMatcher(None, "\n".join(clean_lines(truth)), "\n".join(clean_lines(text)),
                           autojunk=False).ratio()


logger.info("tesseract sürümü: %s, diller: %s",
            pytesseract.get_tesseract_version(), pytesseract.get_languages())

truth = (DATA_DIR / "belge_metin.txt").read_text(encoding="utf-8")

for name in IMAGES:
    image = cv2.imread(str(DATA_DIR / name))
    if image is None:
        logger.error("görüntü okunamadı: %s (önce ornek_belge.py çalıştır)", name)
        sys.exit(1)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # belge Türkçe, o yüzden tur modeli
    text = pytesseract.image_to_string(rgb, lang="tur")
    (OUTPUT_DIR / f"{Path(name).stem}.txt").write_text(text, encoding="utf-8")

    logger.info("%-16s doğruluk: %.3f", name, accuracy(truth, text))
    wrong = [line for line in clean_lines(text) if line not in clean_lines(truth)]
    for line in wrong:
        logger.info("    hatalı satır: %s", line)

logger.info("okunan metinler: %s", OUTPUT_DIR)
