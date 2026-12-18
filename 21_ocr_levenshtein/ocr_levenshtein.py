"""
OCR post-processing: yanlış okunan kelimeleri Levenshtein uzaklığıyla sözlükteki en yakın kelimeye düzeltir.
İngilizce modelle okunan Türkçe belge (ş → s, ğ → g) ve bozuk fotoğraftaki harf hataları üzerinde denenir.

Çalıştırma (proje kökünden):
    python 21_ocr_levenshtein/ocr_levenshtein.py
"""

import logging
import os
import re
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

# (resim, dil): temiz belgeyi bilerek İngilizce modelle okuyoruz, Türkçe harfler bozulsun
INPUTS = [
    ("belge_temiz.png", "eng"),
    ("belge_foto.jpg", "tur"),
]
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

# OCR'ın sık karıştırdığı harf çiftleri (büyük harfleri de)
OCR_CONFUSIONS = {
    ("s", "ş"), ("g", "ğ"), ("i", "ı"), ("o", "ö"), ("u", "ü"), ("c", "ç"),
    ("S", "Ş"), ("G", "Ğ"), ("I", "İ"), ("O", "Ö"), ("U", "Ü"), ("C", "Ç"),
    ("0", "O"), ("1", "l"),
}

def sub_cost(x, y):
    if x == y:
        return 0
    if (x, y) in OCR_CONFUSIONS or (y, x) in OCR_CONFUSIONS:
        return 0.3       # OCR'ın sık hatası: ucuz
    return 1

def levenshtein(a, b):
    # dp[i][j]: a'nın ilk i harfini b'nin ilk j harfine çevirmek için gereken en az işlem
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        dp[i][0] = i    # i harfi silmek
    for j in range(len(b) + 1):
        dp[0][j] = j    # j harf eklemek

    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            cost = sub_cost(a[i - 1], b[j - 1])
            dp[i][j] = min(dp[i - 1][j] + 1,         # silme
                           dp[i][j - 1] + 1,         # ekleme
                           dp[i - 1][j - 1] + cost)  # değiştirme (aynıysa 0, OCR karışıklığıysa 0.3)
    return dp[len(a)][len(b)]

truth = TRUTH_PATH.read_text(encoding="utf-8")
# sözlük: doğru metindeki kelimeler (gerçekte genel ya da alana özel bir kelime listesi olur)
VOCAB = sorted(set(re.findall(r"[^\W\d_]+", truth)))

def correct_word(word):
    if word in VOCAB:
        return word

    # sözlükte en yakın kelimeyi bul
    best = min(VOCAB, key=lambda v: levenshtein(word, v))
    distance = levenshtein(word, best)

    # izin verilen en fazla hata: her 4 harf için 1 (en az 1)
    if distance <= max(1, len(word) // 4):
        return best
    return word

def correct_line(line):
    # satırdaki her harf dizisini düzelt; rakamlara ve noktalamaya dokunma
    return re.sub(r"[^\W\d_]+", lambda m: correct_word(m.group()), line)


def clean_lines(text):
    return [line.strip() for line in text.splitlines() if line.strip()]


def accuracy(truth, text):
    return SequenceMatcher(None, "\n".join(clean_lines(truth)), "\n".join(clean_lines(text)),
                           autojunk=False).ratio()

for image_name, lang in INPUTS:
    image = cv2.imread(str(DATA_DIR / image_name))
    if image is None:
        logger.error("görüntü okunamadı: %s", image_name)
        sys.exit(1)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    text = pytesseract.image_to_string(rgb, lang=lang)
    corrected = "\n".join(correct_line(line) for line in text.splitlines())

    out_path = OUTPUT_DIR / f"{Path(image_name).stem}_{lang}.txt"
    out_path.write_text(corrected + "\n", encoding="utf-8")

    logger.info("%s (%s): doğruluk %.3f → %.3f",
                image_name, lang, accuracy(truth, text), accuracy(truth, corrected))
    for before, after in zip(text.splitlines(), corrected.splitlines()):
        if before != after:
            logger.info("    %s  →  %s", before, after)

logger.info("düzeltilmiş metinler: %s", OUTPUT_DIR)