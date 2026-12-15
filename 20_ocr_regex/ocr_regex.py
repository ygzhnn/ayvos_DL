"""
OCR sonuçlarını regex ile temizleme: fazla boşluk, boş satır, bozuk tarih ve e-postadaki @ hataları.
Önceki görevlerin OCR çıktılarını okur, temizler, doğruluğun ne kadar arttığını gösterir.

Çalıştırma (proje kökünden, önce 16, 17 ve 18 çalıştırılmış olmalı):
    python 20_ocr_regex/ocr_regex.py
"""
import logging
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# önceki görevlerin OCR çıktıları: her birinde farklı hatalar var
INPUTS = [
    "16_tesseract/outputs/belge_temiz.txt",
    "17_ocr_temizleme/outputs/son_metin.txt",
    "18_belge_okuma/outputs/belge_temiz.txt",
]
TRUTH_PATH = ROOT_DIR / "data" / "ocr" / "belge_metin.txt"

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
    # karakter düzeyinde benzerlik, 1.0 = birebir aynı
    return SequenceMatcher(None, "\n".join(clean_lines(truth)), "\n".join(clean_lines(text)),
                           autojunk=False).ratio()

def fix_spaces(line):
    # birden fazla boşluk / tab → tek boşluk, baştaki ve sondaki boşluklar silinir
    line = re.sub(r"\s+", " ", line).strip()
    # noktalama işaretinden önceki boşluğu sil: "ayse .yilmaz" → "ayse.yilmaz"
    line = re.sub(r"\s+([.,:;])", r"\1", line)
    return line

def fix_dates(line):
    # gün, ay, yıl arasındaki ayıracı noktaya çevir: "14.03,1998" ya da "14 03 1998" → "14.03.1998"
    return re.sub(r"\b(\d{2})[.,\s](\d{2})[.,\s](\d{4})\b", r"\1.\2.\3", line)

# Tesseract'ın @ yerine okuduğu şeyler (kendi çıktılarımızda gördüklerimiz)
AT_MISREADS = r"\(Gd|\(dD|\(D|GD|©"

def fix_email(line):
    # sadece e-posta satırında uygula: başka satırdaki "GD" gibi harfler bozulmasın
    if line.startswith("E-posta:"):
        line = re.sub(AT_MISREADS, "@", line)
    return line

def clean_text(text):
    lines = []
    for line in text.splitlines():
        # kurallar sırayla: önce boşluk, sonra tarih, sonra e-posta
        line = fix_email(fix_dates(fix_spaces(line)))
        if line:
            lines.append(line)
    return "\n".join(lines)


truth = TRUTH_PATH.read_text(encoding="utf-8")

for name in INPUTS:
    path = ROOT_DIR / name
    if not path.exists():
        logger.error("bulunamadı: %s (önce o görevin kodunu çalıştır)", name)
        sys.exit(1)
    raw = path.read_text(encoding="utf-8")
    cleaned = clean_text(raw)

    # 16 ve 18'de dosya adı aynı (belge_temiz.txt): başına klasör adını ekle
    out_path = OUTPUT_DIR / f"{path.parent.parent.name}_{path.name}"
    out_path.write_text(cleaned + "\n", encoding="utf-8")

    logger.info("%s: doğruluk %.3f → %.3f", name, accuracy(truth, raw), accuracy(truth, cleaned))
    for before, after in zip(clean_lines(raw), cleaned.splitlines()):
        if before != after:
            logger.info("    %s  →  %s", before, after)

logger.info("temizlenmiş metinler: %s", OUTPUT_DIR)

