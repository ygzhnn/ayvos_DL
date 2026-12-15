"""
OCR ile alan bazlı veri çıkarımı: okunan metinden isim, TC kimlik no, tarihler ve e-postayı çeker,
her alanın geçerli olup olmadığını kontrol eder, sonucu JSON olarak kaydeder.

Çalıştırma (proje kökünden, önce 16 ve 20 çalıştırılmış olmalı):
    python 22_ocr_alan/ocr_alan.py
"""

import json
import logging
import re
import sys
from datetime import datetime
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# biri temizlenmiş (29), biri ham bozuk fotoğraf (24): eksik ve hatalı alan nasıl görünür, görelim
INPUTS = [
    "20_ocr_regex/outputs/18_belge_okuma_belge_temiz.txt",
    "16_tesseract/outputs/belge_foto.txt",
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(OUTPUT_DIR / "calisma.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)

# alan adı → desen: etiketi bul, aynı satırda arkasından geleni al
FIELDS = {
    "ad_soyad": r"Ad Soyad:[ \t]*(.+)",
    "tc": r"TC Kimlik No:[ \t]*(\S+)",
    "dogum_tarihi": r"Doğum Tarihi:[ \t]*(\S+)",
    "basvuru_tarihi": r"Başvuru Tarihi:[ \t]*(\S+)",
    "e_posta": r"E-posta:[ \t]*(\S+)",
}


def extract_field(text, pattern):
    match = re.search(pattern, text)
    if match is None:
        return None     # etiket yok ya da arkasında değer yok
    return match.group(1).strip()

def valid_name(value):
    # en az iki kelime, sadece harf: "Ayşe Yılmaz"
    return re.fullmatch(r"[^\W\d_]+( [^\W\d_]+)+", value) is not None


def valid_date(value):
    # biçim gg.aa.yyyy olmalı ve takvimde gerçekten var olmalı
    try:
        datetime.strptime(value, "%d.%m.%Y")
        return True
    except ValueError:
        return False


def valid_email(value):
    # isim@alan.uzantı
    return re.fullmatch(r"[\w.]+@[\w-]+\.[a-z]{2,}", value) is not None

def valid_tc(value):
    # 11 hane, ilk hane 0 olamaz
    if re.fullmatch(r"[1-9]\d{10}", value) is None:
        return False
    d = [int(c) for c in value]

    # 10. hane: (tek sıradakilerin toplamı × 7 − çift sıradakilerin toplamı) mod 10
    odd = d[0] + d[2] + d[4] + d[6] + d[8]
    even = d[1] + d[3] + d[5] + d[7]
    if (odd * 7 - even) % 10 != d[9]:
        return False

    # 11. hane: ilk 10 hanenin toplamı mod 10
    return sum(d[:10]) % 10 == d[10]

# her alan hangi fonksiyonla doğrulanacak
VALIDATORS = {
    "ad_soyad": valid_name,
    "tc": valid_tc,
    "dogum_tarihi": valid_date,
    "basvuru_tarihi": valid_date,
    "e_posta": valid_email,
}

for name in INPUTS:
    path = ROOT_DIR / name
    if not path.exists():
        logger.error("bulunamadı: %s (önce o görevin kodunu çalıştır)", name)
        sys.exit(1)
    text = path.read_text(encoding="utf-8")

    result = {}
    for field, pattern in FIELDS.items():
        value = extract_field(text, pattern)
        if value is None:
            status = "eksik"
            logger.warning("%s: %s bulunamadı", path.name, field)
        elif VALIDATORS[field](value):
            status = "gecerli"
        else:
            status = "gecersiz"
            logger.warning("%s: %s geçersiz: %s", path.name, field, value)
        result[field] = {"deger": value, "durum": status}

    out_path = OUTPUT_DIR / f"{path.parent.parent.name}_{path.stem}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    valid_count = sum(1 for r in result.values() if r["durum"] == "gecerli")
    logger.info("%s: %d / %d alan geçerli → %s", name, valid_count, len(result), out_path.name)