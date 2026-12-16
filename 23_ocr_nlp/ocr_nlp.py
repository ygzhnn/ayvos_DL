"""
OCR + NLP ile anlam çıkarımı: etiketsiz bir resmi yazıda kurum adlarını ve adresleri bulur.

Çalıştırma (proje kökünden):
    python 23_ocr_nlp/ornek_yazi.py
    python 18_belge_okuma/belge_oku.py data/ocr/yazi_temiz.png data/ocr/yazi_foto.jpg
    python 23_ocr_nlp/ocr_nlp.py
"""
import json
import logging
import re
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# doğru metin: bulduklarımızı bununla karşılaştıracağız
TRUTH = "data/ocr/yazi_metin.txt"

# 26'nın okuduğu metinler (temiz tarama ve bozuk fotoğraf)
INPUTS = [
    "18_belge_okuma/outputs/yazi_temiz.txt",
    "18_belge_okuma/outputs/yazi_foto.txt",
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


def to_paragraphs(text):
    # satırları birleştir ("Barbaros" + "Bulvarı" iki satıra bölünmüş olabilir),
    # ama "Konu: ..." gibi etiketli satırı yanındakilere yapıştırma
    paragraphs, current = [], []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if re.match(r"[^\W\d_]+:", line):
            if current:
                paragraphs.append(" ".join(current))
                current = []
            paragraphs.append(line)
        else:
            current.append(line)
    if current:
        paragraphs.append(" ".join(current))
    return paragraphs


# büyük harfle başlayan kelime: "Marmara", "KADIKÖY"
CAP = r"[A-ZÇĞİÖŞÜ][^\W\d_]*"

# kurum adı bu kelimelerden biriyle biter
INSTITUTION_ENDS = [
    "Üniversitesi", "Kaymakamlığı", "Valiliği", "Belediyesi", "Müdürlüğü",
    "Bakanlığı", "Hastanesi", "Kurumu", "Lisesi", r"A\.Ş\.", r"Ltd\. Şti\.",
]

# büyük harfli kelimeler + bitiş kelimesi (bitiş kelimesinde büyük / küçük harf fark etmez)
INSTITUTION = rf"(?:{CAP} )+?(?i:{'|'.join(INSTITUTION_ENDS)})(?!\w)"


def find_institutions(paragraphs):
    return [m.group(0) for p in paragraphs for m in re.finditer(INSTITUTION, p)]


STREET_TYPES = ["Sokak", "Sokağı", r"Sk\.", "Caddesi", r"Cad\.", "Bulvarı", "Mahallesi", r"Mah\."]

# "Çiçek Sokak No: 7 Üsküdar / İstanbul" → ad + yol türü + kapı no + ilçe / il
ADDRESS = rf"(?:{CAP} )+?(?:{'|'.join(STREET_TYPES)}) No: ?\d+ ({CAP}) ?/ ?({CAP})"

# 81 il: adresin sonundaki kelime gerçekten il mi, kontrol için
CITIES = set("""Adana Adıyaman Afyonkarahisar Ağrı Aksaray Amasya Ankara Antalya Ardahan Artvin
Aydın Balıkesir Bartın Batman Bayburt Bilecik Bingöl Bitlis Bolu Burdur Bursa Çanakkale Çankırı
Çorum Denizli Diyarbakır Düzce Edirne Elazığ Erzincan Erzurum Eskişehir Gaziantep Giresun
Gümüşhane Hakkari Hatay Iğdır Isparta İstanbul İzmir Kahramanmaraş Karabük Karaman Kars Kastamonu
Kayseri Kırıkkale Kırklareli Kırşehir Kilis Kocaeli Konya Kütahya Malatya Manisa Mardin Mersin
Muğla Muş Nevşehir Niğde Ordu Osmaniye Rize Sakarya Samsun Siirt Sinop Sivas Şanlıurfa Şırnak
Tekirdağ Tokat Trabzon Tunceli Uşak Van Yalova Yozgat Zonguldak""".split())


def find_addresses(paragraphs):
    found = []
    for p in paragraphs:
        for m in re.finditer(ADDRESS, p):
            found.append({"adres": m.group(0), "ilce": m.group(1), "il": m.group(2),
                          "il_gecerli": m.group(2) in CITIES})
    return found


def extract(text):
    paragraphs = to_paragraphs(text)
    return {"kurumlar": find_institutions(paragraphs), "adresler": find_addresses(paragraphs)}


def entity_set(result):
    return set(result["kurumlar"]) | {a["adres"] for a in result["adresler"]}


truth_path = ROOT_DIR / TRUTH
if not truth_path.exists():
    logger.error("bulunamadı: %s (önce ornek_yazi.py çalıştır)", TRUTH)
    sys.exit(1)
expected = entity_set(extract(truth_path.read_text(encoding="utf-8")))
logger.info("doğru metinde %d varlık var", len(expected))

for name in INPUTS:
    path = ROOT_DIR / name
    if not path.exists():
        logger.error("bulunamadı: %s (önce belge_oku.py çalıştır)", name)
        sys.exit(1)
    result = extract(path.read_text(encoding="utf-8"))

    for a in result["adresler"]:
        if not a["il_gecerli"]:
            logger.warning("%s: il listede yok: %s", path.name, a["il"])
    found = entity_set(result)
    for e in sorted(expected - found):
        logger.warning("%s: kaçırıldı: %s", path.name, e)
    for e in sorted(found - expected):
        logger.warning("%s: fazladan: %s", path.name, e)

    out_path = OUTPUT_DIR / f"{path.stem}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    logger.info("%s: %d kurum, %d adres, %d / %d doğru → %s", path.name, len(result["kurumlar"]),
                len(result["adresler"]), len(expected & found), len(expected), out_path.name)
