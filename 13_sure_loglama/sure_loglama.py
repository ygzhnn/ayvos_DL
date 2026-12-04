"""
Pozisyon süresi ve loglama: her kişi hangi pozda ne kadar kaldı (CSV / JSON)

Fikir (özet):
    1) Her karede her kişiye bir etiket ver: oturuyor / ayakta / yuruyor ...
    2) Kişi başına "hangi etiketle kaç kare geçirdi" say.
    3) Kare sayısını fps'e bölüp saniyeye çevir, CSV ve JSON'a yaz.

Çalıştırma (proje kökünden):
    python 13_sure_loglama/sure_loglama.py
"""
import csv
import json
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parent.parent
VIDEO_PATH = ROOT_DIR / "data" / "15082604_2560_1440_30fps.mp4"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# Pose modeli: kutuyla birlikte 17 eklem noktası da verir.
# Duruşu eklemlerden (kalça, diz, ayak bileği) çıkaracağız.
model = YOLO("yolov8n-pose.pt")


# ---------------------------------------------------------------------------
# 1) Duruş etiketi (12_durus_tespiti'ndeki kuralların aynısı)
#    Burada tekrar yazdık çünkü her klasör kendi başına çalışan tek dosya.
# ---------------------------------------------------------------------------
def angle(a, b, c):
    """b noktasındaki açı (derece). Örn: a=kalça, b=diz, c=ayak bileği -> diz açısı.

    İki vektör çıkarıyoruz (b->a ve b->c), sonra nokta çarpımından kosinüs:
        cos(açı) = (v1 · v2) / (|v1| * |v2|)
    Bacak düzse ~180 derece, diz 90 derece bükülmüşse ~90 çıkar.
    """
    v1 = a - b
    v2 = c - b
    # +1e-6: iki nokta üst üste binerse sıfıra bölmesin
    cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
    # clip: kayan nokta hatası yüzünden cos 1.0000001 çıkarsa arccos patlar
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))


# COCO indeksleri: 11/12 sol-sağ kalça, 13/14 sol-sağ diz, 15/16 sol-sağ ayak bileği
LEGS = [(11, 13, 15), (12, 14, 16)]
MIN_CONF = 0.5       # bundan düşük güvenli nokta güvenilmez, kullanma
SIT_ANGLE = 130      # diz açısı bunun altındaysa oturuyor (düz bacak ~170-180)
WINDOW = 15          # yürüme için bakılacak pencere: 15 kare = 0.5 sn (30 fps'te)
WALK_RATIO = 0.12    # pencerede kalça, kutu boyunun %12'sinden fazla gittiyse yürüyor

# Her ID için son WINDOW karedeki kalça merkezini tutar.
# deque(maxlen=15): 16. nokta gelince en eskisini kendiliğinden atar.
history = defaultdict(lambda: deque(maxlen=WINDOW))


def knee_posture(points, conf):
    """Diz açısına göre: oturuyor / ayakta / belirsiz."""
    angles = []
    for hip, knee, ankle in LEGS:
        # Üç noktadan biri bile güvensizse o bacağı atla. Koordinata bakmak yerine
        # conf'a bakıyoruz çünkü görünmeyen noktaya model yine de bir koordinat yazar.
        if min(conf[hip], conf[knee], conf[ankle]) < MIN_CONF:
            continue
        angles.append(angle(points[hip], points[knee], points[ankle]))
    if not angles:
        return "belirsiz"   # hiç bacak görünmüyor (örn. masanın arkası, kadraj dışı)
    # İki bacak varsa ortalamasını al, tek bacak gürültüsünü azaltır
    return "oturuyor" if np.mean(angles) < SIT_ANGLE else "ayakta"


def is_walking(track_id, points, conf, box_height):
    """True / False. Geçmiş henüz dolmadıysa None (bilmiyoruz).

    Mantık: tek karede yürüyüp yürümediği anlaşılmaz, hareket gerekir.
    Son 15 karedeki kalça merkezinin yer değiştirmesine bakıyoruz.
    """
    # Kalçalar görünmüyorsa hareketi ölçemeyiz. Geçmişe de nokta eklemiyoruz,
    # yoksa saçma koordinatlar pencereyi bozar.
    if min(conf[11], conf[12]) < MIN_CONF:
        return False
    track = history[track_id]
    track.append((points[11] + points[12]) / 2)   # iki kalçanın ortası
    if len(track) < WINDOW:
        return None   # pencere dolmadı: ilk 14 karede karar verilemez
    # Yer değiştirme = en yeni nokta ile en eski nokta arası mesafe.
    # Kutu boyuna bölüyoruz (normalize): uzaktaki küçük kişi de, yakındaki büyük
    # kişi de aynı ölçüyle değerlendirilsin. Piksel olarak kıyaslarsak yakındakiler
    # hep "yürüyor" çıkar.
    return np.linalg.norm(track[-1] - track[0]) / box_height > WALK_RATIO


def get_label(track_id, box, points, conf):
    """İki kuralı birleştirir ve tek etiket döndürür."""
    label = knee_posture(points, conf)
    # is_walking HER karede çağrılmalı: geçmişi o dolduruyor. Oturan kişide de
    # çağırıyoruz ki kalkıp yürüdüğünde pencere hazır olsun.
    walking = is_walking(track_id, points, conf, box[3] - box[1])
    if label == "oturuyor":
        return label          # oturan kişi kalçası kıpırdasa da yürümüyordur
    if walking is None and label == "ayakta":
        # İlk 15 karede "ayakta" demek yanlış olurdu: yürüyor da olabilir.
        # Dürüst olmak için ayrı etiket veriyoruz, süreleri şişirmesin.
        return "bilinmiyor"
    if walking:
        return "yuruyor"
    return label              # ayakta ya da belirsiz


# ---------------------------------------------------------------------------
# 2) Videoyu oku, her kişi için pozda geçen kareleri say
# ---------------------------------------------------------------------------
cap = cv2.VideoCapture(str(VIDEO_PATH))
fps = cap.get(cv2.CAP_PROP_FPS)   # süre = kare sayısı / fps için lazım

# id -> poz -> kare sayısı. İç içe defaultdict: yeni ID/poz gelince 0'dan başlar.
frames_per_pose = defaultdict(lambda: defaultdict(int))
first_frame = {}   # ID ilk hangi karede göründü
last_frame = {}    # ID en son hangi karede göründü
frame_no = 0

while True:
    ok, frame = cap.read()
    if not ok:
        break   # video bitti

    # track: tespit + ID ataması. persist=True: önceki karenin ID'lerini hatırla,
    # yoksa her karede ID'ler sıfırlanır ve süre tutmak imkansız olur.
    result = model.track(frame, persist=True, tracker="bytetrack.yaml", verbose=False)[0]

    # Takip henüz kimseye ID vermediyse id None olur, o kareyi atla
    if result.boxes.id is not None:
        ids = result.boxes.id.int().tolist()
        boxes = result.boxes.xyxy.cpu().numpy()
        all_points = result.keypoints.xy.cpu().numpy()     # (kişi, 17, 2)
        all_conf = result.keypoints.conf.cpu().numpy()     # (kişi, 17)

        # Dört liste aynı sırada: i. eleman hep i. kişiye ait
        for track_id, box, points, conf in zip(ids, boxes, all_points, all_conf):
            label = get_label(track_id, box, points, conf)
            frames_per_pose[track_id][label] += 1          # o pozda 1 kare daha
            first_frame.setdefault(track_id, frame_no)     # sadece ilk seferde yazar
            last_frame[track_id] = frame_no                # her seferinde güncellenir

    frame_no += 1

cap.release()

# ---------------------------------------------------------------------------
# 3) CSV ve JSON'a yaz (kare sayısı / fps = saniye)
# ---------------------------------------------------------------------------
# Çok kısa görünen ID'ler genelde tracker titremesi ya da ID değişimi artığıdır.
# Gerçek kişi sayılmasın diye eleniyor (10_kisi_sayma'daki eşikle aynı).
MIN_FRAMES = 15
rows = []   # CSV için düz satırlar
log = {}    # JSON için kişi başına iç içe sözlük

for track_id in sorted(frames_per_pose):
    poses = frames_per_pose[track_id]
    total_frames = sum(poses.values())
    if total_frames < MIN_FRAMES:
        continue

    log[track_id] = {
        "ilk_gorulme_sn": round(first_frame[track_id] / fps, 2),
        "son_gorulme_sn": round(last_frame[track_id] / fps, 2),
        "toplam_sn": round(total_frames / fps, 2),
        "pozlar": {pose: round(n / fps, 2) for pose, n in poses.items()},
    }
    for pose, n in poses.items():
        rows.append([track_id, pose, n, round(n / fps, 2)])

# CSV: Excel'de açılır, her satır "kişi + poz + süre" (düz tablo)
# newline="": Windows'ta csv modülü yoksa araya boş satır ekler
with open(OUTPUT_DIR / "poz_sureleri.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["kisi_id", "poz", "kare", "sure_sn"])
    writer.writerows(rows)

# JSON: kişi başına tek kayıt, programlara vermek için daha uygun.
# ensure_ascii=False: Türkçe karakterler ü diye bozulmasın
with open(OUTPUT_DIR / "poz_sureleri.json", "w", encoding="utf-8") as f:
    json.dump(log, f, ensure_ascii=False, indent=2)

print(f"video: {frame_no} kare, {fps:.1f} fps, {frame_no / fps:.1f} sn")
print(f"loglanan kişi: {len(log)} (tüm ID: {len(frames_per_pose)})")
for track_id, info in list(log.items())[:5]:
    print(track_id, info["toplam_sn"], info["pozlar"])
