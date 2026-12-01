"""
Kişi sayma: kare başına sayım + izleme (tracking) ile tekil kişi sayısı

Çalıştırma (proje kökünden):
    python 10_kisi_sayma/kisi_sayma.py
"""
from collections import Counter
from pathlib import Path

import cv2
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parent.parent
VIDEO_PATH = ROOT_DIR / "data" / "15082604_2560_1440_30fps.mp4"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

model = YOLO("yolov8n.pt")

SHOW = True

cap = cv2.VideoCapture(str(VIDEO_PATH))
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
writer = cv2.VideoWriter(
    str(OUTPUT_DIR / "kisi_sayma.mp4"),
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height),
)

MIN_FRAMES = 15    # bundan kısa süren ID'ler titreşim sayılır (0.5 sn)
id_frames = Counter()   # ID -> kaç karede göründü
counts = []        # her karedeki kutu sayısı

while True:
    ok, frame = cap.read()
    if not ok:
        break

    # 1) İzleme: her kişiye bir ID (persist: kareler arası hatırla)
    result = model.track(frame, persist=True, classes=[0], tracker="bytetrack.yaml", verbose=False)[0]

    # 2) Kare başına sayım (bbox sayısı)
    counts.append(len(result.boxes))

    # 3) Tekil kişi: ID başına görüldüğü kare sayısı
    if result.boxes.id is not None:
        id_frames.update(result.boxes.id.int().tolist())
    total_people = sum(1 for n in id_frames.values() if n >= MIN_FRAMES)

    # 4) Çiz ve kaydet
    drawn = result.plot()
    cv2.putText(drawn, f"simdi: {len(result.boxes)}  toplam kisi: {total_people}",
                (40, 100), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0, 255, 0), 6)
    writer.write(drawn)

    if SHOW:
        cv2.imshow("kisi sayma", cv2.resize(drawn, (1280, 720)))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
writer.release()
cv2.destroyAllWindows()

print(f"kare: {len(counts)}")
print(f"karedeki en çok kişi: {max(counts)}, ortalama: {sum(counts) / len(counts):.1f}")
print(f"tüm ID'ler: {len(id_frames)}")
print(f"en az {MIN_FRAMES} karede görünen tekil kişi: {total_people}")
