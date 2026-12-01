"""
YOLO ile insan tespiti (hazır eğitilmiş model)

Çalıştırma (proje kökünden):
    python 09_yolo_insan_tespiti/yolo_insan_tespiti.py
"""
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parent.parent
INPUT_PATH = ROOT_DIR / "data" / "test.jpg"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


# 1) Modeli yükle
model = YOLO("yolov8n.pt")
print(model.names)

# 2) Resimde tespit
results = model(str(INPUT_PATH))
print(type(results), len(results))


# 3) Sonuç nesnesini oku (kutu, sınıf, skor)
result = results[0]
print(result.orig_shape)
print(result.boxes.xyxy)
print(result.boxes.cls)
print(result.boxes.conf)
cv2.imwrite(str(OUTPUT_DIR / "tespit.jpg"), result.plot())

# her tespiti tek satırda yazdır: sınıf adı, skor, köşeler
for box in result.boxes:
    class_id = int(box.cls[0])
    score = float(box.conf[0])
    x1, y1, x2, y2 = box.xyxy[0].tolist()
    print(f"{model.names[class_id]} {score:.2f} [{x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f}]")


# 4) Sadece "person" sınıfı
bus_results = model("https://ultralytics.com/images/bus.jpg")
bus_result = bus_results[0]

for box in bus_result.boxes:
    class_id = int(box.cls[0])
    score = float(box.conf[0])
    print(f"{model.names[class_id]} {score:.2f}")

# sadece insanlar: sınıf 0 değilse bu turu atla
person_count = 0
for box in bus_result.boxes:
    class_id = int(box.cls[0])
    if class_id != 0:
        continue
    score = float(box.conf[0])
    person_count += 1
    print(f"insan {person_count}: {score:.2f}")
print(f"insan sayısı: {person_count}")

person_results = model("https://ultralytics.com/images/bus.jpg", classes=[0])
print(len(person_results[0].boxes))

for threshold in [0.1, 0.25, 0.5, 0.8]:
    r = model("https://ultralytics.com/images/bus.jpg", classes=[0], conf=threshold, verbose=False)
    print(threshold, len(r[0].boxes))

# 5) Video üzerinde tespit ve FPS
VIDEO_PATH = ROOT_DIR / "data" / "15082604_2560_1440_30fps.mp4"
cap = cv2.VideoCapture(str(VIDEO_PATH))

frame_count = 0
total_time = 0.0
max_people = 0

while True:
    ok, frame = cap.read()
    if not ok:
        break

    start = time.perf_counter()
    frame_result = model(frame, classes=[0], verbose=False)[0]
    total_time += time.perf_counter() - start

    frame_count += 1
    max_people = max(max_people, len(frame_result.boxes))

cap.release()
print(f"kare: {frame_count}, ortalama FPS: {frame_count / total_time:.1f}")
print(f"karedeki en çok insan: {max_people}")

VIDEO_PATH = ROOT_DIR / "data" / "15082604_2560_1440_30fps.mp4"
cap = cv2.VideoCapture(str(VIDEO_PATH))

frame_count = 0
total_time = 0.0

while True:
    ok, frame = cap.read()
    if not ok:
        break
    # buraya: süreyi başlat, model(frame, classes=[0], verbose=False), süreyi bitir
    # süreyi total_time'a ekle, frame_count'u artır

cap.release()
print(...)  # ortalama FPS = frame_count / total_time

# 6) Canlı göster ve sonucu kaydet (q ile çık)
SHOW = True

cap = cv2.VideoCapture(str(VIDEO_PATH))
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# boyut (genişlik, yükseklik) sırasıyla verilir
writer = cv2.VideoWriter(
    str(OUTPUT_DIR / "video_tespit.mp4"),
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height),
)

while True:
    ok, frame = cap.read()
    if not ok:
        break

    frame_result = model(frame, classes=[0], verbose=False)[0]
    drawn = frame_result.plot()
    cv2.putText(drawn, f"insan: {len(frame_result.boxes)}", (40, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 255, 0), 6)
    writer.write(drawn)

    if SHOW:
        # ekrana sığsın diye küçültüp göster
        cv2.imshow("yolo", cv2.resize(drawn, (1280, 720)))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
writer.release()
cv2.destroyAllWindows()
