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


model = YOLO("yolov8n.pt")
print(model.names)

results = model(str(INPUT_PATH))
print(type(results), len(results))


result = results[0]
print(result.orig_shape)
print(result.boxes.xyxy)
print(result.boxes.cls)
print(result.boxes.conf)
cv2.imwrite(str(OUTPUT_DIR / "tespit.jpg"), result.plot())

for box in result.boxes:
    class_id = int(box.cls[0])
    score = float(box.conf[0])
    x1, y1, x2, y2 = box.xyxy[0].tolist()
    print(f"{model.names[class_id]} {score:.2f} [{x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f}]")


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

SHOW = True

cap = cv2.VideoCapture(str(VIDEO_PATH))
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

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
        cv2.imshow("yolo", cv2.resize(drawn, (1280, 720)))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
writer.release()
cv2.destroyAllWindows()
