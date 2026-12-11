"""
Pose ile duruş tespiti: oturma / ayakta / yürüme

Çalıştırma (proje kökünden):
    python 12_durus_tespiti/durus_tespiti.py
    python 12_durus_tespiti/durus_tespiti.py --limb=6 --radius=8
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO
from collections import Counter, defaultdict, deque

ROOT_DIR = Path(__file__).resolve().parent.parent
VIDEO_PATH = ROOT_DIR / "data" / "15082604_2560_1440_30fps.mp4"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# iskelet çizimi: çubuk kalınlığı ve nokta yarıçapı (piksel)
# ultralytics çubuğu line_width / 2 kalınlıkta çiziyor, plot() içinde 2 ile çarpıyoruz
LIMB_WIDTH = next((int(a.split("=")[1]) for a in sys.argv if a.startswith("--limb=")), 3)
KPT_RADIUS = next((int(a.split("=")[1]) for a in sys.argv if a.startswith("--radius=")), 5)

model = YOLO("yolov8n-pose.pt")

def angle(a, b, c):
    v1 = a - b
    v2 = c - b
    cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))

LEGS = [(11, 13, 15), (12, 14, 16)]
MIN_CONF = 0.5
SIT_ANGLE = 130


def knee_posture(points, conf):
    angles = []
    for hip, knee, ankle in LEGS:
        if min(conf[hip], conf[knee], conf[ankle]) < MIN_CONF:
            continue
        angles.append(angle(points[hip], points[knee], points[ankle]))
    if not angles:
        return "belirsiz"
    return "oturuyor" if np.mean(angles) < SIT_ANGLE else "ayakta"

WINDOW = 15
WALK_RATIO = 0.12
history = defaultdict(lambda: deque(maxlen=WINDOW))


def is_walking(track_id, points, conf, box_height):
    if min(conf[11], conf[12]) < MIN_CONF:
        return False
    track = history[track_id]
    track.append((points[11] + points[12]) / 2)
    if len(track) < WINDOW:
        return False
    return np.linalg.norm(track[-1] - track[0]) / box_height > WALK_RATIO

SHOW = True
cap = cv2.VideoCapture(str(VIDEO_PATH))
fps = cap.get(cv2.CAP_PROP_FPS)
size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
writer = cv2.VideoWriter(str(OUTPUT_DIR / "durus.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
stats = Counter()

while True:
    ok, frame = cap.read()
    if not ok:
        break

    result = model.track(frame, persist=True, tracker="bytetrack.yaml", verbose=False)[0]
    drawn = result.plot(boxes=False, line_width=LIMB_WIDTH * 2, kpt_radius=KPT_RADIUS)

    if result.boxes.id is not None:
        ids = result.boxes.id.int().tolist()
        boxes = result.boxes.xyxy.cpu().numpy()
        all_points = result.keypoints.xy.cpu().numpy()
        all_conf = result.keypoints.conf.cpu().numpy()

        for track_id, box, points, conf in zip(ids, boxes, all_points, all_conf):
            x1, y1, x2, y2 = box.astype(int)
            label = knee_posture(points, conf)
            if is_walking(track_id, points, conf, y2 - y1) and label != "oturuyor":
                label = "yuruyor"
            stats[label] += 1
            cv2.rectangle(drawn, (x1, y1), (x2, y2), (0, 255, 0), 3)
            cv2.putText(drawn, f"{track_id}: {label}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

    writer.write(drawn)
    if SHOW:
        cv2.imshow("durus", cv2.resize(drawn, (1280, 720)))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
writer.release()
cv2.destroyAllWindows()
print(stats)