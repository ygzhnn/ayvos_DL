"""
Video üzerine bilgi bastırma: her kişinin üstünde pozu ve o pozda geçirdiği süre

Çalıştırma (proje kökünden):
    python 14_bilgi_bastirma/bilgi_bastirma.py
    python 14_bilgi_bastirma/bilgi_bastirma.py --limb=6 --radius=8
    python 14_bilgi_bastirma/bilgi_bastirma.py --no-show
"""
import sys
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parent.parent
VIDEO_PATH = ROOT_DIR / "data" / "15082604_2560_1440_30fps.mp4"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

SHOW = "--no-show" not in sys.argv

# iskelet çizimi: çubuk kalınlığı ve nokta yarıçapı (piksel)
# ultralytics çubuğu line_width / 2 kalınlıkta çiziyor, plot() içinde 2 ile çarpıyoruz
LIMB_WIDTH = next((int(a.split("=")[1]) for a in sys.argv if a.startswith("--limb=")), 3)
KPT_RADIUS = next((int(a.split("=")[1]) for a in sys.argv if a.startswith("--radius=")), 5)

LEGS = [(11, 13, 15), (12, 14, 16)]
MIN_CONF = 0.5
SIT_ANGLE = 130
WINDOW = 15
WALK_RATIO = 0.12

COLORS = {
    "ayakta": (0, 200, 0),
    "yuruyor": (0, 165, 255),
    "oturuyor": (255, 120, 0),
    "belirsiz": (140, 140, 140),
    "bilinmiyor": (140, 140, 140),
}

model = YOLO("yolov8n-pose.pt")
history = defaultdict(lambda: deque(maxlen=WINDOW))


def angle(a, b, c):
    v1 = a - b
    v2 = c - b
    cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))


def knee_posture(points, conf):
    angles = []
    for hip, knee, ankle in LEGS:
        if min(conf[hip], conf[knee], conf[ankle]) < MIN_CONF:
            continue
        angles.append(angle(points[hip], points[knee], points[ankle]))
    if not angles:
        return "belirsiz"
    return "oturuyor" if np.mean(angles) < SIT_ANGLE else "ayakta"


def is_walking(track_id, points, conf, box_height):
    if min(conf[11], conf[12]) < MIN_CONF:
        return False
    track = history[track_id]
    track.append((points[11] + points[12]) / 2)
    if len(track) < WINDOW:
        return None
    return np.linalg.norm(track[-1] - track[0]) / box_height > WALK_RATIO


def get_label(track_id, box, points, conf):
    label = knee_posture(points, conf)
    walking = is_walking(track_id, points, conf, box[3] - box[1])
    if label == "oturuyor":
        return label
    if walking is None and label == "ayakta":
        return "bilinmiyor"
    if walking:
        return "yuruyor"
    return label


def draw_person(frame, box, text, color):
    x1, y1, x2, y2 = box.astype(int)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
    (width, height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
    top = max(y1 - height - 14, 0)
    cv2.rectangle(frame, (x1, top), (x1 + width + 10, top + height + 14), color, -1)
    cv2.putText(frame, text, (x1 + 5, top + height + 6),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)


cap = cv2.VideoCapture(str(VIDEO_PATH))
fps = cap.get(cv2.CAP_PROP_FPS)
size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
writer = cv2.VideoWriter(str(OUTPUT_DIR / "bilgi.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

frames_per_pose = defaultdict(lambda: defaultdict(int))
frame_no = 0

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
            label = get_label(track_id, box, points, conf)
            frames_per_pose[track_id][label] += 1
            seconds = frames_per_pose[track_id][label] / fps
            draw_person(drawn, box, f"{track_id} {label} {seconds:.1f}s", COLORS[label])

    writer.write(drawn)
    frame_no += 1

    if SHOW:
        cv2.imshow("bilgi", cv2.resize(drawn, (1280, 720)))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
writer.release()
cv2.destroyAllWindows()
print(f"{frame_no} kare işlendi, çıktı: {OUTPUT_DIR / 'bilgi.mp4'}")
