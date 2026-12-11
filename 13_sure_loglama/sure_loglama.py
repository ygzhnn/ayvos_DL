"""
Pozisyon süresi ve loglama: her kişi hangi pozda ne kadar kaldı (CSV / JSON)

Çalıştırma (proje kökünden):
    python 13_sure_loglama/sure_loglama.py
"""
import csv
import json
import logging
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

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(OUTPUT_DIR / "calisma.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)

model = YOLO("yolov8n-pose.pt")


def angle(a, b, c):
    v1 = a - b
    v2 = c - b
    cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))


LEGS = [(11, 13, 15), (12, 14, 16)]
MIN_CONF = 0.5
SIT_ANGLE = 130
WINDOW = 15
WALK_RATIO = 0.12

history = defaultdict(lambda: deque(maxlen=WINDOW))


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


cap = cv2.VideoCapture(str(VIDEO_PATH))
if not cap.isOpened():
    logger.error("video açılamadı: %s", VIDEO_PATH)
    sys.exit(1)
fps = cap.get(cv2.CAP_PROP_FPS)
logger.info("video açıldı: %s (%.1f fps)", VIDEO_PATH.name, fps)

frames_per_pose = defaultdict(lambda: defaultdict(int))
first_frame = {}
last_frame = {}
frame_no = 0

while True:
    ok, frame = cap.read()
    if not ok:
        break

    result = model.track(frame, persist=True, tracker="bytetrack.yaml", verbose=False)[0]

    if result.boxes.id is not None:
        ids = result.boxes.id.int().tolist()
        boxes = result.boxes.xyxy.cpu().numpy()
        all_points = result.keypoints.xy.cpu().numpy()
        all_conf = result.keypoints.conf.cpu().numpy()

        for track_id, box, points, conf in zip(ids, boxes, all_points, all_conf):
            label = get_label(track_id, box, points, conf)
            frames_per_pose[track_id][label] += 1
            first_frame.setdefault(track_id, frame_no)
            last_frame[track_id] = frame_no

    frame_no += 1

cap.release()

MIN_FRAMES = 15
rows = []
log = {}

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

with open(OUTPUT_DIR / "poz_sureleri.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["kisi_id", "poz", "kare", "sure_sn"])
    writer.writerows(rows)

with open(OUTPUT_DIR / "poz_sureleri.json", "w", encoding="utf-8") as f:
    json.dump(log, f, ensure_ascii=False, indent=2)

logger.info("video: %d kare, %.1f fps, %.1f sn", frame_no, fps, frame_no / fps)
logger.info("loglanan kişi: %d (tüm ID: %d)", len(log), len(frames_per_pose))
logger.info("çıktılar: %s", OUTPUT_DIR / "poz_sureleri.csv")
for track_id, info in list(log.items())[:5]:
    logger.info("kişi %s: %s sn, %s", track_id, info["toplam_sn"], info["pozlar"])
