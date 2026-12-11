"""
Gerçek zamanlı kişi sayımı + poz takibi, FPS ölçümü

Çalıştırma (proje kökünden):
    python 15_sayim_poz_takibi/sayim_poz_takibi.py
    python 15_sayim_poz_takibi/sayim_poz_takibi.py --limb=6 --radius=8
    python 15_sayim_poz_takibi/sayim_poz_takibi.py --no-show --no-save
    python 15_sayim_poz_takibi/sayim_poz_takibi.py --imgsz=1280
"""
import csv
import json
import logging
import sys
import time
from collections import Counter, defaultdict, deque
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

SHOW = "--no-show" not in sys.argv
SAVE = "--no-save" not in sys.argv
IMGSZ = next((int(a.split("=")[1]) for a in sys.argv if a.startswith("--imgsz=")), 640)

# iskelet çizimi: çubuk kalınlığı ve nokta yarıçapı (piksel)
# ultralytics çubuğu line_width / 2 kalınlıkta çiziyor, plot() içinde 2 ile çarpıyoruz
LIMB_WIDTH = next((int(a.split("=")[1]) for a in sys.argv if a.startswith("--limb=")), 3)
KPT_RADIUS = next((int(a.split("=")[1]) for a in sys.argv if a.startswith("--radius=")), 5)

LEGS = [(11, 13, 15), (12, 14, 16)]
MIN_CONF = 0.5
SIT_ANGLE = 130
WINDOW = 15
WALK_RATIO = 0.12
MIN_FRAMES = 15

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


def draw_panel(frame, lines):
    cv2.rectangle(frame, (20, 20), (620, 40 + 50 * len(lines)), (0, 0, 0), -1)
    for i, line in enumerate(lines):
        cv2.putText(frame, line, (40, 70 + 50 * i),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 2)


def save_logs(frames_per_pose, fps):
    rows = []
    log = {}
    for track_id in sorted(frames_per_pose):
        poses = frames_per_pose[track_id]
        total_frames = sum(poses.values())
        if total_frames < MIN_FRAMES:
            continue
        log[track_id] = {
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


cap = cv2.VideoCapture(str(VIDEO_PATH))
fps = cap.get(cv2.CAP_PROP_FPS)
size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
writer = None
if SAVE:
    writer = cv2.VideoWriter(str(OUTPUT_DIR / "sayim_poz.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

frames_per_pose = defaultdict(lambda: defaultdict(int))
counts = []
loop_times = []
model_times = []
unique = 0
start = time.perf_counter()

while True:
    ok, frame = cap.read()
    if not ok:
        break

    result = model.track(frame, persist=True, tracker="bytetrack.yaml", imgsz=IMGSZ, verbose=False)[0]
    model_times.append(sum(result.speed.values()) / 1000)
    drawn = result.plot(boxes=False, line_width=LIMB_WIDTH * 2, kpt_radius=KPT_RADIUS) if SHOW or SAVE else frame
    in_frame = Counter()

    if result.boxes.id is not None:
        ids = result.boxes.id.int().tolist()
        boxes = result.boxes.xyxy.cpu().numpy()
        all_points = result.keypoints.xy.cpu().numpy()
        all_conf = result.keypoints.conf.cpu().numpy()

        for track_id, box, points, conf in zip(ids, boxes, all_points, all_conf):
            label = get_label(track_id, box, points, conf)
            frames_per_pose[track_id][label] += 1
            in_frame[label] += 1
            seconds = frames_per_pose[track_id][label] / fps
            draw_person(drawn, box, f"{track_id} {label} {seconds:.1f}s", COLORS[label])

    count = sum(in_frame.values())
    counts.append(count)
    unique = sum(1 for poses in frames_per_pose.values() if sum(poses.values()) >= MIN_FRAMES)

    recent = loop_times[-30:]
    live_fps = len(recent) / sum(recent) if recent else 0

    draw_panel(drawn, [
        f"karede: {count}   toplam: {unique}",
        f"ayakta: {in_frame['ayakta']}   yuruyor: {in_frame['yuruyor']}",
        f"oturuyor: {in_frame['oturuyor']}   belirsiz: {in_frame['belirsiz'] + in_frame['bilinmiyor']}",
        f"FPS: {live_fps:.1f}",
    ])

    if writer:
        writer.write(drawn)

    quit_pressed = False
    if SHOW:
        cv2.imshow("sayim + poz", cv2.resize(drawn, (1280, 720)))
        quit_pressed = cv2.waitKey(1) & 0xFF == ord("q")

    now = time.perf_counter()
    loop_times.append(now - start)
    start = now

    if quit_pressed:
        break

cap.release()
if writer:
    writer.release()
cv2.destroyAllWindows()

if not counts:
    logger.error("video okunamadı: %s", VIDEO_PATH)
    sys.exit(1)

save_logs(frames_per_pose, fps)

# ilk kare model ısınması yüzünden yavaş, ortalamaya katmıyoruz
steady_loop = loop_times[1:] or loop_times
steady_model = model_times[1:] or model_times

logger.info("%d kare, imgsz=%d, ekran=%s, kayıt=%s", len(counts), IMGSZ, SHOW, SAVE)
logger.info("model FPS: %.1f   uçtan uca FPS: %.1f   video FPS: %.1f",
            len(steady_model) / sum(steady_model), len(steady_loop) / sum(steady_loop), fps)
logger.info("karede en çok %d, ortalama %.1f kişi, tekil kişi (tahmin): %d",
            max(counts), sum(counts) / len(counts), unique)
