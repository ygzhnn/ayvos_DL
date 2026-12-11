"""
Pose estimation giriş: hazır YOLO pose modeli ile keypoint tespiti

Çalıştırma (proje kökünden):
    python 11_pose_giris/pose_giris.py
    python 11_pose_giris/pose_giris.py --limb=6 --radius=8
"""
import sys
from pathlib import Path

import cv2
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parent.parent
INPUT_PATH = ROOT_DIR / "data" / "test.jpg"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# iskelet çizimi: çubuk kalınlığı ve nokta yarıçapı (piksel)
# ultralytics çubuğu line_width / 2 kalınlıkta çiziyor
LIMB_WIDTH = next((int(a.split("=")[1]) for a in sys.argv if a.startswith("--limb=")), 3)
KPT_RADIUS = next((int(a.split("=")[1]) for a in sys.argv if a.startswith("--radius=")), 5)

model = YOLO("yolov8n-pose.pt")

result = model(str(INPUT_PATH))[0]

print(result.keypoints.xy.shape)

NAMES = ["burun", "sol goz", "sag goz", "sol kulak", "sag kulak",
         "sol omuz", "sag omuz", "sol dirsek", "sag dirsek",
         "sol bilek", "sag bilek", "sol kalca", "sag kalca",
         "sol diz", "sag diz", "sol ayak bilegi", "sag ayak bilegi"]

for name, point, conf in zip(NAMES, result.keypoints.xy[0], result.keypoints.conf[0]):
    x, y = point.tolist()
    print(f"{name:16} ({x:.0f}, {y:.0f})  güven: {float(conf):.2f}")

cv2.imwrite(str(OUTPUT_DIR / "pose.jpg"), result.plot(line_width=LIMB_WIDTH * 2, kpt_radius=KPT_RADIUS))


VIDEO_PATH = ROOT_DIR / "data" / "15082604_2560_1440_30fps.mp4"
cap = cv2.VideoCapture(str(VIDEO_PATH))

while True:
    ok, frame = cap.read()
    if not ok:
        break

    drawn = model(frame, verbose=False)[0].plot(line_width=LIMB_WIDTH * 2, kpt_radius=KPT_RADIUS)
    cv2.imshow("pose", cv2.resize(drawn, (1280, 720)))
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
