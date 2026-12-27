import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[0]))
import config as cfg

import cv2

video = cv2.VideoCapture(cfg.VIDEO_PATH)

if not video.isOpened():
    print("Error: Could not open video")
    exit()

while True:
    success, frame = video.read()

    if not success:
        break

    cv2.imshow("Football Match", frame)

    if cv2.waitKey(25) & 0xFF == ord('q'):
        break

video.release()
cv2.destroyAllWindows()