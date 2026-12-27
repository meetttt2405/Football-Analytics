import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg

import cv2
import numpy as np
from pathlib import Path

video = cv2.VideoCapture(
    cfg.VIDEO_PATH
)

# Start at approximately 6 seconds
frame_number = 150
video.set(cv2.CAP_PROP_POS_FRAMES, frame_number)

success, frame = video.read()

if not success:
    raise SystemExit("Could not read video frame")

# Reference pitch dimensions in metres
LENGTH = 105
WIDTH = 68
SCALE = 5
PAD = 15

pitch = np.full((370, 555, 3), (40, 110, 40),
                dtype=np.uint8)

def point(x, y):
    return (
        int(x * SCALE + PAD),
        int(y * SCALE + PAD)
    )

# Draw reference pitch
cv2.rectangle(pitch, point(0, 0),
              point(105, 68), (255, 255, 255), 1)

cv2.line(pitch, point(52.5, 0),
         point(52.5, 68), (255, 255, 255), 1)

cv2.circle(pitch, point(52.5, 34),
           int(9.15 * SCALE), (255, 255, 255), 1)

landmarks = [
    (0, 0), (0, 68),
    (105, 0), (105, 68),
    (52.5, 0), (52.5, 68),
    (52.5, 34),
    (52.5, 24.85), (52.5, 43.15)
]

# Draw penalty and goal areas
for side, direction in [(0, 1), (105, -1)]:

    for depth, half_width in [(16.5, 20.16),
                              (5.5, 9.16)]:

        x = side + direction * depth
        y1 = 34 - half_width
        y2 = 34 + half_width

        cv2.rectangle(
            pitch,
            point(side, y1),
            point(x, y2),
            (255, 255, 255), 1
        )

        landmarks.extend([
            (side, y1), (side, y2),
            (x, y1), (x, y2)
        ])

# Draw selectable landmarks
for x, y in landmarks:
    cv2.circle(pitch, point(x, y), 4,
               (0, 255, 255), -1)

image_points = []
pitch_points = []

# Resize video for comfortable display
h, w = frame.shape[:2]
display_w = 720
display_h = int(h * display_w / w)

pending = None

def mouse_callback(event, x, y, flags, param):

    global pending

    if event != cv2.EVENT_LBUTTONDOWN:
        return

    # First select a point on the video
    if x < display_w and y < display_h:

        pending = (
            x * w / display_w,
            y * h / display_h
        )

    # Then select its matching pitch landmark
    elif x >= display_w and pending is not None:

        mx = x - display_w

        nearest = min(
            landmarks,
            key=lambda p: np.hypot(
                point(*p)[0] - mx,
                point(*p)[1] - y
            )
        )

        distance = np.hypot(
            point(*nearest)[0] - mx,
            point(*nearest)[1] - y
        )

        if distance <= 15 and nearest not in pitch_points:

            image_points.append(pending)
            pitch_points.append(nearest)

            pending = None

            print("Matched points:", len(image_points))


cv2.namedWindow("Pitch Calibration")
cv2.setMouseCallback("Pitch Calibration", mouse_callback)

while True:

    left = cv2.resize(frame, (display_w, display_h))
    right = pitch.copy()

    for i, (src, dst) in enumerate(
        zip(image_points, pitch_points)
    ):

        px = int(src[0] * display_w / w)
        py = int(src[1] * display_h / h)

        cv2.circle(left, (px, py), 5, (0, 0, 255), -1)
        cv2.circle(right, point(*dst), 5, (0, 0, 255), -1)

        cv2.putText(left, str(i + 1), (px + 5, py - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 1)

    if pending is not None:

        px = int(pending[0] * display_w / w)
        py = int(pending[1] * display_h / h)

        cv2.circle(left, (px, py), 5, (0, 255, 255), -1)

    canvas = np.zeros(
        (max(display_h, 370), display_w + 555, 3),
        dtype=np.uint8
    )

    canvas[:display_h, :display_w] = left
    canvas[:370, display_w:] = right

    cv2.imshow("Pitch Calibration", canvas)

    key = cv2.waitKey(30) & 0xFF

    if key == ord("r"):
        image_points.clear()
        pitch_points.clear()
        pending = None

    elif key == ord("s") and len(image_points) >= 4:

        H, mask = cv2.findHomography(
            np.array(image_points, dtype=np.float32),
            np.array(pitch_points, dtype=np.float32),
            cv2.RANSAC,
            1.0
        )

        if H is not None and mask.sum() >= 4:

            Path("data").mkdir(exist_ok=True)

            np.savez(
                str(cfg.DATA_DIR / 'pitch_calibration.npz'),
                homography=H,
                frame=frame_number,
                image_points=np.array(image_points),
                pitch_points=np.array(pitch_points)
            )

            print("Calibration saved successfully!")
            print("Matched points:", len(image_points))
            print("Inlier points:", int(mask.sum()))

            break

        print("Invalid calibration. Try different points.")

    elif key == ord("q"):
        break

video.release()
cv2.destroyAllWindows()