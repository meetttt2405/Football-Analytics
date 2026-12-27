from pathlib import Path

# ==============================
# PROJECT DIRECTORIES
# ==============================

ROOT = Path(__file__).resolve().parent

INPUT_DIR = ROOT / "input_videos"
MODEL_DIR = ROOT / "models"
INPUT_DIR.mkdir(parents=True, exist_ok=True)

# Set VIDEO_NAME to select one file, or leave None for a single video.
VIDEO_NAME = None

SUPPORTED_FORMATS = [
    ".mp4", ".avi", ".mov", ".mkv"
]

def get_video_path():

    if VIDEO_NAME is not None:

        path = INPUT_DIR / VIDEO_NAME

        if not path.is_file():
            raise FileNotFoundError(
                f"Video not found: {path}"
            )

        return str(path)

    videos = sorted([
        file for file in INPUT_DIR.iterdir()
        if file.is_file()
        and file.suffix.lower() in SUPPORTED_FORMATS
    ])

    if len(videos) == 0:
        raise FileNotFoundError(
            "No video found in input_videos"
        )

    if len(videos) > 1:
        raise ValueError(
            "Multiple videos found. Set VIDEO_NAME in config.py"
        )

    return str(videos[0])


# Reusable match workflow v2
import os
VIDEO_NAME = os.environ.get("FOOTBALL_VIDEO") or VIDEO_NAME
VIDEO_PATH = get_video_path()

# Per-video results (v1)
VIDEO_KEY = Path(VIDEO_PATH).stem
if VIDEO_KEY in ("", ".", ".."):
    raise ValueError("Choose a video with a regular filename.")
DATA_DIR = ROOT / "data" / VIDEO_KEY
OUTPUT_DIR = ROOT / "outputs" / VIDEO_KEY
VIDEO_OUTPUT_DIR = OUTPUT_DIR / "videos"
IMAGE_OUTPUT_DIR = OUTPUT_DIR / "images"
GRAPH_OUTPUT_DIR = OUTPUT_DIR / "graphs"

for folder in [DATA_DIR, MODEL_DIR, VIDEO_OUTPUT_DIR, IMAGE_OUTPUT_DIR, GRAPH_OUTPUT_DIR]:
    folder.mkdir(parents=True, exist_ok=True)


# ==============================
# MODEL CONFIGURATION
# ==============================

YOLO_MODEL = str(MODEL_DIR / "yolov8n.pt")

PITCH_MODEL = str(MODEL_DIR / "pitch_model.pt")

# ==============================
# TRACKING CONFIGURATION
# ==============================

DETECTION_CONFIDENCE = 0.20
IMAGE_SIZE = 960

MAX_MISSING_FRAMES = 12
MAX_PLAYER_GAP = 8
SMOOTH_WINDOW = 5

# ==============================
# PITCH CONFIGURATION
# ==============================

PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0

# ==============================
# POSSESSION CONFIGURATION
# ==============================

MAX_POSSESSION_DISTANCE = 2.5
MAX_RELATIVE_SPEED = 6.0
MIN_CONTROL_FRAMES = 3
CONTESTED_MARGIN = 0.5

# ==============================
# PASS CONFIGURATION
# ==============================

MAX_PASS_DURATION = 2.5
MIN_PASS_DISTANCE = 3.0
MAX_PASS_SPEED = 140.0

# ==============================
# TEST CONFIGURATION
# ==============================

if __name__ == "__main__":

    print("\nFootball Analytics Configuration")

    print("\nSelected video:", Path(VIDEO_PATH).name)

    print("Video exists:", Path(VIDEO_PATH).exists())

    print("YOLO model exists:", Path(YOLO_MODEL).exists())

    print("Pitch model exists:", Path(PITCH_MODEL).exists())

    print("\nProject root:", ROOT)

    print("\nConfiguration loaded successfully!")
