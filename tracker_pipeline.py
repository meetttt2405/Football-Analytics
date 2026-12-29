"""Build the V3 chain from per-video detector results. Keep V1 intact."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd
import config as cfg

VISUAL = ("Detected", "Recovered", "Local_Visual")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(262144), b""):
            h.update(block)
    return h.hexdigest()


def ensure_v3(n, force=False):
    data = cfg.DATA_DIR
    clip = Path(cfg.VIDEO_PATH)
    stamp = data / "v3_cache.json"
    try:
        old = json.loads(stamp.read_text(encoding="utf8"))
        if not isinstance(old, dict):
            old = {}
    except (OSError, ValueError):
        old = {}
    video = [clip.name, clip.stat().st_size, clip.stat().st_mtime_ns, n]
    stages = [
        ("v2", ["ball_tracking_data.csv", "final_ball_tracking.csv", "ball_recovery_test.csv"]),
        ("v21", ["ball_tracking_v2.csv", "ball_tracking_data.csv"]),
        ("v3", ["ball_tracking_v21.csv", "stabilized_player_tracking.csv"]),
    ]
    state = {}
    for version, sources in stages:
        script = cfg.ROOT / "ball_tracking" / f"ball_{version}.py"
        target = data / f"ball_tracking_{version}.csv"
        key = [video, digest(script), [digest(data/s) if (data/s).is_file() else None for s in sources]]
        if force or not target.is_file() or old.get(version) != [key, digest(target)]:
            print("Building", version, flush=True)
            subprocess.run([sys.executable, str(script), "--video", clip.name],
                           cwd=cfg.ROOT, check=True)
        else:
            print("Reusing", target.name, flush=True)
        df = pd.read_csv(target)
        if df.Frame.tolist() != list(range(n)) or not {"Ball_X","Ball_Y","Status"} <= set(df):
            raise ValueError(f"Invalid output from {script.name}")
        state[version] = [key, digest(target)]
    tmp = stamp.with_suffix(".tmp")
    tmp.write_text(json.dumps(state), encoding="utf8")
    tmp.replace(stamp)
    return df
