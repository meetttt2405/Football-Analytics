"""Per-video optional settings. Absence of metadata means no known events."""
from pathlib import Path
import json
import os
import config as cfg

PATH = cfg.DATA_DIR / "match.json"

def defaults():
    source = Path(cfg.VIDEO_PATH)
    st = source.stat()
    return {"version": 1, "source_video": source.name,
            "source_size": st.st_size, "source_mtime_ns": st.st_mtime_ns,
            "out_of_play": [], "goals": [], "goal_recovery": None,
            "max_anchor_seconds": 8.0,
            "team_names": {"Blue":"Team 1","White":"Team 2"}, "team_colors": {}, "ignore_regions": []}

def load():
    data = defaults()
    if PATH.exists():
        obj = json.loads(PATH.read_text(encoding="utf-8-sig"))
        if obj.get("source_video") != data["source_video"]:
            raise ValueError("Metadata belongs to another video: " + str(PATH))
        for key in ("source_size","source_mtime_ns"):
            if key in obj and obj[key]!=data[key]:
                raise ValueError("Video has changed since results were created. Use a new filename or archive the old results.")
        data.update(obj)
    return data

SETTINGS = load()

def save(data):
    PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, PATH)

def is_out_of_play(frame):
    return any(int(a) <= frame and (b is None or frame <= int(b))
               for a,b in SETTINGS["out_of_play"])

def goal_at(frame):
    return next((g for g in SETTINGS["goals"]
                 if int(g["frame"]) <= frame <= int(g.get("display_until",g["frame"]))), None)

def team_name(role):
    return SETTINGS["team_names"].get(str(role), str(role))

def team_color(role, roles):
    rgb = SETTINGS["team_colors"].get(str(role))
    if isinstance(rgb,list) and len(rgb)==3:
        return tuple(int(min(255,max(0,v))) for v in rgb[::-1])
    palette=[(255,100,0),(245,245,245),(210,90,220),(0,180,255)]
    if role not in roles or str(role).lower() in ("unknown","referee","nan"):
        return (145,145,145)
    return palette[roles.index(role)%len(palette)]
