"""Single entry point for tracking, assisted calibration, replay and analysis."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video",help="Filename in input_videos")
    p.add_argument("--retrack",action="store_true",help="Recompute detection and tracking")
    p.add_argument("--remap",action="store_true",help="Recompute camera motion")
    p.add_argument("--no-replay",action="store_true")
    p.add_argument("--calibrate",action="store_true",help="Add or update pitch anchors")
    args=p.parse_args()
    if args.video:
        name=Path(args.video)
        if name.name!=args.video or not (ROOT/"input_videos"/name).is_file():
            p.error("Supply the filename of a video in input_videos.")
        os.environ["FOOTBALL_VIDEO"]=args.video
    os.environ["OPENCV_FFMPEG_THREADS"]="1"
    for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
        os.environ[key]="2"
    os.chdir(ROOT)
    import config as cfg
    import pandas as pd
    import numpy as np
    import cv2 as cv
    import match_settings as ms
    import match_geometry as geo
    if not ms.PATH.exists():
        ms.save(ms.SETTINGS)
    print("Selected:",cfg.VIDEO_PATH,flush=True)
    def run(path,*extra):
        print("\nRunning",path,flush=True)
        subprocess.run([sys.executable,str(ROOT/path),*extra],cwd=ROOT,check=True)
    v=cv.VideoCapture(str(cfg.VIDEO_PATH))
    n=int(v.get(cv.CAP_PROP_FRAME_COUNT))
    fps=float(v.get(cv.CAP_PROP_FPS))
    v.release()
    if not n or not fps>0: raise ValueError("Cannot read video metadata")
    if args.calibrate or not geo.source_files():
        print("First-time calibration: select matching pitch landmarks and save.",flush=True)
        run("calibrate_match.py")
        if not geo.source_files():
            raise ValueError("Calibration was not saved. Run this command again when ready.")
    expected=cfg.DATA_DIR/"ball_tracking_data.csv"
    # Preserve already completed detector work on this video.
    if args.retrack or not (cfg.DATA_DIR/"botsort_tracking_data.csv").exists():
        run("player_tracking/auto_team_tracking.py")
    def complete(path):
        if not path.is_file():return False
        try:
            t=pd.read_csv(path)
            return len(t)==n and t.Frame.tolist()==list(range(n)) and {"Ball_X","Ball_Y"}<=set(t)
        except (ValueError,AttributeError):
            return False
    dirty=cfg.DATA_DIR/"ball_rebuild.pending"
    if args.retrack or not complete(expected):
        dirty.touch()
        run("ball_tracking/ball_detection.py",*(["--fresh"] if args.retrack else []))
    if not complete(expected):raise ValueError("Incomplete ball detection. Retry with cached tracking.")
    raw=pd.read_csv(expected)
    if dirty.exists() or not complete(cfg.DATA_DIR/"final_ball_tracking.csv"):
        run("ball_tracking/ball_outlier_detection.py")
        try:
            out=pd.read_csv(cfg.DATA_DIR/"ball_outliers.csv")
        except pd.errors.EmptyDataError:
            out=pd.DataFrame(columns=["Frame"])
        if out.empty:
            out=pd.DataFrame(columns=["Frame"])
        bad=raw.Frame.isin(out.Frame)
        raw.loc[bad,["Ball_X","Ball_Y"]]=np.nan
        if "Detected" in raw:raw.loc[bad,"Detected"]=False
        raw.to_csv(cfg.DATA_DIR/"cleaned_ball_tracking.csv",index=False)
        run("ball_tracking/ball_recovery.py")
        recovery_file=cfg.DATA_DIR/"ball_recovery_test.csv"
        # A clip may contain no successful recovery candidates.
        if recovery_file.exists():
            try:
                recovered=pd.read_csv(recovery_file)
            except pd.errors.EmptyDataError:
                recovered=pd.DataFrame()
        else:
            recovered=pd.DataFrame()
        recovery_columns=["Frame","Ball_X","Ball_Y","Confidence"]
        if recovered.empty:
            recovered=pd.DataFrame(columns=recovery_columns)
        elif not set(recovery_columns).issubset(recovered.columns):
            raise ValueError("Recovery CSV is missing required columns.")
        else:
            recovered=recovered.sort_values("Confidence",ascending=False).drop_duplicates("Frame")
        recovered.to_csv(recovery_file,index=False)
        run("ball_tracking/advanced_ball_tracking.py")
        final=pd.read_csv(cfg.DATA_DIR/"advanced_ball_tracking.csv")
        if len(final)!=n or set(final.Frame)!=set(range(n)):
            raise ValueError("Ball tracking stopped early. Re-run with --retrack and let it finish.")
        run("ball_tracking/merge_ball_data.py")
        dirty.unlink(missing_ok=True)
    marker=cfg.DATA_DIR/"v3_run.json"
    marker.write_text('{"complete":false}',encoding="utf8")
    players,ball,maps,fps=geo.coordinates(args.remap,rebuild_ball=args.retrack)
    if not args.no_replay:geo.render(players,ball,maps,fps)
    run("analysis/advanced_possession.py")
    run("analysis/velocity_possession.py")
    run("analysis/pass_detection.py")
    run("analysis/player_statistics_v2.py")
    (cfg.DATA_DIR/"review_v32"/"summary.json").unlink(missing_ok=True)
    try:
        run("analysis/review_v32.py")
    except subprocess.CalledProcessError:
        print("V3.2 review unavailable. V3 results retained.")
    import json
    marker.write_text(json.dumps(dict(complete=True,tracker="V3",frames=len(ball),
        replay=not args.no_replay, positions=int(ball[["Ball_X","Ball_Y"]].notna().all(axis=1).sum()),
        visual=int(ball.Status.eq("Local_Visual").sum()))),encoding="utf8")
    print("\nResults:",cfg.DATA_DIR,flush=True)
    if not args.no_replay: print("Replay:",cfg.VIDEO_OUTPUT_DIR,flush=True)
if __name__=="__main__":main()
