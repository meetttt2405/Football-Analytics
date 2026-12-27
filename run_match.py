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
    def run(path):
        print("\nRunning",path,flush=True)
        subprocess.run([sys.executable,str(ROOT/path)],cwd=ROOT,check=True)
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
    if args.retrack or not expected.exists():
        run("ball_tracking/ball_detection.py")
    raw=pd.read_csv(expected)
    if len(raw)!=n or set(raw.Frame)!=set(range(n)):
        raise ValueError("Ball detection CSV is incomplete. Run again with --retrack and let the video finish.")
    if args.retrack or not (cfg.DATA_DIR/"final_ball_tracking.csv").exists():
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
    players,ball,maps,fps=geo.coordinates(args.remap)
    if not args.no_replay:geo.render(players,ball,maps,fps)
    run("analysis/advanced_possession.py")
    run("analysis/velocity_possession.py")
    run("analysis/pass_detection.py")
    run("analysis/player_statistics_v2.py")
    print("\nResults:",cfg.DATA_DIR,flush=True)
    print("Replay:",cfg.VIDEO_OUTPUT_DIR,flush=True)
if __name__=="__main__":main()
