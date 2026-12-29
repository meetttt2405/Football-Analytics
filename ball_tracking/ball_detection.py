"""Single-frame ball detection with resumable, per-clip checkpoints."""
import csv
import math
import os
from pathlib import Path
import shutil
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg
os.environ["OPENCV_FFMPEG_THREADS"]="1"
import cv2 as cv

FIELDS=["Frame","Time","Ball_X","Ball_Y","Confidence","Detected"]

def prefix(file,n,fps):
    if not file.exists(): return []
    rows=[]
    try:
        with file.open(encoding="utf-8-sig",newline="") as f:
            reader=csv.reader(f)
            if next(reader,None)!=FIELDS:return []
            for row in reader:
                i=len(rows)
                if i>=n or len(row)!=6 or int(row[0])!=i:break
                if not math.isclose(float(row[1]),i/fps,abs_tol=.002):break
                if row[5]=='True':
                    if not all(math.isfinite(float(q)) for q in row[2:5]):break
                elif row[5]!='False' or any(row[2:5]):break
                rows.append(row)
    except (ValueError,csv.Error):
        pass
    return rows

def save(file,rows):
    tmp=file.with_suffix('.tmp')
    with tmp.open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f)
        w.writerow(FIELDS)
        w.writerows(rows)
    tmp.replace(file)

def main():
    cv.setNumThreads(1)
    v=None
    if hasattr(cv,'CAP_PROP_N_THREADS'):
        try:v=cv.VideoCapture(str(cfg.VIDEO_PATH),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,1])
        except (cv.error,TypeError):pass
    if v is None or not v.isOpened():v=cv.VideoCapture(str(cfg.VIDEO_PATH))
    n=int(v.get(cv.CAP_PROP_FRAME_COUNT))
    fps=v.get(cv.CAP_PROP_FPS)
    if n<=0 or not fps>0:raise RuntimeError("Cannot open video")
    dest=cfg.DATA_DIR/'ball_tracking_data.csv'
    part=cfg.DATA_DIR/'ball_detection.partial.csv'
    fresh='--fresh' in sys.argv
    rows=[] if fresh else max((prefix(p,n,fps) for p in (dest,part)),key=len)
    if dest.exists() and len(rows)<n:
        shutil.copy2(dest,dest.with_suffix(f'.{time.time_ns()}.bak'))
    save(part,rows)
    print(f"Ball detection: {len(rows)} of {n} rows reused. Low-memory mode.",flush=True)
    try:
        if len(rows)<n:
            # Decode the prefix without running inference. Avoid inaccurate keyframe seeking.
            for i in range(len(rows)):
                if not v.grab():raise RuntimeError(f"Cannot decode saved prefix at {i}")
            from ultralytics import YOLO
            import torch
            torch.set_num_threads(2)
            model=YOLO(cfg.YOLO_MODEL)
            size=int(os.environ.get('FOOTBALL_BALL_IMGSZ','960'))
            for i in range(len(rows),n):
                ok,frame=v.read()
                if not ok:raise RuntimeError(f"Decoder stopped at {i}/{n}. Checkpoint retained. Close other apps and retry.")
                result=model(frame,classes=[32],conf=.10,imgsz=size,verbose=False)[0]
                boxes=result.boxes
                if len(boxes):
                    box=max(boxes,key=lambda b:float(b.conf.item()))
                    x1,y1,x2,y2=map(int,box.xyxy[0])
                    detection=[(x1+x2)/2,(y1+y2)/2,float(box.conf.item()),True]
                    del box
                else:detection=['','','',False]
                rows.append([i,round(i/fps,3),*detection])
                del boxes,result,frame
                if len(rows)%25==0:
                    save(part,rows)
                    print(f"Ball frames {len(rows)}/{n}",flush=True)
    finally:
        v.release()
        save(part,rows)
    if len(rows)!=n:raise RuntimeError("Incomplete detection")
    part.replace(dest)
    print(f"Saved {len(rows)} frames to {dest}",flush=True)

if __name__=='__main__':main()
