"""Optional seeded ball recovery. Seed and frame range come from match.json."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import config as cfg
import match_settings as ms
import cv2 as cv
import numpy as np
import pandas as pd

def main():
    seed=ms.SETTINGS.get("goal_recovery")
    if not seed:
        print("No manually confirmed ball recovery seed. Skipped.")
        return
    start,end=int(seed["start_frame"]),int(seed["end_frame"])
    x,y=int(seed["x"]),int(seed["y"])
    if not 0<=start<=end: raise ValueError("Invalid recovery frame range")
    v=cv.VideoCapture(str(cfg.VIDEO_PATH))
    v.set(cv.CAP_PROP_POS_FRAMES,start)
    rows=[]
    template=None
    misses=0
    try:
        for i in range(start,end+1):
            ok,f=v.read()
            if not ok:break
            h,w=f.shape[:2]
            g=cv.cvtColor(f,cv.COLOR_BGR2GRAY)
            r=max(3,round(w*5/898))
            search=max(r+2,round(w*12/898))
            if template is None:
                if not r<=x<w-r or not r<=y<h-r:raise ValueError("Seed outside image")
                template=g[y-r:y+r+1,x-r:x+r+1].copy()
                if template.std()<2:raise ValueError("Seed has too little contrast")
            x1,y1=max(0,x-search),max(0,y-search)
            area=g[y1:min(h,y+search+1),x1:min(w,x+search+1)]
            if min(area.shape)<2*r+1 or misses>=2:break
            score,loc=cv.minMaxLoc(cv.matchTemplate(area,template,cv.TM_CCOEFF_NORMED))[1::2]
            status="Missing"
            bx=by=np.nan
            if score>=.65:
                x,y=x1+loc[0]+r,y1+loc[1]+r
                status="Seed" if i==start else "Matched"
                bx,by=x,y
                misses=0
            else:misses+=1
            rows.append((i,bx,by,score,status))
    finally:v.release()
    df=pd.DataFrame(rows,columns=["Frame","Ball_X","Ball_Y","Match_Score","Status"])
    df.to_csv(cfg.DATA_DIR/"goal_ball_recovery_candidates.csv",index=False)
    print("Candidate matches:",int(df.Status.eq("Matched").sum()))
    print("Review candidates before saving them as goal_ball_recovery.csv.")
if __name__=="__main__":main()
