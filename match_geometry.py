"""Streaming camera mapping and coordinate export. Pitch origin: top-left."""
from pathlib import Path
import os
import json
import hashlib
import numpy as np
import pandas as pd
import cv2 as cv
import config as cfg
import match_settings as ms

cv.setNumThreads(2)

def project(H,x,y):
    a,b,z=H @ [x,y,1.]
    if not np.isfinite([a,b,z]).all() or abs(z)<1e-8:
        return np.nan,np.nan
    return a/z,b/z

def mask_for(frame, people=()):
    mask=cv.inRange(cv.cvtColor(frame,cv.COLOR_BGR2HSV),(25,25,20),(100,255,255))
    mask=cv.dilate(mask,np.ones((11,11),np.uint8))
    h,w=mask.shape
    for x,y in people:
        if np.isfinite([x,y]).all():
            cv.rectangle(mask,(int(x-.018*w),int(y-.11*h)),(int(x+.018*w),int(y+.015*h)),0,-1)
    for x1,y1,x2,y2 in ms.SETTINGS["ignore_regions"]:
        mask[max(0,int(y1*h)):min(h,int(y2*h)),max(0,int(x1*w)):min(w,int(x2*w))]=0
    return mask

def motion(old,new,mask):
    if cv.absdiff(old,new).mean()>40:
        return None
    pts=cv.goodFeaturesToTrack(old,600,.003,8,mask=mask)
    if pts is None or len(pts)<12:
        return None
    nxt,ok,_=cv.calcOpticalFlowPyrLK(old,new,pts,None,winSize=(25,25),maxLevel=3)
    if nxt is None or ok is None:
        return None
    back,ok2,_=cv.calcOpticalFlowPyrLK(new,old,nxt,None,winSize=(25,25),maxLevel=3)
    if back is None or ok2 is None:
        return None
    good=(ok.ravel()==1)&(ok2.ravel()==1)&(np.linalg.norm((back-pts)[:,0],axis=1)<1)
    a,b=nxt[good,0],pts[good,0]
    if len(a)<12:
        return None
    M,keep=cv.findHomography(a,b,cv.RANSAC,2)
    if M is None or keep is None or keep.sum()<10 or keep.mean()<.45:
        return None
    h,w=old.shape
    corners=np.float32([[[0,0],[w,0],[w,h],[0,h]]])
    delta=cv.perspectiveTransform(corners,M)-corners
    if not np.isfinite(delta).all() or np.abs(delta).max()>.12*w:
        return None
    # Reject poorly conditioned transforms and low spatial support.
    if np.linalg.matrix_rank(M)<3 or np.linalg.cond(M)>1e7:
        return None
    if np.ptp(b[keep.ravel()==1],axis=0).min()<.06*min(h,w):
        return None
    return M

def normal(H):
    if not np.isfinite(H).all() or abs(H[2,2])<1e-10:
        return None
    return H/H[2,2]

def compose_maps(edges, anchors, fps, max_seconds):
    """Use nearest reachable anchor; no propagation across failed transitions."""
    n=len(edges)
    out=np.full((n,3,3),np.nan)
    best=np.full(n,np.inf)
    max_frames=max(0,int(fps*max_seconds))
    for a,H in sorted(anchors.items()):
        if not 0<=a<n:
            raise ValueError(f"Calibration frame {a} outside clip")
        H=normal(H)
        if H is None or np.linalg.matrix_rank(H)<3:
            raise ValueError(f"Invalid calibration matrix at {a}")
        for direction in (-1,1):
            i=a
            T=H
            while 0<=i<n and abs(i-a)<=max_frames:
                d=abs(i-a)
                if d<best[i]:
                    out[i]=T
                    best[i]=d
                j=i+direction
                if not 0<=j<n:
                    break
                M=edges[max(i,j)]
                if not np.isfinite(M).all():
                    break
                try:
                    T=normal(T@(M if direction==1 else np.linalg.inv(M)))
                except np.linalg.LinAlgError:
                    break
                if T is None:
                    break
                i=j
    return out,best

def source_files():
    return sorted(cfg.DATA_DIR.glob("pitch_calibration*.npz"))

def anchors_from(files):
    anchors={}
    for p in files:
        with np.load(p,allow_pickle=False) as d:
            a=int(d["frame"].item())
            H=d["homography"].astype(float)
        if a in anchors:
            raise ValueError(f"Duplicate calibration at frame {a}")
        anchors[a]=H
    return anchors

def fingerprints(paths,settings):
    h=hashlib.sha256(repr(settings).encode())
    for p in paths:
        p=Path(p)
        s=p.stat()
        h.update(repr((str(p.resolve()),s.st_size,s.st_mtime_ns)).encode())
        if p.suffix==".npz":
            h.update(p.read_bytes())
    h.update(Path(__file__).read_bytes())
    return h.hexdigest()

def load_maps(force=False):
    files=source_files()
    if not files:
        raise FileNotFoundError("Run assisted pitch calibration first.")
    player_file=cfg.DATA_DIR/"botsort_tracking_data.csv"
    paths=[cfg.VIDEO_PATH,player_file,*files]
    key=fingerprints(paths,(ms.SETTINGS["ignore_regions"],ms.SETTINGS["max_anchor_seconds"]))
    cache=cfg.DATA_DIR/"camera_maps_v2.npz"
    if cache.exists() and not force:
        try:
            with np.load(cache,allow_pickle=False) as f:
                if str(f["key"].item())==key:
                    print("Reusing cached camera maps")
                    return f["maps"],float(f["fps"]),f["anchor_distance"]
        except (ValueError,OSError,KeyError):
            pass
    p=pd.read_csv(player_file)
    groups={int(i):g[["X","Y"]].to_numpy() for i,g in p.groupby("Frame")}
    v=cv.VideoCapture(str(cfg.VIDEO_PATH))
    if not v.isOpened(): raise OSError("Cannot open selected video")
    fps=float(v.get(cv.CAP_PROP_FPS))
    if not np.isfinite(fps) or fps<=0:
        v.release()
        raise ValueError("Invalid video frame rate.")
    edges=[]
    previous=mask=None
    try:
        while True:
            ok,frame=v.read()
            if not ok: break
            i=len(edges)
            gray=cv.cvtColor(frame,cv.COLOR_BGR2GRAY)
            M=motion(previous,gray,mask) if previous is not None else np.eye(3)
            edges.append(M if M is not None else np.full((3,3),np.nan))
            mask=mask_for(frame,groups.get(i,()))
            previous=gray
            if i%250==0: print(f"Camera frame {i}",flush=True)
    finally:
        v.release()
    if not edges: raise ValueError("Video has no decoded frames.")
    maps,d=compose_maps(np.asarray(edges),anchors_from(files),fps,float(ms.SETTINGS["max_anchor_seconds"]))
    tmp=cache.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,key=key,maps=maps,fps=fps,anchor_distance=d)
    os.replace(tmp,cache)
    print("Mapped frames:",int(np.isfinite(maps).all(axis=(1,2)).sum()),"/",len(maps))
    return maps,fps,d

def stabilize(players,fps):
    if players.empty:
        return players.assign(Interpolated=pd.Series(dtype=bool))
    raw=players.sort_values(["Player_ID","Frame"]).drop_duplicates(["Player_ID","Frame"]).dropna(subset=["X","Y"])
    result=[]
    gap=max(1,round(.32*fps))
    window=max(1,round(.20*fps)|1)
    for pid,g in raw.groupby("Player_ID"):
        for _,s in g.groupby(g.Frame.diff().gt(gap+1).cumsum()):
            s=s.set_index("Frame").reindex(range(int(s.Frame.min()),int(s.Frame.max())+1))
            s.index.name="Frame"
            s["Interpolated"]=s.X.isna()
            for col in ["X","Y"]:
                s[col]=s[col].interpolate().rolling(window,center=True,min_periods=1).mean()
            s["Player_ID"]=pid
            team=s.Team.mode()
            s["Team"]=team.iloc[0] if len(team) else "Unknown"
            result.append(s.reset_index())
    return (pd.concat(result,ignore_index=True).sort_values(["Frame","Player_ID"])
            if result else raw.assign(Interpolated=False))

def coordinates(force=False, rebuild_ball=False):
    maps,fps,d=load_maps(force)
    players=stabilize(pd.read_csv(cfg.DATA_DIR/"botsort_tracking_data.csv"),fps)
    players.to_csv(cfg.DATA_DIR/"stabilized_player_tracking.csv",index=False)
    from tracker_pipeline import ensure_v3
    ball=ensure_v3(len(maps),rebuild_ball)
    ball["Tracker"]="V3"
    def add(df,x,y,newx,newy):
        values=[]
        for r in df[["Frame",x,y]].itertuples(index=False,name=None):
            i=int(r[0])
            values.append(project(maps[i],r[1],r[2]) if 0<=i<len(maps) and np.isfinite(maps[i]).all() else (np.nan,np.nan))
        df[[newx,newy]]=pd.DataFrame(values,index=df.index,columns=[newx,newy])
        df["Time"]=df["Frame"]/fps
    add(players,"X","Y","X_m","Y_m")
    add(ball,"Ball_X","Ball_Y","Ball_X_m","Ball_Y_m")
    players.to_csv(cfg.DATA_DIR/"player_coordinates_meters.csv",index=False)
    ball.to_csv(cfg.DATA_DIR/"ball_coordinates_meters.csv",index=False)
    pd.DataFrame({"Frame":np.arange(len(maps)),"Mapped":np.isfinite(maps).all(axis=(1,2)),
                  "Seconds_from_anchor":np.where(np.isfinite(d),d/fps,np.nan)}).to_csv(cfg.DATA_DIR/"mapping_quality.csv",index=False)
    print("Coordinate data exported. Camera-flow estimates require visual validation.")
    return players,ball,maps,fps

def field():
    p=np.full((516,775,3),(40,110,40),np.uint8)
    def pt(x,y):return round(x*7+20),round(y*7+20)
    white=(245,245,245)
    for x in range(0,105,21):
        cv.rectangle(p,pt(x,0),pt(x+10.5,68),(45,125,45),-1)
    cv.rectangle(p,pt(0,0),pt(105,68),white,2)
    cv.line(p,pt(52.5,0),pt(52.5,68),white,2)
    cv.circle(p,pt(52.5,34),64,white,2)
    cv.circle(p,pt(52.5,34),2,white,-1)
    for side,d in [(0,1),(105,-1)]:
        for depth,y in [(16.5,13.84),(5.5,24.84),(-2,30.34)]:
            cv.rectangle(p,pt(side,y),pt(side+depth*d,68-y),white,2)
        cv.circle(p,pt(side+11*d,34),3,white,-1)
    return p

def label(image,t,x,y,color=(245,245,245)):
    cv.putText(image,t,(x,y),cv.FONT_HERSHEY_SIMPLEX,.52,color,1,cv.LINE_AA)

def render(players,ball,maps,fps,preview=False):
    groups={int(i):list(g.itertuples()) for i,g in players.groupby("Frame")}
    balls={int(r.Frame):r for r in ball.itertuples()}
    roles=sorted(str(v) for v in players.Team.dropna().unique()
                 if str(v).lower() not in ("unknown","referee","nan"))
    base=field()
    n=len(maps)
    anchors=anchors_from(source_files())
    start=min(anchors) if preview else 0
    end=min(n,start+round(3*fps)) if preview else n
    target=cfg.VIDEO_OUTPUT_DIR/("tactical_preview.mp4" if preview else "full_tactical_replay.mp4")
    temp=target.with_suffix(".partial.mp4")
    v=cv.VideoCapture(str(cfg.VIDEO_PATH))
    v.set(cv.CAP_PROP_POS_FRAMES,start)
    writer=cv.VideoWriter(str(temp),cv.VideoWriter_fourcc(*"mp4v"),fps,(1550,516))
    if not writer.isOpened():
        v.release()
        raise OSError("Cannot create replay video")
    rows=[]
    def draw(p,x,y,c,r,observed=True):
        pos=(round(x*7+20),round(y*7+20))
        cv.circle(p,pos,r+2,(15,15,15),-1)
        cv.circle(p,pos,r,c,-1 if observed else 2)
    try:
        for i in range(start,end):
            ok,f=v.read()
            if not ok:raise OSError(f"Failed reading frame {i}")
            h,w=f.shape[:2]
            scale=min(775/w,436/h)
            sw,sh=max(1,round(w*scale)),max(1,round(h*scale))
            left=np.full((516,775,3),18,np.uint8)
            xx,yy=(775-sw)//2,40+(436-sh)//2
            left[yy:yy+sh,xx:xx+sw]=cv.resize(f,(sw,sh))
            label(left,f"Frame {i} / {n-1}",14,26)
            pitch=base.copy()
            count=0
            state="Missing"
            usable=np.isfinite(maps[i]).all()
            if usable:
                for row in groups.get(i,[]):
                    x,y=row.X_m,row.Y_m
                    if 0<=x<=105 and 0<=y<=68:
                        draw(pitch,x,y,ms.team_color(str(row.Team),roles),7,not bool(row.Interpolated))
                        count+=1
                if i in balls:
                    r=balls[i]
                    x,y=r.Ball_X_m,r.Ball_Y_m
                    if (0<=x<=105 and 0<=y<=68) or ((-2<=x<0 or 105<x<=107) and 30.34<=y<=37.66):
                        observed=r.Status in ("Detected","Recovered","Goal_Recovered")
                        draw(pitch,x,y,(0,255,255) if observed else (0,165,255),5,observed)
                        state=str(r.Status)
                    elif np.isfinite([x,y]).all():
                        state="Outside map"
            else:
                state="Unmapped"
                label(pitch,"Pitch mapping unavailable",255,40)
            if ms.goal_at(i):
                label(left,"GOAL (manual)",550,26,(0,220,255))
            label(left,f"Mapped players: {count} | Ball V3: {state}",14,502)
            for j,role in enumerate(roles[:4]):
                label(pitch,ms.team_name(role),18+j*175,510,ms.team_color(role,roles))
            writer.write(np.hstack((left,pitch)))
            rows.append((i,usable,count,state))
    finally:
        writer.release()
        v.release()
    check=cv.VideoCapture(str(temp))
    written=int(check.get(cv.CAP_PROP_FRAME_COUNT))
    check.release()
    if written!=end-start:raise RuntimeError(f"Exported {written}/{end-start}; original output kept")
    os.replace(temp,target)
    if not preview:
        pd.DataFrame(rows,columns=["Frame","Mapped","Players","BallDisplay"]).to_csv(cfg.DATA_DIR/"full_replay_check.csv",index=False)
    print("Saved:",target,"Frames:",written)

def main(preview=False,export_only=False,force=False):
    p,b,m,f=coordinates(force)
    if not export_only: render(p,b,m,f,preview)
