import os
os.environ['OPENCV_FFMPEG_THREADS']='1'
import cv2 as cv, numpy as np, pandas as pd
from pathlib import Path
cv.setNumThreads(2)

def detect(frame,H,prior,people):
    h,w=frame.shape[:2]
    scale=w/1920
    # Green background and local bright peaks, evaluated at native resolution.
    g=cv.extractChannel(frame,1)
    l=cv.GaussianBlur(g,(3,3),.8)
    diff=cv.subtract(l,cv.blur(l,(15,15)))
    pt=cv.findNonZero((diff==cv.dilate(diff,np.ones((5,5),np.uint8))).astype('uint8') * (diff>19))
    if pt is None:return np.empty((0,7))
    x,y=pt.reshape(-1,2).T
    good=(x>22)&(x<w-22)&(y>22)&(y<h-22)
    x,y=x[good],y[good]
    if not len(x):return np.empty((0,7))
    met=cv.perspectiveTransform(np.float64(np.c_[x,y])[:,None],H).reshape(-1,2)
    good=(met[:,0]>-1)&(met[:,0]<106)&(met[:,1]>-1)&(met[:,1]<69)
    x,y,met=x[good],y[good],met[good]
    if not len(x):return np.empty((0,7))
    angles=np.arange(16)*np.pi/8
    def ring(r):
        dx,dy=np.rint(r*np.array([np.cos(angles),np.sin(angles)])).astype(int)
        return frame[y[:,None]+dy,x[:,None]+dx].astype(np.float32)
    outer=ring(np.clip(round(10*scale),7,17))
    def grass(a):
        b,g,r=a.transpose(2,0,1)
        return (g>r+5)&(g>b+15)
    turf=grass(outer).mean(1)
    peak=l[y,x].astype(float)
    near=ring(np.clip(round(5*scale),4,8))
    con=peak[:,None]-near[:,:,1]
    isolation=np.sort(con,axis=1)[:,3]
    inner=ring(max(1,min(3,round(2*scale))))[:,:,1].mean(1)
    contrast=peak-outer[:,:,1].mean(1)
    score=.4*np.clip(isolation/55,0,1)+.25*np.clip(contrast/65,0,1)+.35*turf
    score-=np.maximum(0,.90-turf)*1.6
    score-=np.clip((peak-inner-26)/45,0,.35)
    score-=np.clip((162-peak)/70,0,.5)
    # A line continues through the peak on both sides. A ball normally does not.
    for samples,weight in [(near,.55),(outer,.40)]:
        margin=peak[:,None]-samples[:,:,1]
        axis=np.maximum(margin[:,:8],margin[:,8:]).min(1)
        score-=weight*np.clip((40-axis)/40,0,1)
    score-=.45*np.clip((32-np.sort(con,axis=1)[:,1])/40,0,1)
    # Penalize bright boots with other bright clothing directly above.
    clutter=np.zeros(len(x))
    reference=np.median(outer[:,:,1],axis=1)
    for dy in [-16,-11,-8,0,8,11,16]:
        for dx in [-12,-8,-4,0,4,8,12]:
            if abs(dx)<8 and abs(dy)<8:continue
            clutter+=(abs(l[y+dy,x+dx].astype(float)-reference)>33)
    score-=np.minimum(.65,.057*clutter)
    score+=.28*np.clip((18-outer[:,:,1].std(1))/18,0,1)
    if len(prior):
        dist=np.linalg.norm(np.c_[x,y][:,None]-prior,axis=2).min(axis=1)
        score+=.55*(dist<max(5,8*scale))
    if len(people):
        dx=x[:,None]-people[:,0]; dy=y[:,None]-people[:,1]
        height=people[:,2]
        score-=.7*((abs(dx)<.24*height)&(dy<-.27*height)&(dy>-1.15*height)).any(1)
    idx=np.argsort(-score)[:100]
    idx=idx[(score[idx]>.38)&(turf[idx]>.47)&(contrast[idx]>18)]
    chosen=[]
    for j in idx:
        if all((x[k]-x[j])**2+(y[k]-y[j])**2>36 for k in chosen):chosen.append(j)
        if len(chosen)>=24:break
    return np.column_stack([x,y,met,score,turf,contrast])[chosen]

def extract(clip,d):
    cap=cv.VideoCapture(str(clip),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,1])
    with np.load(d/'camera_maps_v2.npz',allow_pickle=False) as data:maps=data['maps']
    raw=pd.concat([pd.read_csv(d/x) for x in ('ball_tracking_data.csv','ball_recovery_test.csv') if (d/x).exists()]).dropna(subset=['Ball_X','Ball_Y'])
    prior={k:g[['Ball_X','Ball_Y']].to_numpy() for k,g in raw.groupby('Frame')}
    players=pd.read_csv(d/'stabilized_player_tracking.csv')
    if 'Height_px' not in players:players['Height_px']=0
    groups={k:g[['X','Y','Height_px']].fillna(0).to_numpy() for k,g in players.groupby('Frame')}
    out=[]
    colors=[]
    for i,H in enumerate(maps):
        ok,frame=cap.read()
        if not ok:raise ValueError(f'Decode stopped at {i}')
        if i%100==0:print('Scanning frame',i,flush=True)
        out.append(detect(frame,H,prior.get(i,[]),groups.get(i,[])) if np.isfinite(H).all() else np.empty((0,7)))
        pts=out[-1]
        x,y=pts[:,:2].astype(int).T
        colors.append(frame[y,x].astype(float))
    # Learn a typical appearance from strong peaks, with a soft penalty for outliers.
    pixels=np.vstack(colors)
    good=np.vstack(out)[:,4]>1.10
    if good.sum()>=40:
        center=np.median(pixels[good],axis=0)
        spread=np.maximum(17,1.4826*np.median(abs(pixels[good]-center),axis=0))
        for pts,col in zip(out,colors):
            deviation=np.linalg.norm((col-center)/spread,axis=1)
            pts[:,4]-=.65*np.clip((deviation-2.8)/2,0,1)
    if cap.grab():raise ValueError('More frames than camera maps. Regenerate maps.')
    cap.release()
    return out
