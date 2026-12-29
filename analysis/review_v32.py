"""Offline comparison of V3 possession candidates. Run from Football-Analytics.
This conservative screen can remove true touches, especially in close-ups.
Suggested ID links are provisional and never change source player IDs.
"""
import argparse
import math
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

def links(players, fps, width):
    # Only compare well-supported track ends separated by a brief gap.
    ends, starts, motion = {}, {}, {}
    def velocity(g):
        z=g[['X','Y']].to_numpy(float)
        return np.median(np.diff(z,axis=0)/np.diff(g.Frame.to_numpy())[:,None],axis=0)
    for pid, g in players.sort_values("Frame").groupby("Player_ID"):
        if len(g)<max(4,round(.2*fps)) or g.Team.nunique()!=1:
            continue
        if str(g.Team.iloc[0]).lower() in {"unknown","referee","nan"}:
            continue
        motion[pid]=(velocity(g.head(4)),velocity(g.tail(4)))
        starts[pid]=g.iloc[0]
        ends[pid]=g.iloc[-1]
    candidates=[]
    by_frame={}
    for pid,b in starts.items():
        by_frame.setdefault(int(b.Frame),[]).append((pid,b))
    for i,a in ends.items():
        for gap in range(1,round(.24*fps)+1):
            for j,b in by_frame.get(int(a.Frame)+gap,[]):
                if i==j or a.Team!=b.Team:
                    continue
                px=math.hypot(a.X-b.X,a.Y-b.Y)
                if px>width*(.006+.035*gap/fps):
                    continue
                m=math.hypot(a.X_m-b.X_m,a.Y_m-b.Y_m)
                if not np.isfinite(m) or m>1+9*gap/fps:
                    continue
                past=motion[i][1]
                future=motion[j][0]
                delta=np.array([b.X-a.X,b.Y-a.Y])
                residual=max(np.linalg.norm(delta-gap*past),np.linalg.norm(delta-gap*future))
                if residual > width*(.007+.025*gap/fps) or np.linalg.norm(past-future)*fps>width*.18:
                    continue
                candidates.append([int(i),int(j),int(a.Frame),int(b.Frame),a.Team,round(px,2),round(m,2),round(residual,2)])
    result=pd.DataFrame(candidates,columns=['Old_ID','New_ID','Last_Frame','First_Frame','Team','Gap_px','Gap_m','Motion_error_px'])
    if len(result):
        result=result[~result.Old_ID.duplicated(False)&~result.New_ID.duplicated(False)].sort_values('First_Frame')
    mapping={}
    for row in result.itertuples():
        mapping[row.New_ID]=mapping.get(row.Old_ID,row.Old_ID)
    return result,mapping

def add_radius(v,d,width):
    # Estimate local px/m from the inverse pitch map along two perpendicular
    # directions. The largest scale limits foreshortening in oblique views.
    scale=np.full(len(v),np.nan)
    file=d/'camera_maps_v2.npz'
    if file.exists():
        with np.load(file,allow_pickle=False) as cache:
            maps=cache['maps']
        valid=v[['Player_ID','X_m','Y_m']].notna().all(axis=1)
        for i in np.flatnonzero(valid):
            if i>=len(maps) or not np.isfinite(maps[i]).all():continue
            try:
                x,y=v.at[i,'X_m'],v.at[i,'Y_m']
                points=np.array([[x,y,1],[x+1,y,1],[x,y+1,1]])
                projected=np.linalg.solve(maps[i],points.T).T
                if np.any(abs(projected[:,2])<1e-8):continue
                xy=projected[:,:2]/projected[:,2,None]
                scale[i]=np.linalg.norm(xy[1:]-xy[0],axis=1).max()
            except np.linalg.LinAlgError:continue
    radius=np.where(np.isfinite(scale),1.35*scale,.02*width)
    radius=radius.clip(.010*width,.031*width)
    source=np.where(np.isfinite(scale),'Pitch scale','Width fallback')
    if 'Height_px' in v:
        size=v.Height_px.to_numpy(dtype=float)
        good=np.isfinite(size)&(size>0)
        radius[good]=.55*radius[good]+.45*.52*size[good]
        source=np.where(good,'Box + local scale',source)
    v['Radius_px']=radius.clip(.010*width,.031*width).round(2)
    v['Radius_source']=source

def review(d, fps, width, n):
    def load(name):
        return pd.read_csv(d/(name+'.csv'))
    p=load('player_coordinates_meters')
    ball=load('ball_coordinates_meters').sort_values('Frame')
    v=load('velocity_possession').sort_values('Frame').reset_index(drop=True)
    events=load('pass_detection')
    if 'Tracker' not in ball or not ball.Tracker.eq('V3').all():
        raise SystemExit('Run the V3 integration on this match first.')
    if any(x.Frame.tolist()!=list(range(n)) for x in (v,ball)) or not np.array_equal(v.Ball_Status,ball.Status):
        raise SystemExit('Mismatched results. Rerun run_match.py for this clip.')
    p=p[~p.Interpolated.astype(str).str.lower().isin(['true','1','1.0'])].dropna(subset=['X','Y','Player_ID'])
    suggestions,mapping=links(p,fps,width)
    v=v.merge(ball[['Frame','Ball_X','Ball_Y']],on='Frame',validate='one_to_one')
    v=v.merge(p[['Frame','Player_ID','X','Y']+(['Height_px'] if 'Height_px' in p else [])],on=['Frame','Player_ID'],how='left',validate='many_to_one')
    v['Suggested_ID']=v.Player_ID.map(lambda i:mapping.get(i,i))
    v['Foot_gap_px']=np.hypot(v.Ball_X-v.X,v.Ball_Y-v.Y)
    add_radius(v,d,width)
    assigned=v.Player_ID.notna()
    # Keep the V3 distance, opponent and relative-velocity tests. Require
    # visual ball evidence and a real player observation, in consecutive frames.
    near=(assigned & v.Ball_Status.isin(['Detected','Recovered','Local_Visual'])
          & v.Foot_gap_px.le(v.Radius_px) & v.Distance_m.le(2.5)
          & v.Relative_Speed_ms.between(0,6))
    change=(near.ne(near.shift()) | v.Suggested_ID.ne(v.Suggested_ID.shift())
            | v.Possession_Team.ne(v.Possession_Team.shift()))
    keep=near & (near.groupby(change.cumsum()).transform('size')>=max(2,round(.08*fps)))
    v['Review_Team']=v.Possession_Team.mask(assigned & ~keep,'Unknown')
    v['Review_ID']=v.Suggested_ID.where(keep)
    v['Review_flag']=np.select([keep,assigned & ~near,assigned],['Supported','Insufficient proximity or evidence','Brief contact'],default='Unassigned')
    # Evidence indices, not probabilities. Require sustained contact first.
    strength=v.Ball_Status.map({'Detected':1.,'Recovered':.85,'Local_Visual':.75}).fillna(0)
    score=(35*(1-v.Foot_gap_px/v.Radius_px).clip(0,1)+
           25*(1-v.Distance_m/2.5).clip(0,1)+20*(1-v.Relative_Speed_ms/6).clip(0,1)+20*strength)
    v['Control_score']=score.where(keep,0).round(1)
    rows=[]
    for e in events.itertuples(index=False):
        a,b=int(e.Start_Frame),int(e.End_Frame)
        sender=mapping.get(e.Passer_ID,e.Passer_ID)
        receiver=mapping.get(e.Receiver_ID,e.Receiver_ID)
        accepted=None
        reason='No sustained reception'
        if sender==receiver:
            reason='Possible track split'
        elif not v.loc[max(0,a-round(.4*fps)):a,'Review_ID'].eq(sender).any():
            reason='Uncertain release'
        else:
            for j in range(b,min(n,b+round(1.25*fps)+1)):
                r=v.iloc[j]
                if r.Possession_Team=='Out of Play' or (pd.notna(r.Player_ID) and r.Suggested_ID!=receiver):
                    reason='Interrupted reception'
                    break
                if r.Review_ID==receiver:
                    accepted=j
                    reason='Supported candidate'
                    break
        release=v.loc[max(0,a-round(.4*fps)):a]
        held=release[release.Review_ID.eq(sender)]
        confidence=0.
        if accepted is not None:
            flight=v.iloc[a:accepted+1]
            visual=flight.Ball_Status.isin(['Detected','Recovered','Local_Visual']).mean()
            confidence=round(.35*held.Control_score.iloc[-1]+.4*v.at[accepted,'Control_score']+25*visual,1)
        row=e._asdict()
        row['Pass_score']=confidence
        row.update(Suggested_passer=sender,Suggested_receiver=receiver,Review=reason,
                   Reception_frame=accepted,Delay_frames=None if accepted is None else accepted-b)
        rows.append(row)
    report=pd.DataFrame(rows,columns=list(events.columns)+['Pass_score','Suggested_passer','Suggested_receiver','Review','Reception_frame','Delay_frames'])
    out=d/'review_v32'
    out.mkdir(exist_ok=True)
    for name,df in [('id_links',suggestions),('possession_review',v),('pass_review',report)]:
        dest=out/(name+'.csv')
        tmp=dest.with_suffix('.tmp')
        df.to_csv(tmp,index=False)
        tmp.replace(dest)
    import json
    summary=dict(links=len(suggestions),v3=int(assigned.sum()),reviewed=int(keep.sum()),
                 candidates=len(events),supported=int(report.Review.eq("Supported candidate").sum()))
    tmp=out/'summary.tmp'
    tmp.write_text(json.dumps(summary),encoding='utf8')
    tmp.replace(out/'summary.json')
    print(d.name,'V3.2 | provisional links',summary['links'],'| supported control frames',summary['reviewed'],
          'of',summary['v3'],'| supported events',summary['supported'],'of',summary['candidates'])
    return report

def main():
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    import config as cfg
    import match_settings
    d=cfg.DATA_DIR
    (d/'review_v32'/'summary.json').unlink(missing_ok=True)
    cap=cv2.VideoCapture(str(cfg.VIDEO_PATH))
    fps,w,n=cap.get(cv2.CAP_PROP_FPS),cap.get(cv2.CAP_PROP_FRAME_WIDTH),int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if not fps>0 or not w>0 or n<=0:raise SystemExit('Cannot open selected clip.')
    review(d,fps,w,n)

if __name__=='__main__':main()
