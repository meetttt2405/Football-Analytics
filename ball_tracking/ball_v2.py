"""Offline challenger. Run from project root: python ball_v2.py --video match.mp4
No changes to V1, dashboard or labels. Only the evaluation reads annotations.
"""
import argparse,csv,json,math,statistics
from pathlib import Path
from collections import deque,Counter
import cv2 as cv
import numpy as np

def read(file):
    with file.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def xy(r):
    try:
        p=float(r['Ball_X']),float(r['Ball_Y'])
        if all(map(math.isfinite,p)):return p
    except (KeyError,TypeError,ValueError):pass

def save(file,rows):
    tmp=file.with_suffix('.tmp')
    with tmp.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    tmp.replace(file)

def flow(a,b,points):
    if not points:return []
    p=np.float32(points).reshape(-1,2)
    opts=dict(winSize=(13,13),maxLevel=2)
    q,ok,e=cv.calcOpticalFlowPyrLK(a,b,p,None,**opts)
    if q is None:return [None]*len(p)
    back,rev,_=cv.calcOpticalFlowPyrLK(b,a,q,None,**opts)
    if back is None:return [None]*len(p)
    h,w=b.shape
    keep=(ok.ravel()>0)&(rev.ravel()>0)&(e.ravel()<15)&(np.linalg.norm(back-p,axis=1)<1.5)
    return [(float(x),float(y)) if good and 0<=x<w and 0<=y<h else None for good,(x,y) in zip(keep,q)]

def improve(clip,raw,final,recovery):
    cap=cv.VideoCapture(str(clip))
    fps=cap.get(cv.CAP_PROP_FPS)
    width=int(cap.get(cv.CAP_PROP_FRAME_WIDTH));height=int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
    n=len(final)
    if not cap.isOpened() or fps<=0 or int(cap.get(cv.CAP_PROP_FRAME_COUNT))!=n:
        raise ValueError('Check clip and CSV frame counts')
    candidates=[[] for _ in final]
    for r in raw+recovery:
        i=int(r['Frame']);p=xy(r)
        if p and 0<=i<n and 0<=p[0]<width and 0<=p[1]<height:candidates[i].append(p)
    # Use unsmoothed observations only with nearby independent temporal support.
    radius=max(2,round(.12*fps))
    def supported(i,p):
        return any(math.dist(p,q)<=width*(.01+1.15*abs(j-i)/fps)
                   for j in range(max(0,i-radius),min(n,i+radius+1)) if j!=i for q in candidates[j])
    out=[]
    def put(i,p,status):
        out[i].update(Ball_X=p[0],Ball_Y=p[1],Status=status)
    last=-n-1
    for i,r in enumerate(final):
        out.append(dict(Frame=i,Time=r.get('Time',i/fps),Ball_X='',Ball_Y='',Status='Missing'))
        s=r['Status'];p=xy(r)
        if s=='Detected':p=xy(raw[i]) or p
        if not p or not(0<=p[0]<width and 0<=p[1]<height):continue
        if s=='Goal_Recovered' or (s in ('Detected','Recovered') and supported(i,p)):
            put(i,p,s);last=i
        elif s=='Predicted' and i-last<=max(1,round(fps*.16)):
            prev=xy(out[i-1])
            if prev and math.dist(prev,p)<width*1.4/fps:put(i,p,s)
    # Track sparse candidates through nearby frames. Limit decoded memory for long clips.
    scale=min(1.,960/width)
    w,h=round(width*scale),round(height*scale)
    history=deque(maxlen=min(40,round(.65*fps)+1))
    paths=[];done=[]
    gap=max(3,round(fps*.32))
    for i in range(n):
        ok,f=cap.read()
        if not ok:raise ValueError(f'Could not decode frame {i}')
        g=cv.cvtColor(f,cv.COLOR_BGR2GRAY)
        if scale<1:g=cv.resize(g,(w,h),interpolation=cv.INTER_AREA)
        if history and paths:
            nxt=flow(history[-1],g,[t['p'][i-1] for t in paths])
            live=[]
            for t,q in zip(paths,nxt):
                if q is None or i-t['start']>fps*5:
                    done.append(t);continue
                t['p'][i]=q
                if any(math.dist(q,(x*scale,y*scale))<=max(3,.006*w) for x,y in candidates[i]):
                    t['hits'].append(i)
                live.append(t)
            paths=live
        history.append(g)
        if not candidates[i]:continue
        sparse=sum(bool(c) for c in candidates[max(0,i-gap):i+gap+1])<=gap
        for x,y in candidates[i]:
            if not sparse and out[i]['Status']!='Missing':continue
            q=x*scale,y*scale
            if len(paths)>=12 or any(math.dist(q,t['p'][i])<.006*w for t in paths):continue
            points={i:q};frames=list(history)
            for j in range(1,len(frames)):
                b=flow(frames[-j],frames[-j-1],[points[i-j+1]])[0]
                if b is None:break
                points[i-j]=b
            paths.append(dict(p=points,start=i,hits=[i]))
    cap.release()
    # Only fill gaps using tracks confirmed at three or more distinct times.
    # Mark unbracketed extensions separately. Never use them as direct detections.
    quality=[0]*n
    for t in done+paths:
        hits=t['hits'];span=hits[-1]-hits[0]
        if len(hits)<3 or span<gap:continue
        for i,q in t['p'].items():
            if i>hits[-1]+round(.2*fps):continue
            inner=hits[0]<=i<=hits[-1]
            rank=span+min(50,len(hits))+(gap if inner else 0)
            if quality[i]>=rank:continue
            if out[i]['Status'] not in ('Missing','Predicted','Flow','Flow_Extended'):
                # Prefer a long corroborated path over a disconnected short detection burst.
                if out[i]['Status']!='Detected' or span<fps or math.dist(xy(out[i]),(q[0]/scale,q[1]/scale))<width*.06:continue
                support=sum(bool(xy(raw[j])) and math.dist(xy(raw[i]),xy(raw[j]))<=width*(.01+.75*abs(j-i)/fps)
                            for j in range(max(0,i-radius),min(n,i+radius+1)))
                if support>=3:continue
            put(i,(q[0]/scale,q[1]/scale),'Flow' if inner else 'Flow_Extended')
            quality[i]=rank
    last_valid=None
    for i,r in enumerate(out):
        point=xy(r)
        if not point:continue
        if last_valid is not None and r['Status'] in ('Flow_Extended','Predicted'):
            delta=i-last_valid
            if delta<=radius and math.dist(xy(out[last_valid]),point)>width*(.01+1.4*delta/fps):
                r.update(Ball_X='',Ball_Y='',Status='Missing')
                continue
        last_valid=i
    return out,width

def audit(path,clip,methods,width):
    a=json.loads(path.read_text(encoding='utf-8-sig'));source=a['source']
    if source[:2]!=[clip.name,clip.stat().st_size] or source[3]!=len(methods['V2']):
        print('Skipped unrelated audit',path.name);return
    if source[2]!=clip.stat().st_mtime_ns:print('Warning: video timestamp differs. Verify this is the same clip.')
    report=[];tol=width*.01
    print(path.name, 'tolerance',round(tol,2),'px')
    for method,rows in methods.items():
        counts=Counter();err=[]
        for k,(kind,x,y) in a['labels'].items():
            r=rows[int(k)];p=xy(r);d=None
            if kind=='skip':result='Skipped'
            elif kind=='absent':result='False' if p else 'Absent'
            elif p is None:result='Missing'
            else:
                d=math.dist(p,(x,y));err.append(d);result='Correct' if d<=tol else 'Misplaced'
            counts[result]+=1
            report.append(dict(Frame=k,Method=method,Label=kind,Status=r.get('Status',''),Result=result,Error_px='' if d is None else round(d,2)))
        num=counts['Correct']+counts['Missing']+counts['Misplaced']
        print(f"{method}: correct {counts['Correct']}/{num}, missing {counts['Missing']}, misplaced {counts['Misplaced']}, false reports {counts['False']}/{counts['False']+counts['Absent']}, median error {round(statistics.median(err),2) if err else 'N/A'} px")
    if report:save(path.with_name(path.stem+'_comparison.csv'),report)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--video',required=True)
    name=p.parse_args().video
    if Path(name).name!=name:p.error('Provide a filename in input_videos')
    clip=Path('input_videos')/name;folder=Path('data')/clip.stem
    raw=read(folder/'ball_tracking_data.csv');final=read(folder/'final_ball_tracking.csv')
    recovery=folder/'ball_recovery_test.csv'
    if not final or any([int(x['Frame']) for x in table]!=list(range(len(final))) for table in (raw,final)):
        raise ValueError('Expected one ordered row per frame in each tracking CSV')
    cv.setNumThreads(2)
    new,w=improve(clip,raw,final,read(recovery) if recovery.exists() else [])
    target=folder/'ball_tracking_v2.csv';save(target,new)
    print('Saved',target,dict(Counter(r['Status'] for r in new)))
    for a in folder.glob('ball_audit_*.json'):audit(a,clip,{'YOLO':raw,'V1':final,'V2':new},w)
if __name__=='__main__':main()
