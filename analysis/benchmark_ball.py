"""Blind, reproducible ball-position audit. Launch from Football-Analytics."""
import argparse, csv, math, random, json, os
from pathlib import Path
import cv2 as cv
import numpy as np

def table(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        rows=csv.DictReader(f)
        if not {'Frame','Ball_X','Ball_Y'}<=set(rows.fieldnames or []):
            raise SystemExit(f'Unexpected columns in {path}')
        result={}
        for row in rows:
            i=int(float(row['Frame']))
            if i in result: raise SystemExit(f'Duplicate frame {i} in {path}')
            result[i]=row
        return result

def score(labels,rows,tol):
    hits=visible=called=absent=false=0
    errors=[]
    for i,(kind,x,y) in labels.items():
        if kind=='skip':continue
        r=rows[i]
        try:a,b=float(r['Ball_X']),float(r['Ball_Y'])
        except (ValueError,TypeError):a=b=float('nan')
        valid=math.isfinite(a) and math.isfinite(b) and r.get('Status')!='Missing'
        if kind=='absent':
            absent+=1
            false+=int(valid)
            continue
        visible+=1
        if valid:
            called+=1
            err=math.hypot(a-x,b-y)
            errors.append(err)
            hits+=int(err<=tol)
    rate=lambda a,b:f'{a}/{b} ({100*a/b:.1f}%)' if b else 'N/A'
    return {'correct / visible':rate(hits,visible),'missing / visible':rate(visible-called,visible),
            'misplaced / visible':rate(called-hits,visible),
            'reported / out of view':rate(false,absent),
            'median error when reported':f'{np.median(errors):.1f} px' if errors else 'N/A'}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video',required=True)
    p.add_argument('--samples',type=int,default=30)
    p.add_argument('--seed',type=int,default=42)
    args=p.parse_args()
    if Path(args.video).name!=args.video or args.samples<1:p.error('Use a filename and a positive sample count')
    clip=Path('input_videos')/args.video
    data=Path('data')/clip.stem
    if not clip.is_file():raise SystemExit('Run from Football-Analytics and check the video filename.')
    methods={}
    for method,name in [('Raw YOLO','ball_tracking_data.csv'),('V1','final_ball_tracking.csv'),('V3','ball_tracking_v3.csv')]:
        if not (data/name).is_file():raise SystemExit(f'Missing {data/name}. Process this clip first.')
        methods[method]=table(data/name)
    cap=cv.VideoCapture(str(clip))
    n=int(cap.get(cv.CAP_PROP_FRAME_COUNT))
    if n<1:raise SystemExit('Cannot read clip')
    if any(set(rows)!=set(range(n)) for rows in methods.values()):
        raise SystemExit('Both CSVs must have one row per video frame, starting at zero. Check for incomplete runs.')
    count=min(n,args.samples)
    rng=random.Random(args.seed)
    ids=[rng.randrange(j*n//count,(j+1)*n//count) for j in range(count)]
    key=f'ball_audit_{count}_{args.seed}'
    path=data/(key+'.json')
    meta=[clip.name,clip.stat().st_size,clip.stat().st_mtime_ns,n,ids]
    labels={}
    if path.exists():
        old=json.loads(path.read_text())
        if old['source']!=meta:raise SystemExit('Clip changed. Use a new video filename.')
        labels={int(i):v for i,v in old['labels'].items()}
    def save():
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(dict(source=meta,labels=labels),indent=2))
        os.replace(tmp,path)
    width=int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
    # Exploratory tolerance: 1% of frame width, not an official benchmark.
    tol=width/100
    title='Ball audit'
    j=next((k for k,i in enumerate(ids) if i not in labels),count)
    try:
        if j<count:
            cv.namedWindow(title,cv.WINDOW_AUTOSIZE)
        while j<count:
            i=ids[j]
            cap.set(cv.CAP_PROP_POS_FRAMES,i)
            ok,frame=cap.read()
            if not ok:raise SystemExit(f'Cannot read frame {i}')
            h,w=frame.shape[:2]
            scale=min(1120/w,580/h)
            dw,dh=round(w*scale),round(h*scale)
            view=cv.resize(frame,(dw,dh))
            view=cv.copyMakeBorder(view,56,0,0,0,cv.BORDER_CONSTANT,value=(31,32,31))
            for y,msg in [(20,f'{j+1}/{count}   Frame {i}    Click ball centre to save and advance'),
                          (44,'O out of view   S unsure/hidden   B back   Q save & quit')]:
                cv.putText(view,msg,(8,y),cv.FONT_HERSHEY_SIMPLEX,min(.55,dw/1100), (245,245,245),1,cv.LINE_AA)
            pick=[]
            def click(event,x,y,flags,param):
                if event==cv.EVENT_LBUTTONDOWN and 0<=x<dw and 56<=y<dh+56:
                    pick.append(['visible',(x+.5)*w/dw-.5,(y-56+.5)*h/dh-.5])
            cv.setMouseCallback(title,click)
            cv.imshow(title,view)
            back=False
            while not pick:
                k=cv.waitKey(30)&255
                if k in (27,ord('q')) or cv.getWindowProperty(title,cv.WND_PROP_VISIBLE)<1:
                    save()
                    print('Paused. Repeat the command to resume.')
                    return
                if k==ord('b'):
                    j=max(0,j-1)
                    back=True
                    break
                if k in (ord('s'),ord('o')):pick.append(['skip' if k==ord('s') else 'absent',None,None])
            if back:continue
            labels[i]=pick[0]
            save()
            j+=1
    finally:
        cap.release()
        cv.destroyAllWindows()
    report=[f'{count} samples | tolerance {tol:.1f} px | skipped {sum(v[0]=="skip" for v in labels.values())}']
    for name,rows in methods.items():
        report.append(name)
        report.extend(f'  {k}: {v}' for k,v in score(labels,rows,tol).items())
    message='\n'.join(report)
    print(message)
    (data/(key+'.txt')).write_text(message,encoding='utf-8')
if __name__=='__main__':main()
