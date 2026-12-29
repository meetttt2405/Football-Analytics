"""Independent player review using the original footage and saved pitch geometry."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','OPENCV_FFMPEG_THREADS'):
    os.environ[key]='1'
import cv2 as cv,numpy as np
import argparse,csv,json,math,sys
from collections import Counter,defaultdict
from pathlib import Path
cv.setNumThreads(1)

def project(H,x,y):
    a,b,c=H@np.array([x,y,1.])
    if abs(c)<1e-8:return np.nan,np.nan
    return a/c,b/c

def analyse(im,H,old):
    h,w=im.shape[:2]
    scale=min(1.,1280/w)
    img=cv.resize(im,None,fx=scale,fy=scale,interpolation=cv.INTER_AREA)
    sh,sw=img.shape[:2]
    blur=cv.blur(img,(27,27))
    dist=cv.absdiff(img,blur)
    fg=cv.max(cv.extractChannel(dist,1),cv.extractChannel(dist,2))
    fg=cv.threshold(fg,38,255,cv.THRESH_BINARY)[1]
    fg=cv.morphologyEx(fg,cv.MORPH_OPEN,cv.getStructuringElement(cv.MORPH_ELLIPSE,(5,5)))
    fg=cv.morphologyEx(fg,cv.MORPH_CLOSE,np.ones((9,3),np.uint8))
    boxes=[]
    stats=cv.connectedComponentsWithStats(fg,8)[2][1:,:4]
    for x,y,b,t in stats[(stats[:,3]>=7)&(stats[:,2]>=4)].tolist():
        if t<7 or t>sh*.24 or b>t*1.35 or b<4:continue
        ht=max(t*1.12,min(b*3.7,t*2.7))
        boxes.append(((x+b/2)/scale,(y+.5*t+.71*ht)/scale,ht/scale,'Visual'))
    result=[]
    for x,y,height,src in old+boxes:
        if height<10 or height>h*.35:continue
        X,Y=project(H,x,y)
        if not (0<=X<=105 and 0<=Y<=68):continue
        u,v,L=round(x*scale),round(y*scale),round(height*scale)
        if L<7 or v-L<0 or v>=sh or u<.65*L or u>=sw-.65*L:continue
        l=max(2,round(.23*L));r=round(.6*L)
        sides=np.concatenate([img[v-L:v:2,u-r:u-l:2],img[v-L:v:2,u+l:u+r:2]],1).reshape(-1,3).astype(float)
        grass=(sides[:,1]>sides[:,0]+10)&(sides[:,1]>sides[:,2]+2)
        if grass.mean()<.65:continue
        bg=np.median(sides[grass],0)
        k=max(1,round(.105*L))
        chest=img[v-round(.82*L):v-round(.48*L),u-k:u+k+1].reshape(-1,3).astype(float)
        keep=np.linalg.norm(chest-bg,axis=1)>max(35,np.median(np.linalg.norm(sides[grass]-bg,axis=1))*3)
        if src=='Visual' and keep.mean()<.27:continue
        if src=='Visual':
            # Look for a head or shorts darker than the local grass. Reject field paint.
            patch=img[max(0,v-L-L//5):min(v+L//4,sh),u-k-2:u+k+3,1]
            if np.count_nonzero(patch < bg[1]-27)<max(3,.012*patch.size):continue
            if min(np.mean(grass.reshape(-1,2*((r-l+1)//2))[:max(1,L//6)]),grass.mean())<.4:continue
        color=np.median(chest[keep],0) if keep.mean()>.14 else np.full(3,np.nan)
        if any(abs(x-q[0])<max(height,q[2])*.24 and abs(y-.6*height-q[1]+.6*q[2])<max(height,q[2])*.45 for q in result):continue
        result.append([x,y,height,X,Y,src,*color])
    return result

def video(path):
    cap=cv.VideoCapture(str(path),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,1])
    if not cap.isOpened():raise RuntimeError('Could not open MP4')
    return cap

def scan(path,d,maps):
    orig=defaultdict(list)
    with open(d/'botsort_tracking_data.csv',encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            orig[int(r['Frame'])].append((float(r['X']),float(r['Y']),float(r['Height_px']),'Box'))
    cap=video(path)
    frames=[]
    for i,H in enumerate(maps):
        ok,im=cap.read()
        if not ok:raise RuntimeError(f'Video stopped at frame {i}. Close other apps and retry.')
        if i%100==0: print('Player scan',i,'/',len(maps),flush=True)
        frames.append(analyse(im,H,orig[i]) if np.isfinite(H).all() else [])
    if cap.grab():raise RuntimeError('Camera maps end before video')
    cap.release()
    return frames

def classify(frames):
    sample=np.asarray([q[6:] for frame in frames[::max(1,len(frames)//500)] for q in frame if np.isfinite(q[6])],np.float32)
    if len(sample)<12: return None
    cv.setRNGSeed(17)
    _,labels,centers=cv.kmeans(sample,2,None,(3,40,.1),6,cv.KMEANS_PP_CENTERS)
    if np.linalg.norm(centers[0]-centers[1])<48 or np.bincount(labels.ravel()).min()<len(sample)*.05:return None
    return centers[np.argsort(centers.mean(axis=1))]

def tracks(frames,fps,centers):
    from scipy.optimize import linear_sum_assignment
    live={}
    history=defaultdict(list)
    seq=0
    for i,rows in enumerate(frames):
        live={k:v for k,v in live.items() if i-v[0]<=max(3,round(.32*fps))}
        if not rows: continue
        colors=np.array([q[6:] for q in rows])
        xy=np.array([q[3:5] for q in rows])
        heights=np.array([q[2] for q in rows])
        matches={}
        if live:
            keys=list(live)
            last,pos,velocity,shade,size=map(np.asarray,zip(*live.values()))
            dt=(i-last)[:,None]/fps
            expected=pos+velocity*dt
            dist=np.linalg.norm(expected[:,None,:]-xy[None,:,:],axis=2)
            diff=np.nan_to_num(np.linalg.norm(shade[:,None,:]-colors[None,:,:],axis=2),nan=45.)
            ratio=np.abs(np.log(size[:,None]/heights[None,:]))
            cost=dist/(1.6+dt*8)+diff/190+.34*ratio+.22*dt
            cost[(dist>1.6+dt*11)|(diff>125)|(ratio>1.)]=5
            a,b=linear_sum_assignment(np.column_stack([cost,np.full((len(keys),len(keys)),1.13)]))
            matches={col:keys[row] for row,col in zip(a,b) if col<len(rows)}
        for j,q in enumerate(rows):
            color=colors[j]
            if j in matches:
                key=matches[j]
                old,p,v,c,h=live[key]
                change=(xy[j]-p)*fps/(i-old)
                speed=np.linalg.norm(change)
                vel=.68*v+.32*change*min(1,10/max(speed,.01))
                if np.isfinite(c[0]):color=.8*c+.2*color if np.isfinite(color[0]) else c
            else:
                seq+=1
                key=seq
                vel=np.zeros(2)
            live[key]=(i,xy[j],vel,color,q[2])
            history[key].append((i,q))
    output=defaultdict(list)
    for key,items in history.items():
        samples=[q[6:] for _,q in items if np.isfinite(q[6])]
        if len(items)<max(3,round(.13*fps)):continue
        if all(q[5]=='Visual' for _,q in items) and len(items)<max(4,round(.20*fps)):continue
        team='Unknown'
        if centers is not None and len(samples)>=2:
            errors=np.linalg.norm(np.median(samples,axis=0)-centers,axis=1)
            if errors.min()<78 and abs(errors[0]-errors[1])>22:
                team='Kit '+str(1+errors.argmin())
        for i,q in items:
            output[i].append((key,team,*q[:6]))
    return output

def render(path,dest,rows,centers,fps,n):
    cap=video(path)
    w,h=int(cap.get(3)),int(cap.get(4))
    W=1280
    H=2*round(h*W/w/2)
    tmp=dest.with_name('rendering.mp4')
    writer=cv.VideoWriter(str(tmp),cv.VideoWriter_fourcc(*'mp4v'),fps,(W,H+58))
    if not writer.isOpened():raise RuntimeError('Cannot create video')
    palette={'Unknown':(175,175,175),'Kit 1':(105,96,255),'Kit 2':(247,224,66)}
    if centers is not None:
        palette.update({'Kit '+str(k+1):tuple(map(int,c)) for k,c in enumerate(centers)})
    try:
        for i in range(n):
            ok,im=cap.read()
            if not ok:raise RuntimeError(f'Review interrupted at frame {i}')
            out=cv.copyMakeBorder(cv.resize(im,(W,H),interpolation=cv.INTER_AREA),58,0,0,0,cv.BORDER_CONSTANT,value=(28,22,22))
            counts=Counter()
            for key,team,x,y,height,X,Y,src in rows.get(i,[]):
                counts[team]+=1
                color=palette[team]
                pos=(round(x*W/w),58+round(y*H/h))
                rad=max(5,round(.20*height*H/h))
                for c,t in [((18,18,18),5),(color,2)]:
                    cv.ellipse(out,pos,(rad,max(3,rad//3)),0,0,360,c,t,cv.LINE_AA)
                    cv.putText(out,str(key),(pos[0]-8,pos[1]-round(height*H/h)-3),0,.5,(10,10,10) if t==5 else (255,255,255),3 if t==5 else 1,cv.LINE_AA)
            cv.putText(out,'TOUCHLINE   /   PLAYER REVIEW     '+str(i+1)+' of '+str(n),(20,36),0,.66,(240,242,250),1,cv.LINE_AA)
            for k,team in enumerate(['Kit 1','Kit 2','Unknown']):
                x=650+195*k
                cv.circle(out,(x,29),9,palette[team],-1,cv.LINE_AA)
                cv.putText(out,f'{team}   {counts[team]}',(x+19,36),0,.61,(235,235,235),1,cv.LINE_AA)
            writer.write(out)
            if i%250==0:print('Rendering',i,flush=True)
    finally:
        writer.release()
        cap.release()
    cap=video(tmp)
    length=int(cap.get(7))
    cap.release()
    if length!=n:raise RuntimeError('Incomplete review video')
    tmp.replace(dest)

def export(path,d,frames,fps,nopreview=False):
    centers=classify(frames)
    rows=tracks(frames,fps,centers)
    n=len(frames)
    root=d/'review_players_v4'
    root.mkdir(exist_ok=True)
    before=Counter()
    seen=defaultdict(set)
    if (d/'player_coordinates_meters.csv').exists():
        with (d/'player_coordinates_meters.csv').open(encoding='utf-8-sig') as f:
            for q in csv.DictReader(f):
                if 0<=float(q['X_m'] or 'nan')<=105 and 0<=float(q['Y_m'] or 'nan')<=68:
                    before[q['Team']]+=1
                    seen[int(q['Frame'])].add(q['Team'])
    after=Counter()
    source=Counter()
    ids=set()
    both=0
    with (root/'player_candidates.csv').open('w',newline='') as f,(root/'frame_counts.csv').open('w',newline='') as g:
        a,b=csv.writer(f),csv.writer(g)
        a.writerow('Frame Time Player_ID Kit X Y Height_px X_m Y_m Source'.split())
        b.writerow(['Frame','Kit 1','Kit 2','Unknown'])
        for i in range(n):
            counts=Counter()
            for key,team,x,y,height,X,Y,src in rows.get(i,[]):
                a.writerow([i,round(i/fps,5),key,team,*[round(z,3) for z in (x,y,height,X,Y)],src])
                counts[team]+=1
                source[src]+=1
                ids.add(key)
            after.update(counts)
            both+=int(counts['Kit 1']>0 and counts['Kit 2']>0)
            b.writerow([i,counts['Kit 1'],counts['Kit 2'],counts['Unknown']])
    summary={'frames':n,'previous_on_pitch_rows':dict(before),'previous_frames_with_two_labels':sum(len(v)>=2 for v in seen.values()),
             'candidate_rows':dict(after),'frames_with_both_kits':both,'track_segments':len(ids),'sources':dict(source),
             'estimated_RGB':centers[:,::-1].round().astype(int).tolist() if centers is not None else [],
             'note':'Kit 1 is the darker group. IDs represent temporary tracks. Visual positions are estimates. Counts measure coverage only.'}
    (root/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    print('Previous on-pitch rows',dict(before))
    print('Player V4',dict(after),'Both kits',both,'/',n,flush=True)
    print('Review data',root,flush=True)
    if not nopreview:
        dest=Path('outputs')/path.stem/'videos'/'player_review_v4.mp4'
        dest.parent.mkdir(parents=True,exist_ok=True)
        render(path,dest,rows,centers,fps,n)
        print('Saved',dest)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video',required=True)
    parser.add_argument('--no-preview',action='store_true')
    args=parser.parse_args()
    path=Path('input_videos')/Path(args.video).name
    d=Path('data')/path.stem
    for item in (path,d/'camera_maps_v2.npz',d/'botsort_tracking_data.csv'):
        if not item.is_file():sys.exit(f'Missing {item}. Use the project folder and a previously processed video.')
    if (d/'match.json').is_file():
        cfg=json.loads((d/'match.json').read_text(encoding='utf-8-sig'))
        if cfg.get('source_size',path.stat().st_size)!=path.stat().st_size:sys.exit('Video and calibration appear to come from different runs.')
    cap=video(path)
    fps=cap.get(5)
    cap.release()
    with np.load(d/'camera_maps_v2.npz',allow_pickle=False) as z:
        maps=z['maps']
        if not 0<fps<500 or ('fps' in z and abs(float(z['fps'].item())-fps)>.1):sys.exit('FPS mismatch. Check calibration.')
    if maps.ndim!=3 or maps.shape[1:]!=(3,3) or len(maps)==0:sys.exit('Invalid camera maps')
    frames=scan(path,d,maps)
    export(path,d,frames,fps,args.no_preview)
if __name__=='__main__':main()
