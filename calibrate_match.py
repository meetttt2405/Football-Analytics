"""Assisted calibration for the selected video. S saves an anchor; Q finishes."""
import cv2 as cv
import numpy as np
from pathlib import Path
import os, json, tempfile
import config as cfg
from match_geometry import field, project

# Independent implementation informed by Pitch Replay's calibration walkthrough:
# https://github.com/Sujar-Henry/pitch-replay
from match_geometry import motion, mask_for

def project_marks(H,marks,w,h):
    inv=np.linalg.inv(H)
    result=[]
    for pt in marks:
        x,y=project(inv,*pt)
        if 0<=x<w and 0<=y<h:
            den=H[2]@[x,y,1.]
            if abs(den)>1e-9 and np.linalg.det(H)/den**3>0:
                result.append(((float(x),float(y)),pt))
    return result

def fit(pairs,w,h):
    if len(pairs)<4:raise ValueError("Need at least 4 confirmed pairs on this frame")
    a,b=(np.float64(x) for x in zip(*pairs))
    def area(x):
        return cv.contourArea(cv.convexHull(x.astype(np.float32)))
    if area(a)<.003*w*h or area(b)<8:raise ValueError("Spread the landmarks across more of the pitch")
    H,m=cv.findHomography(a,b,cv.RANSAC,2)
    if H is None or not np.isfinite(H).all() or np.linalg.matrix_rank(H)<3 or m.sum()<min(len(a),5) or m.mean()<.70:
        raise ValueError("Inconsistent pairs. Correct the points before saving")
    z=a@H[2,:2]+H[2,2]
    if np.any(abs(z)<1e-8) or np.any(np.linalg.det(H)/z**3<=0):
        raise ValueError("Reflected or unstable mapping. Check left/right and near/far sides")
    errors=[]
    if len(a)>4:
        for j in range(len(a)):
            keep=np.arange(len(a))!=j
            K,_=cv.findHomography(a[keep],b[keep],0)
            if K is None or np.linalg.matrix_rank(K)<3:continue
            xy=project(K,*a[j])
            e=float(np.linalg.norm(b[j]-xy))
            if np.isfinite(e):errors.append((e,j+1))
    diagnostic="Fit error unknown - verify lines"
    if errors:
        rmse=float(np.sqrt(np.mean([e*e for e,j in errors])))
        if rmse>3:raise ValueError(f"Leave-one-out error {rmse:.1f} m. Recheck pair {max(errors)[1]} and nearby points")
        diagnostic=f"Cross-check {rmse:.2f} m ({len(errors)}/{len(a)} tests)"
    return H,diagnostic

def propagate(video,start,end,H,progress):
    # Process in chronological order even when seeking backwards. M maps new to old.
    lo,hi=sorted((start,end))
    v=cv.VideoCapture(str(video))
    try:
        v.set(cv.CAP_PROP_POS_FRAMES,lo)
        T=np.eye(3)
        prev=None
        for i in range(lo,hi+1):
            ok,frame=v.read()
            if not ok:raise ValueError("Could not read video")
            h,w=frame.shape[:2]
            if w>960:frame=cv.resize(frame,(960,round(h*960/w)),interpolation=cv.INTER_AREA)
            gray=cv.cvtColor(frame,cv.COLOR_BGR2GRAY)
            if prev is not None:
                M=motion(prev,gray,mask)
                if M is None:raise ValueError(f"Unreliable motion at frame {i}. Try a closer frame or click manually")
                T=T@M
                if not np.isfinite(T).all() or abs(T[2,2])<1e-9:raise ValueError("Unstable camera movement")
                T/=T[2,2]
            prev,mask=gray,mask_for(frame)
            if (i-lo)%10==0:progress(i-lo,hi-lo)
        scale=np.diag([gray.shape[1]/w,gray.shape[0]/h,1.])
        T=np.linalg.inv(scale)@T@scale
        return H@(T if start<=end else np.linalg.inv(T))
    finally:v.release()

def overlay(source,H,scale,ox,oy,sw,sh):
    inv=np.linalg.inv(H)
    lines=[[(0,0),(105,0),(105,68),(0,68),(0,0)],[(52.5,0),(52.5,68)]]
    for x,d in [(0,1),(105,-1)]:
        for r,y in [(16.5,13.84),(5.5,24.84)]:
            lines.append([(x,y),(x+d*r,y),(x+d*r,68-y),(x,68-y)])
    t=np.linspace(0,2*np.pi,100)
    lines.append(list(zip(52.5+9.15*np.cos(t),34+9.15*np.sin(t))))
    layer=source.copy()
    for line in lines:
        for a,b in zip(line,line[1:]):
            p,q=inv@[*a,1],inv@[*b,1]
            # Clip at the projective horizon.
            if np.linalg.det(inv)<0:p,q=-p,-q
            if max(p[2],q[2])<=1e-7:continue
            if p[2]<=1e-7:p=p+(q-p)*(1e-7-p[2])/(q[2]-p[2])
            if q[2]<=1e-7:q=q+(p-q)*(1e-7-q[2])/(p[2]-q[2])
            def pixel(v):return tuple(np.clip(v[:2]/v[2]*scale+[ox,oy],-1e6,1e6).astype(int))
            ok,u,v=cv.clipLine((ox,oy,sw,sh),pixel(p),pixel(q))
            if ok:cv.line(layer,u,v,(255,220,30),2,cv.LINE_AA)
    cv.addWeighted(layer,.65,source,.35,0,source)

def main():
    v=cv.VideoCapture(str(cfg.VIDEO_PATH))
    n=int(v.get(cv.CAP_PROP_FRAME_COUNT))
    if not v.isOpened() or n<=0:raise OSError("Cannot open video")
    name="Pitch calibration"
    cv.namedWindow(name,cv.WINDOW_NORMAL)
    cv.resizeWindow(name,1280,600)
    # Standard full-size pitch diagram, same origin as exported data.
    marks=[]
    for side,d in [(0,1),(105,-1)]:
        marks.extend([(side,0),(side,68),(side,13.84),(side,54.16),
                      (side,24.84),(side,43.16),(side,30.34),(side,37.66),
                      (side+16.5*d,13.84),(side+16.5*d,54.16),
                      (side+5.5*d,24.84),(side+5.5*d,43.16),(side+11*d,34)])
    marks.extend([(52.5,0),(52.5,68),(52.5,34),(52.5,24.85),(52.5,43.15),(43.35,34),(61.65,34)])
    diagram=field()
    dw,dh=775,516
    iw,ih=900,516
    cfg.DATA_DIR.mkdir(exist_ok=True,parents=True)
    session=cfg.DATA_DIR/"calibration_edits.json"
    video=Path(cfg.VIDEO_PATH)
    signature=[video.name,video.stat().st_size,n]
    edits={}
    if session.exists():
        state=json.loads(session.read_text(encoding="utf-8"))
        if state["video"]!=signature:
            raise ValueError("Different clip. Use a unique video filename.")
        edits=state["frames"]
    saved={}
    for f in cfg.DATA_DIR.glob("pitch_calibration*.npz"):
        with np.load(f,allow_pickle=False) as d:
            num=int(d["frame"].item())
            saved[num]=f
            if "image_points" in d and "pitch_points" in d:
                edits.setdefault(str(num),dict(pairs=list(zip(d["image_points"].tolist(),d["pitch_points"].tolist())),pending=None,dirty=False,assisted=bool(d["assisted"]) if "assisted" in d else False))
    def persist(dirty=True):
        if current<0:return
        edits[str(current)]={"pairs":list(points),"pending":pending,"dirty":dirty,"suggestions":guesses,"assisted":assisted}
        with tempfile.NamedTemporaryFile(mode="w",dir=cfg.DATA_DIR,encoding="utf-8",delete=False) as f:
            json.dump({"video":signature,"frames":edits},f)
        os.replace(f.name,session)
    def jump(step):
        choices=sorted(set(saved)|{int(k) for k,r in edits.items() if r["pairs"] or r["pending"] or r.get("suggestions")})
        options=[i for i in choices if (i-current)*step>0]
        if options:cv.setTrackbarPos("Frame",name,min(options,key=lambda x:abs(x-current)))
    fps=v.get(cv.CAP_PROP_FPS) or 25
    step=max(1,round(4*fps))
    suggest_at=None
    preview=True
    points=[]
    guesses=[]
    working=False
    assisted=False
    current=-1
    last_fit=None
    last_key=None
    pending=None
    message="Click source landmark, then matching yellow point in diagram"
    offset=(0,0);scale=1.
    def click(event,x,y,flags,param):
        nonlocal pending,message
        if working or current<0:return
        if event==cv.EVENT_RBUTTONDOWN and x<iw:
            allpts=points+guesses
            if allpts:
                d=[np.hypot(a[0]*scale+offset[0]-x,a[1]*scale+offset[1]-y) for a,b in allpts]
                j=int(np.argmin(d))
                if d[j]<=17:
                    if j<len(points):points.pop(j)
                    else:guesses.pop(j-len(points))
                    pending=None
                    persist()
                    message="Point removed. Re-click video then diagram to replace."
            return
        if event!=cv.EVENT_LBUTTONDOWN:return
        if x<iw and offset[0]<=x<offset[0]+sw and offset[1]<=y<offset[1]+sh:
            pending=((x-offset[0])/scale,(y-offset[1])/scale)
            persist()
            message="Now click corresponding pitch landmark"
        elif x>=iw and pending is not None:
            xy=np.array([(x-iw-20)/7,(y-20)/7])
            distances=np.linalg.norm(np.asarray(marks)-xy,axis=1)
            i=int(distances.argmin())
            if distances[i]>2:
                message="Click closer to a yellow landmark"
                return
            if any(p[1]==marks[i] for p in points):
                message="Landmark already used; press U to undo"
                return
            guesses[:]=[p for p in guesses if p[1]!=marks[i]]
            points.append((pending,marks[i]));pending=None
            persist()
            message=f"{len(points)} pairs. Choose 5-6 spread-out landmarks, S saves."
    cv.setMouseCallback(name,click)
    cv.createTrackbar("Frame",name,0,max(1,n-1),lambda _:None)
    current=-1
    try:
        while True:
            i=min(n-1,cv.getTrackbarPos("Frame",name))
            if i!=current:
                v.set(cv.CAP_PROP_POS_FRAMES,i)
                ok,img=v.read()
                if not ok:break
                current=i
                entry=edits.get(str(i),{})
                assisted=entry.get("assisted",False)
                points=[(tuple(a),tuple(b)) for a,b in entry.get("pairs",[])]
                pending=entry.get("pending")
                guesses=[(tuple(a),tuple(b)) for a,b in entry.get("suggestions",[])]
                last_key=None
                if entry.get("dirty"):message="Draft restored. Finish pairs and press S to validate."
                elif i in saved and points:message="Saved mapping and points restored."
                elif i in saved:message="Older mapping saved. Original clicks unavailable. Re-click only to replace it."
                else:message="New frame. Click video then matching yellow point. [ and ] revisit edited frames."
            h,w=img.shape[:2];scale=min(iw/w,ih/h)
            sw,sh=round(w*scale),round(h*scale)
            offset=((iw-sw)//2,(ih-sh)//2)
            source=np.full((ih,iw,3),18,np.uint8)
            ox,oy=offset
            source[oy:oy+sh,ox:ox+sw]=cv.resize(img,(sw,sh))
            if suggest_at==i:
                suggest_at=None
                if i in saved or points or guesses or pending:
                    message="Existing frame restored. No edits overwritten."
                elif saved:
                    anchor=min(saved,key=lambda j:abs(j-i))
                    if abs(anchor-i)>step:
                        message="Too far from a saved frame. Pick a closer frame or mark this one manually."
                    else:
                        working=True
                        def progress(done,total):
                            bar=np.zeros((576,iw+dw,3),np.uint8)
                            bar[:ih,:iw]=source
                            bar[:dh,iw:]=diagram
                            cv.putText(bar,f"Tracking pitch {done}/{total} ...",(20,550),cv.FONT_HERSHEY_SIMPLEX,.9,(255,255,255),2)
                            cv.imshow(name,bar);cv.waitKey(1)
                        try:
                            with np.load(saved[anchor],allow_pickle=False) as f:
                                guessH=propagate(video,anchor,i,f["homography"],progress)
                            guesses=project_marks(guessH,marks,w,h)
                            if guesses:
                                assisted=True
                                persist()
                            message=f"{len(guesses)} suggestions from frame {anchor}. Check lines, remove bad points, Enter confirms."
                        except (ValueError,cv.error,np.linalg.LinAlgError,OSError) as exc:
                            message=str(exc)[:120]
                        finally:working=False
                else:message="Save a manual calibration first."
            key=(i,repr(points),repr(guesses))
            if key!=last_key:
                last_key=key
                last_fit=None
                try:
                    if len(points+guesses)>=4:
                        last_fit,_=fit(points+guesses,w,h)
                    elif not points and not guesses and i in saved:
                        with np.load(saved[i],allow_pickle=False) as d:last_fit=d["homography"]
                except (ValueError,cv.error,np.linalg.LinAlgError):pass
            if preview and last_fit is not None:overlay(source,last_fit,scale,ox,oy,sw,sh)
            pitch=diagram.copy()
            for x,y in marks:cv.circle(pitch,(round(x*7+20),round(y*7+20)),4,(0,255,255),-1)
            for a,b in guesses:
                for panel,pt in [(source,(round(a[0]*scale+ox),round(a[1]*scale+oy))),(pitch,(round(b[0]*7+20),round(b[1]*7+20)))]:
                    cv.circle(panel,pt,8,(255,190,0),2)
            for j,(a,b) in enumerate(points,1):
                u,z=(round(a[0]*scale+ox),round(a[1]*scale+oy))
                x,y=(round(b[0]*7+20),round(b[1]*7+20))
                for panel,pt in [(source,(u,z)),(pitch,(x,y))]:
                    cv.circle(panel,pt,6,(30,220,50),-1)
                    cv.putText(panel,str(j),pt,cv.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1)
            if pending:
                cv.circle(source,(round(pending[0]*scale+ox),round(pending[1]*scale+oy)),5,(0,180,255),2)
            canvas=np.vstack((np.hstack((source,pitch)),np.full((92,iw+dw,3),25,np.uint8)))
            cv.putText(canvas,message,(10,539),cv.FONT_HERSHEY_SIMPLEX,.60,(255,255,255),1)
            state="DRAFT" if edits.get(str(i),{}).get("dirty") else ("SAVED" if i in saved else "NEW")
            info=f"Frame {i} | {state} | {len(points)} pairs | Saved anchors: {len(saved)} | U undo | S validate & save | [ ] prev/next edit | Q finish"
            cv.putText(canvas,info,(10,562),cv.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1)
            cv.putText(canvas,f"N/P +/-4s with suggestions | A suggest here | Enter accept {len(guesses)} blue rings | Right click removes | L lines | green = confirmed",(10,590),cv.FONT_HERSHEY_SIMPLEX,.59,(255,225,130),1)
            cv.imshow(name,canvas)
            k=cv.waitKey(30)&255
            if cv.getWindowProperty(name,cv.WND_PROP_VISIBLE)<1:break
            if 65<=k<=90:k+=32
            if k in (ord("q"),27):
                if not saved:print("Draft saved only. No valid mapping yet. Reopen and press S after 4+ pairs.",flush=True)
                break
            if k==ord("l"):preview=not preview;continue
            if k in (ord("n"),ord("p"),ord("a")):
                if not saved:message="Save an anchor with S first.";continue
                target=max(0,min(n-1,i+(step if k==ord("n") else -step if k==ord("p") else 0)))
                suggest_at=target
                if target!=i:cv.setTrackbarPos("Frame",name,target)
                continue
            if k in (10,13) and guesses:
                if pending is not None:message="Finish or undo your pending click first.";continue
                points.extend(guesses);guesses.clear();persist()
                message="Confirmed. Check pitch lines and press S to save."
                continue
            if k==ord("["):jump(-1);continue
            if k==ord("]"):jump(1);continue
            if k==ord("u"):
                if pending is not None:pending=None
                elif points:points.pop()
                persist()
                message="Draft edited. S updates the mapping. Any previous saved mapping is still active."
            if k==ord("s"):
                if pending is not None:
                    message="Unfinished pair. Click a yellow landmark or U to undo before saving."
                    continue
                if guesses:
                    message="Check blue rings. Remove wrong ones with right click, then Enter to confirm before S."
                    continue
                try:H,diagnostic=fit(points,w,h)
                except (ValueError,cv.error,np.linalg.LinAlgError) as exc:
                    message=str(exc)[:115]
                    continue
                a,b=(np.float64(x) for x in zip(*points))
                if assisted:diagnostic="Assisted - verify pitch lines"
                base=cfg.DATA_DIR/"pitch_calibration.npz"
                dest=saved.get(i,base if not base.exists() else cfg.DATA_DIR/f"pitch_calibration_{i}.npz")
                try:
                    with tempfile.NamedTemporaryFile(dir=cfg.DATA_DIR,suffix=".npz",delete=False) as f:
                        tmp=Path(f.name)
                        np.savez_compressed(f,homography=H,frame=i,image_points=a,pitch_points=b,assisted=assisted)
                    with np.load(tmp,allow_pickle=False) as check:
                        if not np.array_equal(check["image_points"],a) or not np.array_equal(check["homography"],H):
                            raise ValueError("File check failed")
                    os.replace(tmp,dest)
                    saved[i]=dest
                    persist(False)
                    message=f"SAVED frame {i} | {len(points)} pairs | {dest.name} | {diagnostic} | N next"
                except (OSError,ValueError) as exc:
                    message=f"Save error: {exc}"
                print(message,flush=True)
    finally:
        v.release();cv.destroyAllWindows()
if __name__=="__main__":main()
