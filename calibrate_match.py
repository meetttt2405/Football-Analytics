"""Assisted calibration for the selected video. S saves an anchor; Q finishes."""
import cv2 as cv
import numpy as np
from pathlib import Path
import os
import config as cfg
from match_geometry import field, project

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
    points=[]
    pending=None
    message="Click source landmark, then matching yellow point in diagram"
    offset=(0,0);scale=1.
    def click(event,x,y,flags,param):
        nonlocal pending,message
        if event!=cv.EVENT_LBUTTONDOWN:return
        if x<iw and offset[0]<=x<offset[0]+sw and offset[1]<=y<offset[1]+sh:
            pending=((x-offset[0])/scale,(y-offset[1])/scale)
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
            points.append((pending,marks[i]));pending=None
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
                points.clear();pending=None
                message="Click source landmark, then matching yellow point in diagram"
            h,w=img.shape[:2];scale=min(iw/w,ih/h)
            sw,sh=round(w*scale),round(h*scale)
            offset=((iw-sw)//2,(ih-sh)//2)
            source=np.full((ih,iw,3),18,np.uint8)
            ox,oy=offset
            source[oy:oy+sh,ox:ox+sw]=cv.resize(img,(sw,sh))
            pitch=diagram.copy()
            for x,y in marks:cv.circle(pitch,(round(x*7+20),round(y*7+20)),4,(0,255,255),-1)
            for j,(a,b) in enumerate(points,1):
                u,z=(round(a[0]*scale+ox),round(a[1]*scale+oy))
                x,y=(round(b[0]*7+20),round(b[1]*7+20))
                for panel,pt in [(source,(u,z)),(pitch,(x,y))]:
                    cv.circle(panel,pt,6,(30,220,50),-1)
                    cv.putText(panel,str(j),pt,cv.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1)
            if pending:
                cv.circle(source,(round(pending[0]*scale+ox),round(pending[1]*scale+oy)),5,(0,180,255),2)
            canvas=np.vstack((np.hstack((source,pitch)),np.full((60,iw+dw,3),25,np.uint8)))
            cv.putText(canvas,message,(10,539),cv.FONT_HERSHEY_SIMPLEX,.60,(255,255,255),1)
            cv.putText(canvas,"Frame %d | U undo | S save anchor | Q finish | slider seeks" % i,(10,562),cv.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1)
            cv.imshow(name,canvas)
            k=cv.waitKey(30)&255
            if k in (ord("q"),27):break
            if k==ord("u"):
                if pending is not None:pending=None
                elif points:points.pop()
            if k==ord("s"):
                if len(points)<4:
                    message="Need at least 4 non-collinear matching landmarks"
                    continue
                a=np.float64([p[0] for p in points]);b=np.float64([p[1] for p in points])
                if cv.contourArea(cv.convexHull(a.astype(np.float32)))<.003*w*h or cv.contourArea(cv.convexHull(b.astype(np.float32)))<8:
                    message="Points are too close or collinear. Spread them out."
                    continue
                H,m=cv.findHomography(a,b,cv.RANSAC,2)
                if H is None or m is None or m.sum()<4 or m.mean()<.7 or np.linalg.matrix_rank(H)<3:
                    message="Invalid mapping. Adjust landmarks."
                    continue
                err=float(np.sqrt(np.mean((cv.perspectiveTransform(a.reshape(-1,1,2),H).reshape(-1,2)-b)**2)))
                if err>2:
                    message="High fit error. Check points."
                    continue
                base=cfg.DATA_DIR/"pitch_calibration.npz"
                dest=cfg.DATA_DIR/f"pitch_calibration_{i}.npz"
                if not base.exists():dest=base
                else:
                    with np.load(base,allow_pickle=False) as d:
                        if int(d["frame"].item())==i:dest=base
                tmp=dest.with_suffix(".tmp.npz")
                np.savez_compressed(tmp,homography=H,frame=i)
                os.replace(tmp,dest)
                message=f"Saved frame {i}. Fit residual {err:.2f} m (not accuracy)."
                print(message,flush=True)
    finally:
        v.release();cv.destroyAllWindows()
if __name__=="__main__":main()
