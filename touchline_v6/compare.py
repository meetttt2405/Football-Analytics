"""Optional CPU detector audit. Run one model per process."""
import argparse,os,json,time,csv,math,statistics
from pathlib import Path
from collections import Counter
for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[k]="1"
os.environ["OPENCV_FFMPEG_THREADS"]="1"

def score(kind,x,y,point,width):
    if kind=="absent":
        return "false_report" if point else "absent"
    if kind!="visible":
        return "skip"
    if not point:
        return "missing"
    return "correct" if math.dist(point,(x,y))<=width*.01 else "misplaced"

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--video",required=True)
    p.add_argument("--model",choices=["yolo","rf"],required=True)
    p.add_argument("--audit",default="ball_audit_30_42.json")
    args=p.parse_args()
    clip=Path("input_videos")/Path(args.video).name
    data=Path("data")/clip.stem
    audit=data/Path(args.audit).name
    if not audit.is_file():
        p.error("Run analysis/benchmark_ball.py on this video first.")
    a=json.loads(audit.read_text(encoding="utf-8-sig"))
    import cv2
    cv2.setNumThreads(1)
    cap=cv2.VideoCapture(str(clip))
    if not cap.isOpened() or a["source"][:2]!=[clip.name,clip.stat().st_size] or a["source"][3]!=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)):
        p.error("Check the video and audit match.")
    if args.model=="yolo":
        from ultralytics import YOLO
        model=YOLO("models/yolov8n.pt")
        def predict(im):
            out=model.predict(im,device="cpu",imgsz=960,conf=.2,verbose=False)[0]
            return [(out.names[int(c)],s,box) for c,s,box in zip(out.boxes.cls.tolist(),out.boxes.conf.tolist(),out.boxes.xyxy.tolist())]
    else:
        from rfdetr import RFDETRNano
        model=RFDETRNano(device="cpu")
        def predict(im):
            det=model.predict(cv2.cvtColor(im,cv2.COLOR_BGR2RGB),threshold=.2)
            # Pretrained RF-DETR uses original COCO category IDs.
            names=det.data.get("class_name")
            if names is None:
                names=[{1:"person",37:"sports ball"}.get(int(c),"other") for c in det.class_id]
            return list(zip(names,det.confidence,det.xyxy))
    rows=[]
    for f in sorted(map(int,a["labels"])):
        kind,x,y=a["labels"][str(f)]
        if kind not in ("visible","absent"):continue
        if not cap.set(cv2.CAP_PROP_POS_FRAMES,f):raise RuntimeError(f"Cannot seek {f}")
        ok,im=cap.read()
        if not ok:raise RuntimeError(f"Cannot decode {f}")
        if not rows:predict(im)
        start=time.perf_counter()
        det=predict(im)
        ms=round(1000*(time.perf_counter()-start),1)
        balls=[(s,b) for name,s,b in det if name=="sports ball"]
        point=None
        if balls:
            l,t,r,b=max(balls,key=lambda pair:pair[0])[1]
            point=(float(l+r)/2,float(t+b)/2)
        rows.append(dict(Frame=f,People=sum(name=="person" for name,_,_ in det),
                         Result=score(kind,x,y,point,im.shape[1]),Time_ms=ms))
    cap.release()
    if not rows:p.error("No labelled frames.")
    dest=data/("v6_"+audit.stem+"_"+args.model+".csv")
    with dest.open("w",newline="") as file:
        w=csv.DictWriter(file,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    print(dest,dict(Counter(r["Result"] for r in rows)),"median ms",statistics.median(r["Time_ms"] for r in rows))
if __name__=="__main__":main()
