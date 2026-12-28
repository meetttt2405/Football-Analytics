"""Offline V2.1 post-filter. Run after ball_v2.py, from Football-Analytics.
Reads saved V2 positions and YOLO scores. Does not change older outputs.
"""
import argparse
import csv
import math
from pathlib import Path
from collections import Counter
import cv2
from ball_v2 import read, xy, audit

def save_table(path, fields, rows):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)

def filter_tracks(rows, raw, width, height, fps):
    """Conservative image-space heuristics, not a physical speed model."""
    out = [dict(r) for r in rows]
    refused = []
    def reject(i, reason):
        r = out[i]
        refused.append(dict(Frame=i, Old_X=r['Ball_X'], Old_Y=r['Ball_Y'],
                            Old_status=r['Status'], Confidence=raw[i].get('Confidence',''),
                            Reason=reason))
        r.update(Ball_X='', Ball_Y='', Status='Missing')
    points = [xy(r) for r in rows]
    for i,p in enumerate(points):
        if p is None: continue
        x,y = p
        if not (0<=x<width and 0<=y<height):
            reject(i,'outside_image')
            continue
        # Only veto isolated jumps with both neighbours in agreement.
        if 0<i<len(rows)-1 and points[i-1] and points[i+1]:
            a,b=points[i-1],points[i+1]
            limit=width*(0.018+1.5/fps)
            if min(math.dist(a,p), math.dist(b,p))>limit and math.dist(a,b)<limit*.65:
                reject(i,'isolated_jump')
    # Group nearby observations into candidate runs, allowing brief dropouts.
    runs=[]
    for i,row in enumerate(out):
        p=xy(row)
        if not p:continue
        if runs:
            j=runs[-1][-1]
            dt=(i-j)/fps
            if i-j<=max(1,round(.12*fps)+1) and math.dist(xy(out[j]),p)<=width*(.02+1.6*dt):
                runs[-1].append(i)
                continue
        runs.append([i])
    last=None
    for run in runs:
        first,end=run[0],run[-1]
        gap=(first if last is None else first-last-1)/fps
        short=(end-first+1)/fps<.40
        if short and gap>=.40 and not any(out[i]['Status']=='Goal_Recovered' for i in run):
            scores=[]
            for i in run:
                if out[i]['Status']!='Detected': continue
                try:scores.append(float(raw[i].get('Confidence') or 0))
                except ValueError:pass
            # A ball crossing an edge into the field should gain interior support.
            margins=[min(x/width,1-x/width,y/height,1-y/height) for x,y in (xy(out[i]) for i in run)]
            reason=None
            if max(margins)<.02 and sum(c>=.30 for c in scores)<2:
                reason='unsupported_edge_restart'
            elif len(scores)<3 and max(scores,default=0)<.35 and not any(out[i]['Status']=='Recovered' for i in run):
                reason='weak_restart'
            if reason:
                for i in run:reject(i,reason)
                continue
        last=end
    return out,sorted(refused,key=lambda x:x['Frame'])

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video',required=True)
    name=parser.parse_args().video
    if Path(name).name!=name:parser.error('Use only the video filename')
    src=Path('input_videos')/name
    folder=Path('data')/src.stem
    cap=cv2.VideoCapture(str(src))
    w,h,n=[int(cap.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT,cv2.CAP_PROP_FRAME_COUNT)]
    fps=cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if min(w,h,n)<=0 or not fps>0:parser.error('Could not read video metadata')
    v2file=folder/'ball_tracking_v2.csv'
    if not v2file.exists():parser.error('Run ball_v2.py on this match first')
    raw=read(folder/'ball_tracking_data.csv')
    v2=read(v2file)
    for table in (raw,v2):
        if len(table)!=n or any(int(r['Frame'])!=i for i,r in enumerate(table)):
            parser.error('Tracking files must contain one ordered row for each frame')
    new,rejected=filter_tracks(v2,raw,w,h,fps)
    target=folder/'ball_tracking_v21.csv'
    save_table(target,list(v2[0]),new)
    save_table(folder/'ball_v21_rejections.csv',['Frame','Old_X','Old_Y','Old_status','Confidence','Reason'],rejected)
    print('Saved',target)
    print('Filtered positions:',len(rejected),dict(Counter(r['Reason'] for r in rejected)))
    print('Frames:',[r['Frame'] for r in rejected[:40]])
    print('Positions retained:',sum(xy(r) is not None for r in new),'of',n)
    # ball_v2.audit normally writes to the V2 comparison file. Evaluate with
    # a separate temporary copy of the labels so that original reports survive.
    import tempfile
    for labels in folder.glob('ball_audit_*.json'):
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            copy=Path(tmp)/labels.name
            copy.write_bytes(labels.read_bytes())
            audit(copy,src,{'V2':v2,'V2.1':new},w)
            result=copy.with_name(copy.stem+'_comparison.csv')
            if result.exists():result.replace(folder/(labels.stem+'_v21_comparison.csv'))

if __name__=='__main__':main()
