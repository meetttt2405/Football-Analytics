"""Offline experimental review. Run from the Football-Analytics project root."""
from ball4 import cv, np, pd, Path, extract
from path4 import track
import argparse,json,os
def preview(clip,target,df,fps):
    tmp=target.with_suffix('.partial.mp4')
    cap=cv.VideoCapture(str(clip),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,1])
    w,h=[int(cap.get(k)) for k in (3,4)]
    width=min(1280,w)//2*2
    height=round(width*h/w/2)*2
    writer=cv.VideoWriter(str(tmp),cv.VideoWriter_fourcc(*'mp4v'),fps,(width,height+56))
    if not writer.isOpened():raise RuntimeError('MP4 writer failed')
    try:
        for row in df.itertuples():
            ok,frame=cap.read()
            if not ok:raise RuntimeError(f'Decode failed at {row.Frame}')
            img=cv.resize(frame,(width,height),interpolation=cv.INTER_AREA)
            img=cv.copyMakeBorder(img,56,0,0,0,cv.BORDER_CONSTANT,value=(26,24,23))
            for label,x,y,color,r,offset in [('V3',row.X3,row.Y3,(195,103,255),18,14),('V4',row.Ball_X,row.Ball_Y,(70,245,115),11,145)]:
                valid=np.isfinite(x+y) and 0<=x<w and 0<=y<h
                if valid:
                    p=(round(x*width/w),56+round(y*height/h))
                    cv.circle(img,p,r,(20,20,20),4,cv.LINE_AA)
                    cv.circle(img,p,r,color,2,cv.LINE_AA)
                cv.putText(img,label+(' ring' if valid else ' absent'),(offset,34),0,.54,color,1,cv.LINE_AA)
            cv.putText(img,f'Frame {row.Frame}   |   Review estimates',(283,34),0,.55,(230,230,230),1,cv.LINE_AA)
            writer.write(img)
    finally:
        cap.release()
        writer.release()
    check=cv.VideoCapture(str(tmp),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,1])
    count=int(check.get(7))
    check.release()
    if count!=len(df):raise RuntimeError('Incomplete preview')
    os.replace(tmp,target)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--video',required=True)
    parser.add_argument('--no-preview',action='store_true')
    args=parser.parse_args()
    name=Path(args.video).name
    clip=Path('input_videos')/name
    d=Path('data')/clip.stem
    if not clip.is_file() or not (d/'camera_maps_v2.npz').exists():
        raise SystemExit('Run from project root with a processed video and saved camera maps.')
    if (d/'match.json').exists():
        cfg=json.loads((d/'match.json').read_text(encoding='utf-8-sig'))
        if cfg.get('source_size',clip.stat().st_size)!=clip.stat().st_size:raise SystemExit('Video size differs from saved match.')
    cap=cv.VideoCapture(str(clip),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,1])
    fps=cap.get(5)
    cap.release()
    if not 0<fps<500:raise SystemExit('Cannot determine video FPS.')
    layers=extract(clip,d)
    r=track(layers,fps)
    df=pd.DataFrame(r[:,:4],columns=['Ball_X','Ball_Y','Ball_X_m','Ball_Y_m'])
    df.insert(0,'Frame',np.arange(len(df)))
    df.insert(1,'Time',df.Frame/fps)
    df['Status']=np.where(df.Ball_X.notna(),'Visual_Candidate','Missing')
    old=pd.read_csv(d/'ball_tracking_v3.csv').set_index('Frame').reindex(df.Frame)
    df['X3']=old.Ball_X.to_numpy()
    df['Y3']=old.Ball_Y.to_numpy()
    out=d/'review_v4'
    out.mkdir(exist_ok=True)
    df.to_csv(out/'ball_tracking_v4.csv',index=False)
    print('Frames',len(df),'V3 positions',df.X3.count(),'V4 candidates',df.Ball_X.count(),flush=True)
    if (d/'player_coordinates_meters.csv').exists():
        p=pd.read_csv(d/'player_coordinates_meters.csv')
        p=p[p.X_m.between(0,105)&p.Y_m.between(0,68)]
        counts=p.groupby(['Frame','Team']).size().unstack(fill_value=0).reindex(df.Frame,fill_value=0)
        counts.to_csv(out/'on_pitch_team_counts.csv')
        print('On-pitch player rows',counts.sum().to_dict(),flush=True)
        if counts.shape[1]<2 or counts.sum().max()>.90*counts.sum().sum():print('Check missing players and shirt labels before interpreting possession.')
    if not args.no_preview:
        dest=Path('outputs')/clip.stem/'videos'/'ball_review_v4.mp4'
        dest.parent.mkdir(parents=True,exist_ok=True)
        preview(clip,dest,df,fps)
        print('Saved',dest)
if __name__=='__main__':main()
