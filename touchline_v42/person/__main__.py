"""Review saved BoT-SORT observations alongside supplementary V4 candidates."""
from players4 import *
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video',required=True)
    parser.add_argument('--no-preview',action='store_true')
    args=parser.parse_args()
    p=Path('input_videos')/Path(args.video).name
    d=Path('data')/p.stem
    if not p.exists() or not (d/'botsort_tracking_data.csv').exists():
        sys.exit('Run from the project root with a previously tracked video.')
    if (d/'match.json').exists():
        cfg=json.loads((d/'match.json').read_text(encoding='utf-8-sig'))
        if cfg.get('source_size',p.stat().st_size)!=p.stat().st_size:sys.exit('Video size differs from saved match.')
    cap=video(p)
    fps=cap.get(5)
    n=int(cap.get(7))
    cap.release()
    maps=np.load(d/'camera_maps_v2.npz',allow_pickle=False)['maps']
    if n!=len(maps) or fps<=0:sys.exit('Check camera maps and input video length.')
    old=defaultdict(list)
    with (d/'botsort_tracking_data.csv').open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            i=int(r['Frame'])
            if not 0<=i<n:sys.exit('Saved tracking is for another video length.')
            old[i].append(r)
    folder=d/'review_players_v4'
    file=folder/'player_candidates.csv'
    if file.exists() and (folder/'summary.json').exists() and json.loads((folder/'summary.json').read_text())['frames']==n and file.stat().st_mtime>=max((d/x).stat().st_mtime for x in ['camera_maps_v2.npz','botsort_tracking_data.csv']):
        print('Using existing V4 candidates')
        extras=defaultdict(list)
        with file.open(encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                extras[int(r['Frame'])].append((r['Player_ID'],r['Kit'],float(r['X']),float(r['Y']),float(r['Height_px']),float(r['X_m']),float(r['Y_m']),r['Source']))
    else:
        frames=scan(p,d,maps)
        extras=tracks(frames,fps,classify(frames))
    root=d/'review_players_v41'
    root.mkdir(exist_ok=True)
    rows=defaultdict(list)
    count=Counter()
    with (root/'people.csv').open('w',newline='') as f:
        out=csv.writer(f)
        out.writerow('Frame Time Track_ID X Y Height_px Original_Team Confidence Kit X_m Y_m On_pitch Source'.split())
        for i,H in enumerate(maps):
            known={(round(x,3),round(y,3)):team for k,team,x,y,h,X,Y,s in extras.get(i,[]) if s=='Box'}
            for r in old[i]:
                x,y,h=map(float,(r['X'],r['Y'],r['Height_px']))
                X,Y=project(H,x,y)
                inside=0<=X<=105 and 0<=Y<=68
                team=known.get((round(x,3),round(y,3)),'Unknown')
                tag=r['Player_ID']
                src='Saved' if (round(x,3),round(y,3)) in known else 'Restored'
                count[src]+=1
                rows[i].append((tag,x,y,h,src))
                out.writerow([i,r.get('Time',i/fps),tag,x,y,h,r.get('Team',''),r.get('Confidence',''),team,X,Y,inside,src])
            for k,team,x,y,h,X,Y,s in extras.get(i,[]):
                if s!='Visual':continue
                if any(abs(x-u)<.28*max(h,L) and abs((y-.55*h)-(v-.55*L))<.45*max(h,L) for _,u,v,L,_ in rows[i]):continue
                tag='V'+str(k)
                rows[i].append((tag,x,y,h,'Visual'))
                count['Visual']+=1
                out.writerow([i,round(i/fps,5),tag,x,y,h,'','',team,X,Y,True,'Visual'])
    print('Original rows preserved:',count['Saved']+count['Restored'],'including restored:',count['Restored'],'Extra proposals:',count['Visual'],flush=True)
    print(root/'people.csv')
    if args.no_preview:return
    dest=Path('outputs')/p.stem/'videos'/'people_v41.mp4'
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix('.partial.mp4')
    cap=video(p)
    w,h=int(cap.get(3)),int(cap.get(4))
    W=1280
    H=2*round(h*W/w/2)
    writer=cv.VideoWriter(str(tmp),cv.VideoWriter_fourcc(*'mp4v'),fps,(W,H+54))
    if not writer.isOpened():sys.exit('Could not write preview')
    palette={'Saved':(125,240,125),'Restored':(20,190,255),'Visual':(255,212,65)}
    try:
        for i in range(n):
            ok,im=cap.read()
            if not ok:raise RuntimeError(f'Video stopped at frame {i}')
            img=cv.copyMakeBorder(cv.resize(im,(W,H)),54,0,0,0,cv.BORDER_CONSTANT,value=(30,24,20))
            cv.putText(img,f'PERSON REVIEW     {i+1}/{n}',(20,33),0,.68,(250,250,250),1,cv.LINE_AA)
            for x0,label,key in [(390,'Saved ID','Saved'),(625,'Restored ID','Restored'),(895,'Extra candidate','Visual')]:
                cv.putText(img,label,(x0,34),0,.68,palette[key],2,cv.LINE_AA)
            for tag,x,y,L,s in rows[i]:
                u,v=round(x*W/w),54+round(y*H/h)
                b=max(4,round(L*W/w*.20))
                top=max(54,v-round(L*H/h))
                if s=='Visual':cv.ellipse(img,(u,v),(b,max(3,b//3)),0,0,360,palette[s],2)
                else:cv.rectangle(img,(u-b,top),(u+b,v),palette[s],1)
                for col,t in [((0,0,0),3),(palette[s],1)]:
                    cv.putText(img,tag,(u-b,max(67,top-3)),0,.45,col,t,cv.LINE_AA)
            writer.write(img)
            if i%200==0:print('Review frame',i,flush=True)
    finally:
        writer.release()
        cap.release()
    check=video(tmp)
    length=int(check.get(7))
    check.release()
    if length!=n:sys.exit('Video export incomplete')
    tmp.replace(dest)
    print('Saved',dest)
if __name__=='__main__':main()
