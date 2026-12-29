"""Conservative, offline secondary review of previously processed wide shots."""
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OPENCV_FFMPEG_THREADS']:
    os.environ[key]='1'
import argparse,csv,hashlib,json,math,shutil,subprocess,sys,tempfile
from pathlib import Path
from collections import Counter,defaultdict
from statistics import median
from itertools import groupby
ROOT=Path(__file__).resolve().parent.parent
HERE=Path(__file__).resolve().parent
KITS=('Kit 1','Kit 2')
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:yield from csv.DictReader(f)
def save(p,cols,items):
    with p.open('w',newline='',encoding='utf8') as f:
        w=csv.writer(f)
        w.writerow(cols.split())
        w.writerows(items)
def mid(a):return tuple(median(v) for v in zip(*a))
def rounds(x):return round(x,3) if math.isfinite(x) else ''
def pos(r):return r['xy']
def dist(a,b):return math.dist(pos(a),pos(b))
def num(x):
    try:return float(x)
    except (ValueError,TypeError):return math.nan
def sample(clip,people,stride):
    # Stream sampled frames. Only a single RGB image is held at a time.
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
        exe=get_ffmpeg_exe()
    except (ImportError,RuntimeError):exe=shutil.which('ffmpeg')
    if not exe:raise RuntimeError('Missing FFmpeg')
    proc=subprocess.Popen([exe,'-loglevel','error','-nostdin','-threads','1','-filter_threads','1','-i',str(clip),'-an','-vf',f'select=not(mod(n\\,{stride}))','-vsync','0','-threads','1','-c:v','ppm','-f','image2pipe','-'],stdout=subprocess.PIPE)
    samples=defaultdict(list)
    try:
        for i in range(0,len(people),stride):
            if proc.stdout.readline().strip()!=b'P6':raise RuntimeError('Short colour scan')
            w,h=map(int,proc.stdout.readline().split())
            if proc.stdout.readline().strip()!=b'255' or w*h>18000000:raise RuntimeError('Unsupported RGB image')
            raw=proc.stdout.read(w*h*3)
            if len(raw)!=w*h*3:raise RuntimeError('Short RGB frame')
            for r in people[i]:
                if not r['on']:continue
                x,y=r['pixel']
                L=r['height']
                def patch(lo,hi):
                    for v in range(max(0,round(y-.8*L)),min(h,round(y-.49*L)),max(1,int(L/10))):
                        for u in range(max(0,round(x+lo*L)),min(w,round(x+hi*L)),max(1,int(L/18))):
                            j=3*(v*w+u)
                            yield tuple(raw[j:j+3])
                turf=list(patch(-.57,-.32))+list(patch(.32,.57))
                if not turf:continue
                bg=mid(turf)
                top=[c for c in patch(-.10,.10) if math.dist(c,bg)>38]
                if len(top)>=3:samples[r['segment']].append(mid(top))
            del raw
        if proc.stdout.read(1) or proc.wait()!=0:raise RuntimeError('Frame counts differ')
    finally:
        proc.stdout.close()
        if proc.poll() is None:proc.kill()
        proc.wait()
    return samples

def evidence(people,clip,fps,folder):
    stride=max(1,round(fps/6))

    print('Checking shirts at about six samples per second',flush=True)
    try:
        samples=sample(clip,people,stride)
    except (RuntimeError,OSError,ValueError) as e:
        print('Colour check unavailable',e)
        samples={}
    return samples

def prepare(d,fps,n):
    people=[[] for _ in range(n)]
    groups=defaultdict(list)
    last={}
    for raw in read(d/'review_players_v41/people.csv'):
        i=int(raw['Frame'])
        if not 0<=i<n:raise ValueError('Person and ball frames disagree.')
        k=raw['Track_ID']
        xy=num(raw['X_m']),num(raw['Y_m'])
        on=raw['On_pitch'].lower()=='true' and 0<=xy[0]<=105 and 0<=xy[1]<=68
        r=dict(frame=i,id=k,xy=xy,on=on,source=raw['Source'],kit=raw['Kit'],pixel=(float(raw['X']),float(raw['Y'])),height=float(raw['Height_px']),role='Outside',stable='',reason='Outside pitch or unmapped')
        p=last.get(k)
        if p and p['on'] and on and 0<i-p['frame']<=fps*.4 and dist(p,r)<2.4+12*(i-p['frame'])/fps:
            key=p['segment']
        else:key=k+'@'+str(i)
        r['segment']=key
        if on:groups[key].append(r)
        last[k]=r
        people[i].append(r)
    return people,groups

def classify(groups,samples,fps):
    prototypes={}
    for kit in KITS:
        pool=[rgb for k,g in groups.items() if Counter(t['kit'] for t in g).most_common(1)[0][0]==kit for rgb in samples.get(k,[])[:12]]
        if len(pool)>=6:prototypes[kit]=mid(pool)
    reliable=len(prototypes)==2 and math.dist(*prototypes.values())>=48
    for k,g in groups.items():
        colors=samples.get(k,[])
        votes=Counter(t['kit'] for t in g if t['kit'] in KITS)
        kit=votes.most_common(1)[0][0] if votes else 'Unknown'
        role='Player' if kit in KITS else 'Unresolved'
        reason='Kit evidence' if kit in KITS else 'No reliable shirt label'
        if reliable and len(colors)>=2:
            error=sorted((math.dist(mid(colors),center),name) for name,center in prototypes.items())
            (e,a),(other,b)=error
            if e>74 and len(colors)>=3:
                role='Other shirt'
                reason='Possible official, keeper or colour error'
                kit='Unknown'
            elif e<50 and other-e>38 and kit=='Unknown' and len(colors)>=3:
                role='Player'
                kit=a
                reason='Recovered shirt evidence'
            elif kit in KITS and a!=kit and other-e>32:
                role='Unresolved'
                reason='Conflicting colour evidence'
        if len(g)<max(3,round(fps*(.2 if g[0]['source']=='Visual' else .10))):
            role='Short track'
            reason='Too few observations'
        for r in g:r.update(role=role,reason=reason,kit=kit)
    return prototypes if reliable else {}

def deduplicate(people):
    for frame in people:
        kept=[]
        for r in sorted(frame,key=lambda t:t['source']=='Visual'):
            if r['role']!='Player':continue
            for q in kept:
                if r['kit']!=q['kit']:continue
                h=min(r['height'],q['height'])
                if dist(q,r)<.72 and math.dist(q['pixel'],r['pixel'])<.24*h:
                    r.update(role='Overlap',reason='Near '+q['id'])
                    break
            else:kept.append(r)

def link(groups,fps):
    # Mutual closest endpoint matching with a margin against the next alternative.
    parts={k:[r for r in g if r['role']=='Player'] for k,g in groups.items()}
    parts={k:g for k,g in parts.items() if g}
    left,right=defaultdict(list),defaultdict(list)
    ending=defaultdict(list)
    for k,g in parts.items():ending[g[-1]['frame']].append(k)
    for k,g in parts.items():
        first=g[0]
        for gap in range(1,round(fps*.36)+1):
            for j in ending[first['frame']-gap]:
                z=parts[j]
                last=z[-1]
                if last['kit']!=first['kit'] or dist(last,first)>.85+9*gap/fps:continue
                prev=z[max(0,len(z)-1-max(2,round(.18*fps)))]
                dt=max(1,last['frame']-prev['frame'])
                pred=tuple(u+max(-8,min(8,(u-v)*fps/dt))*gap/fps for u,v in zip(pos(last),pos(prev)))
                delta=math.dist(pred,pos(first))
                if delta>.9+4*gap/fps:continue
                cost=delta+.45*dist(last,first)+gap/fps
                right[j].append((cost,k))
                left[k].append((cost,j))
    def one(v):
        v.sort()
        return v[0][1] if v and (len(v)==1 or v[1][0]-v[0][0]>.7) else None
    ids={}
    links=[]
    for k in sorted(parts,key=lambda t:parts[t][0]['frame']):
        g=parts[k]
        j=one(left[k])
        if j and one(right[j])==k:
            ids[k]=ids[j]
            links.append([j,k,ids[k],g[0]['frame'],round(dist(parts[j][-1],g[0]),2)])
        else:ids[k]='P'+str(len(ids)+1)
        for r in g:r['stable']=ids[k]
    return links

def controls(people,balls,fps,settings):
    decisions=[]
    for i,(frame,b) in enumerate(zip(people,balls)):
        xy=b['xy']
        decision=dict(frame=i,xy=xy,status='Unknown',team='',id='',distance='',source='',reason='No usable ball',pixel=b['pixel'])
        decisions.append(decision)
        if any(i>=int(a) and (z is None or i<=int(z)) for a,z in settings.get('out_of_play',[])):
            decision.update(status='Out of play',reason='Match settings')
            continue
        if not b['valid']:continue
        nearby=sorted([(dist(t,b),t) for t in frame if t['role']=='Player'],key=lambda z:z[0])
        if not nearby:
            decision.update(reason='No eligible player')
            continue
        distance,r=nearby[0]
        decision.update(distance=round(distance,2),source=r['source'])
        if distance>2.2 or math.dist(r['pixel'],b['pixel'])>max(7,.58*r['height']):
            decision.update(status='Loose',reason='Outside control radius')
            continue
        if any(e<=distance+.55 and t['kit']!=r['kit'] for e,t in nearby[1:]):
            decision.update(status='Contested',reason='Opponent nearby')
            continue
        if any(t['role'] in ('Other shirt','Unresolved') and dist(t,b)<distance for t in frame):
            decision.update(reason='Closer unclassified person')
            continue
        decision.update(status='Tentative',team=r['kit'],id=r['stable'],reason='Nearby player',offset=(xy[0]-r['xy'][0],xy[1]-r['xy'][1]))
    for r in decisions:
        if not r['id']:continue
        i=r['frame']
        radius=max(2,round(.12*fps))
        window=[t for t in decisions[max(0,i-radius):i+radius+1] if t.get('offset') and t['id']==r['id']]
        if len(window)<max(3,round(.1*fps)):
            r['reason']='Brief contact'
        elif math.dist(window[-1]['offset'],window[0]['offset'])*fps/max(1,window[-1]['frame']-window[0]['frame'])>7.5:
            r['reason']='Fast relative motion'
        else:r.update(status='Control',reason='Sustained proximity')
    for r in decisions:
        if r['status']=='Tentative':r.update(team='',id='',status='Unknown')
    # Don't count isolated points left after speed filtering.
    for k,gen in groupby(decisions,key=lambda r:r['id']):
        run=list(gen)
        if k and len(run)<max(2,round(.10*fps)):
            for r in run:r.update(team='',id='',status='Unknown',reason='Brief control after filtering')
    return decisions

def events(rows,balls,fps):
    runs=[]
    for k,g in groupby(rows,key=lambda t:t['id']):
        t=list(g)
        if k and len(t)>=max(3,round(.12*fps)):runs.append((t[0],t[-1]))
    for (_,a),(b,_) in zip(runs,runs[1:]):
        i,j=a['frame'],b['frame']
        dt=(j-i)/fps
        if a['id']==b['id'] or not .16<=dt<=3.5:continue
        if any(t['status'] in ('Out of play','Control') for t in rows[i+1:j]):continue
        length=dist(a,b)
        if length<4 or not 3.5<=length/dt<=36:continue
        track=[k for k in range(i,j+1) if balls[k]['valid']]
        if len(track)<.65*(j-i+1) or max(v-u for u,v in zip(track,track[1:]))>max(2,.28*fps):continue
        if any(dist(balls[v],balls[u])>.9+43*(v-u)/fps for u,v in zip(track,track[1:])):continue
        # Verify that intermediate ball samples travel through the passing corridor.
        dx,dy=[y-x for x,y in zip(a['xy'],b['xy'])]
        offsets=[(balls[k]['xy'][0]-a['xy'][0],balls[k]['xy'][1]-a['xy'][1]) for k in track]
        if not any(.22<(x*dx+y*dy)/length**2<.78 and abs(x*dy-y*dx)/length<max(2,.2*length) for x,y in offsets):continue
        if sum(abs(x*dy-y*dx)/length<max(2,.2*length) for x,y in offsets)<.8*len(track):continue
        yield [i,j,a['id'],b['id'],a['team'],b['team'],round(length,2),round(dt,2),'Possible pass' if a['team']==b['team'] else 'Possible turnover']

def evaluate(clip,d,tmp):
    settings=json.loads((d/'match.json').read_text(encoding='utf-8-sig')) if (d/'match.json').exists() else {}
    balls=[]
    for i,r in enumerate(read(d/'review_v4/ball_tracking_v4.csv')):
        if int(r['Frame'])!=i:raise ValueError('Invalid ball frame sequence')
        xy=num(r['Ball_X_m']),num(r['Ball_Y_m'])
        uv=num(r['Ball_X']),num(r['Ball_Y'])
        balls.append(dict(xy=xy,pixel=uv,valid=0<=xy[0]<=105 and 0<=xy[1]<=68 and all(map(math.isfinite,uv)) and r['Status']=='Visual_Candidate',time=num(r['Time'])))
    n=len(balls)
    if n<2 or not balls[-1]['time']>0:raise ValueError('Missing ball times')
    fps=(n-1)/balls[-1]['time']
    if not 1<=fps<=240:raise ValueError('Invalid frame rate')
    people,groups=prepare(d,fps,n)
    samples=evidence(people,clip,fps,tmp)
    centers=classify(groups,samples,fps)
    deduplicate(people)
    links=link(groups,fps)
    dec=controls(people,balls,fps,settings)
    passes=list(events(dec,balls,fps))
    roles=Counter(r['role'] for frame in people for r in frame)
    states=Counter(r['status'] for r in dec)
    summary=dict(video=clip.name,frames=n,fps=round(fps,4),roles=roles,states=states,kit_RGB=centers,links=len(links),
        control=Counter(r['team'] for r in dec if r['status']=='Control'),pass_candidates=sum(e[-1]=='Possible pass' for e in passes),
        turnover_candidates=sum(e[-1]=='Possible turnover' for e in passes),usable_ball=sum(b['valid'] for b in balls))
    save(tmp/'people.csv','Frame Original_ID Review_ID Kit Role Source X_m Y_m Reason',
         ([r['frame'],r['id'],r['stable'],r['kit'],r['role'],r['source'],*map(rounds,r['xy']),r['reason']] for frame in people for r in frame))
    save(tmp/'possession.csv','Frame Seconds Ball_X_m Ball_Y_m State Kit Review_ID Nearest_m Source Reason',
         ([i,round(i/fps,3),*map(rounds,r['xy']),r['status'],r['team'],r['id'],r['distance'],r['source'],r['reason']] for i,r in enumerate(dec)))
    save(tmp/'events.csv','Start End From_ID To_ID From_Kit To_Kit Metres Seconds Event',passes)
    save(tmp/'links.csv','Previous_segment Next_segment Review_ID Frame Gap_m',links)
    (tmp/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))
    return summary

def run(name,rebuild=False):
    if Path(name).name!=name:raise ValueError('Supply a filename only')
    clip=ROOT/'input_videos'/name
    d=ROOT/'data'/clip.stem
    if not clip.is_file() or not (d/'camera_maps_v2.npz').is_file():sys.exit('Use a processed clip with camera maps.')
    if (d/'match.json').exists():
        cfg=json.loads((d/'match.json').read_text(encoding='utf-8-sig'))
        if cfg.get('source_size',clip.stat().st_size)!=clip.stat().st_size or cfg.get('source_video',name)!=name:sys.exit('Saved match and source disagree.')
    for key,path in [('ball','review_v4/ball_tracking_v4.csv'),('person','review_players_v41/people.csv')]:
        cached=d/path
        if rebuild or not cached.exists():
            print('Preparing',key,'candidates without video output',flush=True)
            subprocess.run([sys.executable,str(HERE/key),'--video',name,'--no-preview'],check=True,cwd=ROOT)
    target=d/'review_v42'
    target.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=d) as t:
        tmp=Path(t)
        evaluate(clip,d,tmp)
        for file in sorted(tmp.iterdir()):file.replace(target/file.name)
    print('Saved',target)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--video',required=True)
    a.add_argument('--rebuild',action='store_true')
    args=a.parse_args()
    run(args.video,args.rebuild)
