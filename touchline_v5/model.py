"""On-device ball screening. Fit only manual labels. Keep each gap in one fold."""
import csv,json,math,runpy
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np

def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def run_path(d):
    key=read(d/'review_v43/selected.json')['run']
    if len(key)!=16 or any(c not in '0123456789abcdef' for c in key):raise ValueError('Unexpected run key')
    return d/'review_v43'/key

def dataset(d):
    p=run_path(d)
    labels=read(p/'decisions.json') if (p/'decisions.json').exists() else {}
    fps=float(read(d/'review_v42/summary.json')['fps'])
    width,height=read(p/'size.json')
    with (p/'positions.csv').open(encoding='utf8') as f:rows=list(csv.DictReader(f))
    points={i:(float(r['Ball_X']),float(r['Ball_Y'])) for i,r in enumerate(rows) if r['Evidence']!='Missing'}
    near=defaultdict(list)
    with (d/'review_players_v41/people.csv').open(encoding='utf8') as f:
        for r in csv.DictReader(f):
            i=int(r['Frame'])
            if i in points and rows[i]['Evidence']=='Proposed' and r['On_pitch']=='True':
                x,y=points[i];h=max(1,float(r['Height_px']))
                near[i].append((math.hypot(x-float(r['X']),y-float(r['Y']))/h,(float(r['Y'])-y)/h))
    feats={}
    for i,r in enumerate(rows):
        if r['Evidence']!='Proposed':continue
        a=b=i
        while a>0 and rows[a]['Evidence']!='V4':a-=1
        while b<len(rows)-1 and rows[b]['Evidence']!='V4':b+=1
        if a not in points or b not in points or b<=a:continue
        u,v,z=[np.array(points[k])/width for k in (a,b,i)]
        speed=(v-u)/(b-a)
        error=np.linalg.norm(z-u-speed*(i-a))
        left=np.array(points.get(a-1,points[a]))/width
        right=np.array(points.get(b+1,points[b]))/width
        bend=np.linalg.norm(u-left-speed)+np.linalg.norm(right-v-speed)
        dist,dy=min(near[i],default=(5.,0.))
        proposal_count=sum(rows[j]['Evidence']=='Proposed' for j in range(a+1,b))
        x=[(b-a)/fps,proposal_count/(b-a-1),error*1000,np.linalg.norm(speed)*fps,bend*fps,
           min(dist,3),min(2,abs(dy)),float(.25<dy<1.2 and dist<1.25),min(5,len([q for q in near[i] if q[0]<1]))]
        feats[i]=(x,labels.get(str(i)),a)
    return feats,labels

def train(records):
    x=np.asarray([r[0] for r in records]);y=np.array([r[1]=='accept' for r in records],float)
    if len(records)<24 or min(y.sum(),len(y)-y.sum())<5:return None
    mean=x.mean(0);std=x.std(0).clip(.0001)
    m=np.column_stack([np.ones(len(y)),((x-mean)/std).clip(-4,4)])
    w=np.zeros(m.shape[1])
    for _ in range(220):
        grad=m.T@(1/(1+np.exp(-(m@w).clip(-30,30)))-y)/len(y)
        grad[1:]+=.055*w[1:]
        w-=.35*grad
    return mean,std,w

def score(model,x):
    mean,std,w=model
    s=w[0]+np.clip((np.array(x)-mean)/std,-4,4)@w[1:]
    return float(1/(1+np.exp(-np.clip(s,-30,30))))

def evaluate(d):
    own,votes=dataset(d)
    other=[];skipped=[]
    for f in sorted(d.parent.glob('*/review_v43/selected.json')):
        source=f.parent.parent
        if source==d:continue
        try:
            if not (run_path(source)/'decisions.json').is_file():continue
            data,_=dataset(source)
            other.extend(r for r in data.values() if r[1] in ('accept','reject'))
        except (OSError,KeyError,ValueError,TypeError):skipped.append(source.name)
    manual=[v for v in own.values() if v[1] in ('accept','reject')]
    records=manual+other
    groups=sorted(set(r[2] for r in manual))
    checks=[]
    if len(groups)>=5:
        for k in range(5):
            hold=set(groups[k::5])
            model=train(other+[r for r in manual if r[2] not in hold])
            if model is not None:
                checks.extend((score(model,x),y=='accept') for x,y,g in manual if g in hold)
    # For a new clip, use prior matches only. Never treat an automatic decision as a label.
    model=train(other)
    suggestions={i:score(model,x) for i,(x,y,g) in own.items() if model is not None and y not in ('accept','reject')}
    return votes,manual,other,checks,suggestions,skipped,len(own)

def review(d,votes):
    root=d.parents[1]
    panel=runpy.run_path(str(root/'touchline_v43/panel.py'))
    info,dec,events,props,priority,balls=panel['calculate'](d,run_path(d),votes)
    settings=read(d/'match.json') if (d/'match.json').exists() else {}
    fps=info['fps']
    # Flag short gaps surrounded by the same track. Keep the original state for audit.
    extended=[r.copy() for r in dec]
    last=None
    for i,r in enumerate(dec):
        if not r['id']:continue
        if last is not None and 1<i-last<=round(.16*fps)+1 and r['id']==dec[last]['id'] and r['team']==dec[last]['team']:
            gap=dec[last+1:i]
            if all(t['status']=='Unknown' and t['reason'] in ('Brief contact','Brief control after filtering') and t['distance']!='' and t['distance']<=1.6 for t in gap):
                for j in range(last+1,i):
                    if all(balls[t]['valid'] and math.dist(balls[t]['xy'],balls[t-1]['xy'])<=.45+10/fps for t in range(last+1,i+1)):
                        extended[j].update(id=r['id'],team=r['team'],status='Control',reason='Provisional continuity')
        last=i
    rules=runpy.run_path(str(root/'touchline_v42/review.py'))
    candidates=list(rules['events'](extended,balls,fps))
    return dec,extended,candidates,events
