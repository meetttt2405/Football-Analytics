"""Review proposals locally. Existing tracking, V4.2 and exported footage stay unchanged."""
from pathlib import Path
import csv,json,math,runpy,subprocess,shutil,io
from collections import Counter,defaultdict
from itertools import groupby
import numpy as np
import streamlit as st

def rows(file):
    with file.open(encoding='utf-8-sig',newline='') as f:yield from csv.DictReader(f)

def calculate(d,path,votes):
    base=runpy.run_path(str(d.parents[1]/'touchline_v42/review.py'))
    info=json.loads((d/'review_v42/summary.json').read_text())
    n=info['frames'];fps=info['fps']
    people=[[] for _ in range(n)]
    for a,r in zip(rows(d/'review_players_v41/people.csv'),rows(d/'review_v42/people.csv'),strict=True):
        if (a['Frame'],a['Track_ID'])!=(r['Frame'],r['Original_ID']):raise ValueError('Inconsistent player data')
        if r['Role'] not in ('Player','Other shirt','Unresolved'):continue
        i=int(r['Frame'])
        people[i].append(dict(role=r['Role'],source=r['Source'],stable=r['Review_ID'],kit=r['Kit'],pixel=(float(a['X']),float(a['Y'])),height=float(a['Height_px']),xy=(float(a['X_m']),float(a['Y_m']))))
    balls=[];proposals={};priority={}
    with np.load(d/'camera_maps_v2.npz',allow_pickle=False) as z:maps=z['maps']
    for i,(r,a) in enumerate(zip(rows(path/'positions.csv'),rows(d/'review_v4/ball_tracking_v4.csv'),strict=True)):
        if int(r['Frame'])!=i or int(a['Frame'])!=i:raise ValueError('Frame mismatch')
        uv=tuple(base['num'](r[k]) for k in ('Ball_X','Ball_Y'))
        xy=tuple(base['num'](a[k]) for k in ('Ball_X_m','Ball_Y_m'))
        use=r['Evidence']=='V4'
        if r['Evidence']=='Proposed':
            x,y,w=maps[i]@[uv[0],uv[1],1.]
            xy=(x/w,y/w) if abs(w)>1e-9 else (math.nan,math.nan)
            use=votes.get(str(i))=='accept'
            proposals[i]=uv
            priority[i]=min((math.dist(p['pixel'],uv)/max(1,p['height']) for p in people[i] if p['role']=='Player'),default=999)
        valid=use and 0<=xy[0]<=105 and 0<=xy[1]<=68 and all(map(math.isfinite,uv))
        balls.append(dict(valid=valid,xy=xy,pixel=uv))
    if len(balls)!=n:raise ValueError('Incomplete tracking')
    settings=json.loads((d/'match.json').read_text(encoding='utf-8-sig')) if (d/'match.json').exists() else {}
    dec=base['controls'](people,balls,fps,settings)
    # Maintain continuity across a single ambiguous same-kit ID switch, without merging identities.
    for i in range(1,n-1):
        l,r,t=dec[i-1:i+2]
        if r['id'] and l['id']==t['id'] and l['id'] and r['id']!=l['id'] and r['team']==l['team']==t['team']:
            r.update(status='Unknown',team='',id='',reason='Ambiguous one-frame ID change')
    events=list(base['events'](dec,balls,fps))
    return info,dec,events,proposals,priority,balls

@st.cache_data(max_entries=12,show_spinner=False)
def crop(video,mtime,i,x,y):
    from PIL import Image,ImageDraw
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
        exe=get_ffmpeg_exe()
    except (ImportError,RuntimeError):exe=shutil.which('ffmpeg')
    if not exe:raise RuntimeError('FFmpeg unavailable')
    # Decode by exact frame number so variable timestamps do not shift annotations.
    filters=f"select=eq(n\\,{i}),crop=min(240\\,iw):min(150\\,ih):{round(x)-120}:{round(y)-75}:exact=1"
    buf=subprocess.check_output([exe,'-loglevel','error','-nostdin','-threads','1','-filter_threads','1','-i',video,'-vf',filters,'-frames:v','1','-threads','1','-f','image2pipe','-vcodec','png','-'],timeout=90)
    im=Image.open(io.BytesIO(buf)).convert('RGB')
    return im.resize((im.width*2,im.height*2))

def output(columns,items):
    f=io.StringIO();w=csv.writer(f);w.writerow(columns.split());w.writerows(items)
    return f.getvalue()

def show(d):
    parent=d/'review_v43'
    run=json.loads((parent/'selected.json').read_text())['run']
    if len(run)!=16 or any(c not in '0123456789abcdef' for c in run):raise ValueError('Invalid review folder')
    path=parent/run
    file=path/'decisions.json'
    votes=json.loads(file.read_text()) if file.is_file() else {}
    info,dec,events,proposals,priority,balls=calculate(d,path,votes)
    root=d.parents[1];clip=root/'input_videos'/Path(info['video']).name
    pending=[i for i in proposals if str(i) not in votes]
    counts=Counter(r['team'] for r in dec if r['id'])
    st.subheader('Ball review  /  V4.3')
    for col,k,v in zip(st.columns(4),['To review','Accepted','Control frames','Possible passes'],[len(pending),sum(v=='accept' for v in votes.values()),sum(counts.values()),sum(e[-1]=='Possible pass' for e in events)]):col.metric(k,v)
    st.caption('Only accepted additions on the pitch enter the control checks. V4.2 results stay unchanged. Kit labels and track IDs are estimates.')
    if proposals:
        allframes=st.checkbox('Include reviewed frames',value=not pending,key=run+'all')
        queue=list(proposals) if allframes else pending
        queue.sort(key=lambda i:(priority[i]>.58,i))
        if queue:
            i=st.selectbox('Frame · near-player candidates first',queue,key=run+'frame',format_func=lambda i:f'{i}  /  {i/info["fps"]:.2f}s')
            w,h=json.loads((path/'size.json').read_text())
            x,y=proposals[i]
            if clip.is_file():
                from PIL import ImageDraw
                try:
                    for col,j in zip(st.columns(3),[max(0,i-2),i,min(info['frames']-1,i+2)]):
                        im=crop(str(clip),clip.stat().st_mtime_ns,j,x,y)
                        if i==j:
                            u=2*(x-max(0,min(round(x)-120,w-240)));v=2*(y-max(0,min(round(y)-75,h-150)))
                            ImageDraw.Draw(im).ellipse((u-18,v-18,u+18,v+18),outline='#00eaff',width=3)
                        col.image(im,caption=f'Frame {j}')
                except Exception as e:st.warning(f'Frame preview unavailable. {e}')
            st.caption(f"Frame {i}  ·  {votes.get(str(i),'pending')}  ·  {dec[i]['reason']}")
            for col,label,vote in zip(st.columns(3),['Accept ball','Reject','Undo decision'],['accept','reject',None]):
                if col.button(label,key=run+label+str(i)):
                    if vote:votes[str(i)]=vote
                    else:votes.pop(str(i),None)
                    tmp=file.with_suffix('.tmp');tmp.write_text(json.dumps(votes));tmp.replace(file);st.rerun()
    st.write(f"Control estimates  ·  Kit 1  {counts['Kit 1']} frames  ·  Kit 2  {counts['Kit 2']} frames")
    if events:st.dataframe([dict(zip('Start End From To From_kit To_kit Metres Seconds Event'.split(),e)) for e in events],hide_index=True)
    else:st.caption('No pass or turnover met the evidence checks.')
    a,b=st.columns(2)
    a.download_button('Reviewed control CSV',output('Frame State Kit ID Reason Decision',([i,r['status'],r['team'],r['id'],r['reason'],votes.get(str(i),'')] for i,r in enumerate(dec))),'reviewed_control.csv')
    b.download_button('Reviewed events CSV',output('Start End From To From_kit To_kit Metres Seconds Event',events),'reviewed_events.csv')
