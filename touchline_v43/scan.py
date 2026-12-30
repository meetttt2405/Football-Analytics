"""Touchline 4.3: resumable review for processed clips. No changes to the base pipeline."""
import os, sys, math, subprocess as sp, csv, json, hashlib, shutil, argparse
from pathlib import Path
from collections import Counter,deque
from itertools import groupby,zip_longest,chain
from contextlib import contextmanager
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','OPENCV_FFMPEG_THREADS'):
    os.environ[key]='1'
from PIL import Image,ImageDraw,ImageFilter,ImageChops
try:
    from imageio_ffmpeg import get_ffmpeg_exe
    ff=get_ffmpeg_exe()
except (ImportError,RuntimeError):
    ff=shutil.which('ffmpeg')
if not ff:sys.exit('Install imageio-ffmpeg in the project environment.')
BLOCK=120
def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:yield from csv.DictReader(f)
def write(path,obj):
    tmp=path.with_suffix('.part')
    tmp.write_text(json.dumps(obj,separators=(',',':'),allow_nan=False),encoding='utf8')
    tmp.replace(path)
def load(path):return json.loads(path.read_text(encoding='utf8'))
def coord(r):
    try:
        x,y=float(r['Ball_X']),float(r['Ball_Y'])
        if math.isfinite(x+y) and r['Status']=='Visual_Candidate':return [x,y]
    except ValueError:pass
def people():
    def joined():
        for a,b in zip_longest(read(previous),read(current)):
            if not a or not b or (a['Frame'],a['Track_ID'])!=(b['Frame'],b['Original_ID']):
                raise ValueError('Mismatched tracking versions. Refresh V4.2 first.')
            if b['Role']=='Player':
                yield int(a['Frame']),[b['Review_ID'],b['Kit'],float(a['X']),float(a['Y']),float(a['Height_px']),a['Source']]
    for i,g in groupby(joined(),lambda z:z[0]):yield i,[x[1] for x in g]
def gaps():
    last=None
    for i,r in enumerate(read(ball)):
        if int(r['Frame'])!=i:raise ValueError('Incomplete ball frames')
        p=coord(r)
        if p:
            if last:
                j,q=last
                if 1<i-j<=round(.25*fps)+1 and math.dist(p,q)<=(i-j)*width*1.1/fps:
                    for k in range(j+1,i):
                        yield k,[x+(y-x)*(k-j)/(i-j) for x,y in zip(q,p)]
            last=i,p
def peak(im,p):
    # Test a small neighbourhood only where short gaps have observations on both sides.
    x,y=map(round,p)
    scale=im.width/1920
    radius=max(6,round(13*scale))
    pad=radius+max(8,round(11*scale))
    if min(x,y,im.width-x,im.height-y)<pad:return
    crop=im.crop((x-pad,y-pad,x+pad+1,y+pad+1)).filter(ImageFilter.GaussianBlur(.7))
    high=ImageChops.subtract(crop,crop.filter(ImageFilter.BoxBlur(max(3,round(6*scale)))))
    rad=max(3,round(5*scale))
    best=0;found=None
    for v in range(pad-radius,pad+radius+1):
        for u in range(pad-radius,pad+radius+1):
            a=high.getpixel((u,v))
            if a<29:continue
            b=crop.getpixel((u,v))
            if b<142:continue
            ring=[crop.getpixel((u+dx,v+dy)) for dx,dy in ((rad,0),(-rad,0),(0,rad),(0,-rad),(rad,rad),(-rad,rad),(-rad,-rad),(rad,-rad))]
            if b-sorted(ring)[-2]<22:continue
            score=a-.95*math.hypot(u-pad,v-pad)
            if score>best:best=score;found=[x+u-pad,y+v-pad]
    return found
def sync_args():
    # Query the very same executable that will decode the clip.
    flags=set()
    with sp.Popen([ff,'-hide_banner','-h','full'],stdout=sp.PIPE,stderr=sp.STDOUT) as probe:
        for line in probe.stdout:
            token=line.strip().split(None,1)
            if token: flags.add(token[0].split(b'[',1)[0].split(b':',1)[0])
    if b'-fps_mode' in flags:return ['-fps_mode','passthrough']
    if b'-vsync' in flags:return ['-vsync','0']
    # Some builds suppress full help. Prefer the current option in that case.
    return ['-fps_mode','passthrough']

@contextmanager
def decoder(start,render=False):
    filters=f'trim=start_frame={start}'
    if render:filters+=',scale=960:-2:flags=fast_bilinear'
    codec='ppm' if render else 'pgm'
    cmd=[ff,'-nostdin','-loglevel','error','-threads','1','-filter_threads','1','-i',str(clip),'-an','-vf',filters,*sync_args(),'-threads','1','-c:v',codec,'-f','image2pipe','-']
    proc=sp.Popen(cmd,stdout=sp.PIPE)
    def next_frame():
        if proc.stdout.readline().strip()!=(b'P6' if render else b'P5'):
            raise SystemExit('FFmpeg stopped. Check the message above. Existing checkpoints were kept.')
        w,h=map(int,proc.stdout.readline().split())
        if proc.stdout.readline().strip()!=b'255' or w*h>18000000:raise ValueError('Unsupported frame')
        buf=proc.stdout.read(w*h*(3 if render else 1))
        return Image.frombytes('RGB' if render else 'L',(w,h),buf)
    try:
        yield next_frame
        if proc.stdout.read(1) or proc.wait():raise ValueError('Video and saved frame counts differ')
    finally:
        proc.stdout.close()
        if proc.poll() is None:proc.kill()
        proc.wait()
def block(i):return folder/f'frames-{i:08}.json'
def part(i):return folder/f'video-{i:08}.mp4'
def analyse():
    global width
    start=next((i for i in starts if not block(i).exists()),n)
    print('Analysis checkpoint',start,'/',n,flush=True)
    if start==n:return
    groups=people();nextgroup=next(groups,(n,[]))
    while nextgroup[0]<start:nextgroup=next(groups,(n,[]))
    state=read(current.parent/'possession.csv');balls=read(ball)
    for _ in range(start):next(state);next(balls)
    with decoder(start) as get:
        first=get()
        width=first.width
        write(folder/'size.json',[width,first.height])
        holes=gaps();gap=next(holes,(n,None))
        while gap[0]<start:gap=next(holes,(n,None))
        batch=[]
        for i in range(start,n):
            im=first if i==start else get()
            r=next(state);b=next(balls)
            if int(r['Frame'])!=i or int(b['Frame'])!=i:raise ValueError('Frame mismatch')
            pts=[]
            if nextgroup[0]==i:
                pts=nextgroup[1];nextgroup=next(groups,(n,[]))
            pos=coord(b);kind='V4' if pos else 'Missing'
            if gap[0]==i:
                pos=peak(im,gap[1])
                if pos:kind='Proposed'
                gap=next(holes,(n,None))
            batch.append([i,pts,pos,kind,r['State'],r['Review_ID']])
            if len(batch)==BLOCK and i+1<n:
                write(block(i+1-len(batch)),batch);batch=[]
                print('Saved',i+1,'/',n,flush=True)
                if args.pause_after and i+1-start>=args.pause_after:print('Paused safely. Omit --pause-after to continue.');sys.exit(0)
        if next(balls,None) or next(state,None):raise ValueError('CSV longer than video metadata')
    write(block(n-len(batch)),batch)
def summarize():
    counts=Counter()
    temp=folder/'positions.tmp'
    with temp.open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['Frame','Players','Ball_X','Ball_Y','Evidence','V42_State','V42_Control_ID'])
        for j in starts:
            for i,pts,p,k,state,key in load(block(j)):
                counts[k]+=1
                w.writerow([i,len(pts),*(p or ['','']),k,state,key])
    if sum(counts.values())!=n:raise ValueError('Checkpoint length mismatch')
    temp.replace(folder/'positions.csv')
    write(folder/'summary.json',dict(frames=n,ball=counts))
    print('Ball review',dict(counts),'| new proposals are excluded from possession')
    print('Saved',folder/'positions.csv',flush=True)

def annotate(im,row,w,h):
    i,pts,p,k,state,control=row
    out=Image.new('RGB',(im.width,im.height+40),(20,23,30))
    out.paste(im,(0,40))
    draw=ImageDraw.Draw(out)
    def xy(x,y):return round(x*im.width/w),40+round(y*im.height/h)
    draw.text((12,10),f'TOUCHLINE    {i+1} / {n}      {i/fps:.1f}s     |    V4.2  {state}  {control}',fill='white',font_size=16)
    draw.text((590,11),'V4 ball',fill='#ffe05b',font_size=15)
    draw.text((668,11),'Proposed',fill='#58f3ff',font_size=15)
    draw.text((775,11),'Kit 1',fill='#ff7777',font_size=15)
    draw.text((836,11),'Kit 2',fill='#fff5ce',font_size=15)
    for key,kit,x,y,L,source in pts:
        a,b=xy(x,y);c='#ff525e' if kit=='Kit 1' else '#fff5ce'
        r=max(5,round(.2*L*im.height/h))
        draw.ellipse((a-r,b-3,a+r,b+3),outline=c,width=2)
        if key==control:draw.ellipse((a-r-3,b-6,a+r+3,b+6),outline='#ffe05b',width=2)
        draw.text((a,max(44,b-L*im.height/h-6)),key,anchor='mm',fill=c,stroke_width=1,stroke_fill='#111111',font_size=12)
    if p:
        a,b=xy(*p)
        for r,c in [(11,'#101010'),(10,'#ffe05b' if k=='V4' else '#58f3ff')]:
            draw.ellipse((a-r,b-r,a+r,b+r),outline=c,width=2)
    return out
def render():
    w,h=load(folder/'size.json')
    start=next((i for i in starts if not part(i).is_file()),n)
    print('Video checkpoint',start,'/',n,flush=True)
    if start<n:
        with decoder(start,True) as get:
            for j in range(start,n,BLOCK):
                tmp=folder/'incomplete.mp4'
                proc=None
                try:
                    for row in load(block(j)):
                        image=annotate(get(),row,w,h)
                        if proc is None:
                            proc=sp.Popen([ff,'-nostdin','-loglevel','error','-y','-threads','1','-filter_threads','1','-f','rawvideo','-pix_fmt','rgb24','-video_size',f'{image.width}x{image.height}','-framerate',str(fps),'-i','pipe:0','-an','-c:v','libx264','-preset','ultrafast','-pix_fmt','yuv420p','-crf','20','-threads','1',str(tmp)],stdin=sp.PIPE)
                        proc.stdin.write(image.tobytes())
                    proc.stdin.close()
                    if proc.wait()!=0:raise RuntimeError('Encoding failed. Retry with the same command.')
                    tmp.replace(part(j))
                finally:
                    if proc and proc.poll() is None:proc.kill();proc.wait()
                print('Encoded',min(n,j+BLOCK),'/',n,flush=True)
                if args.pause_after and j+BLOCK-start>=args.pause_after and j+BLOCK<n:
                    print('Export paused. Omit --pause-after to resume.');sys.exit(0)
    manifest=folder/'parts.txt'
    manifest.write_text(''.join(f"file '{part(j).name}'\n" for j in starts),encoding='ascii')
    dest=Path('outputs')/clip.stem/'videos'/'touchline_v43.mp4'
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix('.partial.mp4')
    sp.run([ff,'-nostdin','-loglevel','error','-y','-f','concat','-safe','1','-i',str(manifest),'-c','copy','-movflags','+faststart',str(tmp)],check=True)
    report=sp.check_output([ff,'-nostdin','-loglevel','error','-progress','pipe:1','-i',str(tmp),'-map','0:v','-c','copy','-f','null','-'],text=True)
    if [int(v[6:]) for v in report.splitlines() if v.startswith('frame=')][-1]!=n:raise RuntimeError('Wrong output frame count')
    tmp.replace(dest)
    print('Verified',n,'frames. Saved',dest)
def main():
    global clip,ball,previous,current,folder,n,fps,starts,args
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video',required=True)
    parser.add_argument('--export',action='store_true')
    parser.add_argument('--pause-after',type=int,help='Pause after at least this many new frames at a block boundary')
    args=parser.parse_args()
    clip=Path('input_videos')/Path(args.video).name
    d=Path('data')/clip.stem
    previous=d/'review_players_v41/people.csv'
    current=d/'review_v42/people.csv'
    ball=d/'review_v4/ball_tracking_v4.csv'
    summary=current.parent/'summary.json'
    if not clip.is_file() or not summary.is_file():sys.exit('From the project root, use a clip with completed V4.2 results.')
    info=load(summary)
    if info['video']!=clip.name:sys.exit('Clip name differs from V4.2.')
    if (d/'match.json').exists():
        cfg=json.loads((d/'match.json').read_text(encoding='utf-8-sig'))
        if cfg.get('source_size',clip.stat().st_size)!=clip.stat().st_size:sys.exit('Video size differs from saved match.')
    n=int(info['frames']);fps=float(info['fps'])
    if n<1 or not 1<=fps<=240:sys.exit('Invalid match metadata')
    starts=range(0,n,BLOCK)
    digest=hashlib.sha256(b'Touchline43-1')
    for path in [clip,previous,current,ball,summary,current.parent/'possession.csv']:
        with path.open('rb') as f:
            for buf in iter(lambda:f.read(1024*512),b''):digest.update(buf)
    folder=d/'review_v43'/digest.hexdigest()[:16]
    folder.mkdir(parents=True,exist_ok=True)
    analyse();summarize()
    write(folder.parent/"selected.json",dict(run=folder.name))
    if args.export:render()
if __name__=='__main__':main()
