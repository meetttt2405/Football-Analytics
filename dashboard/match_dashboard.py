"""Run with python -m streamlit run dashboard/match_dashboard.py from Football-Analytics."""
from pathlib import Path
import os, json, subprocess, shutil, tempfile
import pandas as pd

def browser_copy(src):
    info=src.stat()
    dest=src.parent/f"web_{src.stem}_{info.st_mtime_ns}_{info.st_size}.mp4"
    if dest.exists() and dest.stat().st_size:
        return dest
    try:
        import imageio_ffmpeg
        exe=imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError,RuntimeError):
        exe=shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("Install imageio-ffmpeg to enable playback.")
    with tempfile.NamedTemporaryFile(dir=src.parent,suffix=".mp4",delete=False) as f:
        tmp=Path(f.name)
    try:
        subprocess.run([exe,"-nostdin","-loglevel","error","-y","-i",str(src),
                        "-map","0:v:0","-an","-c:v","libx264","-threads","2",
                        "-preset","veryfast","-crf","21","-pix_fmt","yuv420p",
                        "-movflags","+faststart",str(tmp)],check=True,capture_output=True)
        if not tmp.stat().st_size:
            raise RuntimeError("Empty video")
        os.replace(tmp,dest)
    finally:
        tmp.unlink(missing_ok=True)
    return dest

def possession(df,teams):
    s=df.get("Possession_Team",pd.Series(dtype=str)).fillna("Unknown").astype(str).str.strip().replace("","Unknown")
    active=s[s!="Out of Play"]
    unassigned={"Unknown","Loose Ball","Possible Pass","Unassigned","None","Missing","Contested"}
    labels=list(dict.fromkeys([*teams,*[v for v in active.unique() if v not in unassigned]]))
    counts={t:int((active==t).sum()) for t in labels if t not in unassigned and t!="Out of Play"}
    return len(s),len(active),sum(counts.values()),counts,active[~active.isin(counts)].value_counts()

def root_dir():
    here=Path(__file__).resolve().parent
    return next((p for p in (here.parent if here.name=="dashboard" else here,Path.cwd(),here)
                 if (p/"run_match.py").is_file()),None)

import sys, re, hashlib, threading, time

def store_clip(root, upload):
    import cv2
    folder=root/"input_videos"
    if Path(upload.name).suffix.lower()!=".mp4" or not 0<upload.size<=200*1024**2:
        raise ValueError("Choose a nonempty MP4 up to 200 MB.")
    title=re.sub(r"[^a-zA-Z0-9_-]+","_",Path(upload.name.replace("\\","/")).stem).strip("_-")[:54] or "match"
    if re.fullmatch(r"CON|NUL|PRN|AUX|COM[0-9]|LPT[0-9]",title,re.I):
        title="clip_"+title
    digest=hashlib.sha256()
    with tempfile.NamedTemporaryFile(dir=folder,suffix=".part",delete=False) as f:
        tmp=Path(f.name)
        try:
            upload.seek(0)
            while chunk:=upload.read(1024*1024):
                f.write(chunk)
                digest.update(chunk)
        except Exception:
            f.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        cap=cv2.VideoCapture(str(tmp))
        try:
            if not cap.isOpened() or not cap.get(cv2.CAP_PROP_FPS)>0 or not cap.get(cv2.CAP_PROP_FRAME_COUNT)>0 or not cap.read()[0]:
                raise ValueError("This MP4 could not be decoded. Try a different video.")
        finally:
            cap.release()
        for stem in (title,title+"_"+digest.hexdigest()[:12]):
            p=folder/(stem+".mp4")
            if p.exists():
                if p.is_file() and p.stat().st_size==upload.size:
                    with p.open("rb") as f:
                        if hashlib.file_digest(f,"sha256").digest()==digest.digest():
                            return p
                continue
            if any((root/sub/stem).exists() for sub in ("data","outputs")) or any(q.stem.lower()==stem.lower() for q in folder.iterdir()):
                continue
            with p.open("xb") as target, tmp.open("rb") as src:
                shutil.copyfileobj(src,target)
            return p
        raise ValueError("This name already has saved results. Rename your upload.")
    finally:
        tmp.unlink(missing_ok=True)

def launch(root,clip,mode):
    logdir=root/"outputs"/clip.stem
    logdir.mkdir(exist_ok=True,parents=True)
    log=logdir/"analysis.log"
    args=[sys.executable,"-u","run_match.py","--video",clip.name]
    if mode:args.append(mode)
    env=dict(os.environ,FOOTBALL_VIDEO=clip.name,PYTHONUNBUFFERED="1",PYTHONIOENCODING="utf-8")
    with log.open("wb") as f:
        return subprocess.Popen(args,cwd=root,stdout=f,stderr=subprocess.STDOUT,env=env),log

def upload_panel(st,root,matches):
    @st.cache_resource
    def shared_job():
        return threading.Lock(),{}
    lock,job=shared_job()
    with lock:
        current=job.copy()
    if current:
        clip=current["clip"]
        code=current["proc"].poll()
        st.subheader(clip.name)
        if code is None:
            st.info("Analysis running on this computer. If a calibration window opens, match at least 4 spread-out pitch landmarks, press S to save, then Q to finish calibration. Let tracking windows finish on their own.")
        elif code==0:
            st.success("Analysis complete. Open the match below.")
        else:
            st.error("Analysis stopped. Check the last lines below. If tracking was interrupted, choose Rebuild tracking on retry.")
        with current["log"].open("rb") as f:
            f.seek(max(0,current["log"].stat().st_size-4000))
            tail=f.read().decode("utf-8","replace").splitlines()
        if tail:st.code("\n".join(tail[-10:]),language=None)
        if code is None:
            time.sleep(2)
            st.rerun()
        if st.button("View match" if code==0 else "Back to uploads",type="primary"):
            with lock:
                if job.get("proc") is current["proc"]:job.clear()
            if code==0:st.session_state["selected_match"]=clip.stem
            st.rerun()
        return True
    with st.expander("Upload or analyse a video",expanded=not matches):
        st.caption("Local processing • MP4 up to 200 MB • Start with a short, continuous wide shot.")
        file=st.file_uploader("Upload a match",type=["mp4"])
        saved=sorted([p.name for p in (root/"input_videos").iterdir() if p.is_file() and p.suffix.lower()==".mp4"])
        selected=None
        if file is None and saved:
            selected=st.selectbox("Or select an existing video",saved,index=None,placeholder="Choose a saved MP4")
        mode=st.radio("Processing",["Use cached tracking","Adjust calibration","Rebuild tracking"],horizontal=True)
        flag={"Use cached tracking":"","Adjust calibration":"--calibrate","Rebuild tracking":"--retrack"}[mode]
        st.caption("New clips open a separate calibration window. Rebuilding replaces this clip’s tracking results.")
        if st.button("Analyse video",type="primary",disabled=file is None and not selected):
            try:
                with lock:
                    if not job:
                        clip=store_clip(root,file) if file is not None else root/"input_videos"/selected
                        proc,log=launch(root,clip,flag)
                        job.update(proc=proc,log=log,clip=clip)
                st.rerun()
            except (OSError,ValueError,ImportError) as exc:
                st.error(str(exc))
    return False

def main():
    import streamlit as st
    st.set_page_config(page_title="Touchline | Match review",page_icon="⚽",layout="wide")
    from html import escape
    def switch_theme():
        st.session_state["touchline_cream"]=not st.session_state.get("touchline_cream",True)
    cream=st.session_state.get("touchline_cream",True)
    with st.container(horizontal=True,vertical_alignment="center",key="brandbar"):
        brand=st.container()
        st.button("Dark theme" if cream else "Red & cream",icon=":material/dark_mode:" if cream else ":material/light_mode:",on_click=switch_theme,key="palette_swap")
    if cream:
        st.html("""<style>
        .stApp,[data-testid="stHeader"],[data-testid="stBottom"]{background:#fff6e4!important;color:#311b1a!important;color-scheme:light}
        .stApp :is(h1,h2,h3,h4,h5,h6,[data-testid=stWidgetLabel],label,[data-testid=stCaptionContainer],summary),
        [data-testid=stToolbar] button{color:#412323!important}
        .stApp .wordmark,.stApp .hero,.stApp h3,.stApp .tag{color:#a71928!important}
        .wordmark svg{stroke:#bb1e2f}
        .stApp .tile,.stApp .breakdown{background:#fffaf0;border-color:#e5cdb6;box-shadow:0 3px 7px #5b200507}
        .stApp .tile b{color:#991624}
        .stApp .tile svg{color:#b51b2b}
        .stApp .tile:nth-child(3){background:linear-gradient(110deg,#a20e21,#c62836);border-color:#a00f20;color:#fff7e3}
        .stApp .tile:nth-child(3) :is(svg,b){color:#fff7e3}
        .stApp .tile:nth-child(3) .detail{opacity:.94}
        .stApp .breakdown hr{border-color:#e6cfb9}
        .stApp [data-testid=stExpander] details{background:#fff9ee;border-color:#e2cab1}
        .stApp [data-testid=stExpander] summary:hover{background:#f6e5cd}
        .stApp [data-baseweb=select]>div,.stApp [data-baseweb=input],.stApp [data-baseweb=base-input],
        .stApp [data-testid=stFileUploaderDropzone]{background:#fffaf0!important;color:#3b1e1f!important;border-color:#dfc6ad!important}
        .stApp [data-baseweb=select] :is(svg,input),.stApp [data-testid=stFileUploaderDropzone] small{color:#613833!important;fill:currentColor}
        .stApp [data-testid=stRadio] [data-baseweb=radio]>div:first-child{background:#cfbca8}
        .stApp [data-testid=stRadio] [data-baseweb=radio]:has(input:checked)>div:first-child{background:#bc1b2f}
        .stApp [data-testid=stRadio] [data-baseweb=radio]>div:first-child>div{background:#fffaf0}
        .stApp [data-baseweb=tab-list]{border-color:#e7d2bb}
        .stApp [role=tab]{color:#60463d}
        .stApp [role=tab][aria-selected=true],.stApp [role=tab]:hover{color:#ab1323!important}
        .stApp [data-baseweb=tab-highlight]{background:#bb1e2f!important}
        .stApp [data-baseweb=tab-border]{background:#e7d2bb}
        .stApp button[kind=secondary],.stApp [data-testid=stDownloadButton] button{border-color:#d9b9a0;background:#fffaf0;color:#a21422}
        .stApp button[kind=primary],.stApp .st-key-palette_swap button,.stApp button[kind=secondary]:hover,.stApp [data-testid=stDownloadButton] button:hover{border-color:#ac1725;color:#fff9e8;background:#ae1627}
        .stApp .st-key-palette_swap button:hover{background:#83121d}
        .stApp [data-testid=stAlertContainer]{background:#f7e8d2;color:#44211f}
        .stApp [data-testid=stAlertContainer] p{color:#44211f}
        [data-baseweb=popover] [role=listbox],[data-baseweb=popover] [role=option]{background:#fff9ed!important;color:#412323!important}
        [data-baseweb=popover] [role=option]:hover,[data-baseweb=popover] [role=option][aria-selected=true]{background:#f5dfcb!important}
        .stApp [data-testid=stRadioOption]>div>div:first-child{background:#fffaf0!important;border:1px solid #b89c83!important}
        .stApp [data-testid=stRadioOption][data-selected]>div>div:first-child{background:#b91b2f!important;border-color:#b91b2f!important}
        .stApp [data-testid=stRadioOption]>div>div:first-child>div{background:#fffaf0!important}
        .stApp [data-testid=stTab][aria-selected=true]{border-bottom:3px solid #ae1627!important;box-shadow:none!important}
        .stApp [data-testid=stTab][aria-selected=true]::after{background:#ae1627!important}
        .stApp [data-testid=stSelectbox] [role=group],.stApp [data-testid=stMultiSelect] [role=group]{background:#fffaf0!important;border-color:#d8bfa3!important}
        .stApp [role=combobox], .stApp [role=group] button[aria-haspopup=listbox]{background:transparent!important;color:#471b1d!important}
        .stApp [role=combobox]::placeholder{color:#805d4d!important}
        [role=listbox][data-rac],[role=option][data-rac]{background:#fffaf0!important;color:#471b1d!important}
        [role=option][data-rac]:is(:hover,[data-focused],[data-selected]){background:#f4e0c4!important}
        </style>""")
    brand.markdown("""<style>
    .st-key-brandbar{padding-bottom:9px;border-bottom:1px solid #849eae3d}
    .st-key-palette_swap button{border-radius:24px;padding:.36em 1.1em}
    @media(max-width:650px){.st-key-brandbar .wordmark{font-size:14px;letter-spacing:.08em;gap:6px}.st-key-brandbar .wordmark svg{width:26px}.st-key-palette_swap button{padding:.2em .6em}}

    .block-container{max-width:1480px;padding:3.7rem 4% 4rem}
    .mast,.pair,.keyrow,.ruler{display:flex;align-items:center;justify-content:space-between;gap:10px}
    .wordmark{display:flex;align-items:center;gap:12px;font-size:20px;font-weight:850;letter-spacing:.14em}
    .wordmark svg{width:39px}
    .mast{padding:4px 0}
    .tag,.keyrow,.detail,.ruler{font-size:13px;color:inherit;opacity:.8}
    .tag,.ruler{font-family:monospace;letter-spacing:.08em}
    .dot{display:inline-block;width:9px;height:9px;border-radius:3px;margin-right:8px}
    .hero{font-size:clamp(29px,3vw,42px);font-weight:770;letter-spacing:-.045em;line-height:1.18;margin-top:10px}
    .deck{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px}
    .tile,.breakdown{border:1px solid #879daf38;background:#789bb010;border-radius:16px;padding:17px 20px}
    .tile:nth-child(3){background:linear-gradient(115deg,#19cb9625,#1e947214);border-color:#38d7a859}
    .pair{font-weight:600;font-size:14px}
    .tile b{font-size:clamp(26px,2.6vw,40px);letter-spacing:-.045em;font-weight:720;display:block;line-height:1.35;font-variant-numeric:tabular-nums}
    .tile svg{width:21px;height:21px;color:#25bb90}
    .track{display:flex;overflow:hidden;height:13px;border-radius:5px;margin:14px 0;background:#8396ab30}
    .keyrow{padding:6px 0;opacity:1;font-variant-numeric:tabular-nums}
    .keyrow strong{margin-left:auto}
    .keyrow span:last-child{min-width:57px;text-align:right}
    .breakdown hr{margin:14px 0;border-color:#879daf38}
    .band{margin:15px 0 2px;height:24px;border-radius:5px;overflow:hidden;display:flex;background:#8396ab20}
    .ruler{font-size:11px;letter-spacing:0}
    .legend{display:flex;gap:14px;flex-wrap:wrap;font-size:12px}
    video{border-radius:13px;background:#081115}
    [data-testid=stMetricValue]{font-weight:700}
    [data-testid=stTabs] button[role=tab] p{font-weight:600}
    [data-testid=stTabs] [role=tablist]{gap:25px}
    [data-testid=stDownloadButton] button{border-radius:9px}
    [data-testid=stHeadingWithActionElements] h3{font-size:1.21rem;letter-spacing:-.02em}
    @media(max-width:800px){.deck{grid-template-columns:1fr 1fr;gap:8px}.tile{padding:12px}.tile svg,.mast .tag{display:none}.pair{font-size:13px}.detail{font-size:12px}.block-container{padding-inline:4%}}
    </style><div class="mast"><div class="wordmark"><svg viewBox="0 0 44 32" fill="none" stroke="#47dcb1" stroke-width="2"><rect x="1" y="1" width="42" height="30" rx="5"/><path d="M22 1v30M1 9h7v14H1M43 9h-7v14h7"/><circle cx="22" cy="16" r="6"/></svg>TOUCHLINE</div><span class="tag">FOOTBALL ANALYTICS &nbsp; / &nbsp; MATCH REVIEW</span></div>""",unsafe_allow_html=True)
    root=root_dir()
    if root is None:
        st.error("Launch from the Football-Analytics folder with data and outputs inside it.")
        return
    for folder in ("input_videos","data","outputs"):
        (root/folder).mkdir(exist_ok=True)
    files=["velocity_possession.csv","advanced_possession.csv","player_metrics.csv","pass_detection.csv"]
    matches=sorted([d.name for d in (root/"data").iterdir() if d.is_dir() and
                    (any((d/f).exists() for f in files) or (root/"outputs"/d.name/"videos/full_tactical_replay.mp4").exists())])
    if upload_panel(st,root,matches):return
    if not matches:
        st.info("Upload a clip above to start your first analysis.")
        return
    left,right,controls=st.columns([1.1,1,1.55],vertical_alignment="center")
    left.markdown('<div class="hero">Match review</div>',unsafe_allow_html=True)
    key=right.selectbox("Processed match",matches,key="selected_match")
    mode=None
    data=root/"data"/key
    output=root/"outputs"/key
    # Touchline V6 team shape
    if st.toggle("V6 team shape", value=False, key="shape6_"+str(key)):
        from runpy import run_path
        run_path(str(root/"touchline_v6/shape.py"))["show"](data)
        return
    # Touchline V5 verification
    if (data/"review_v43/selected.json").is_file() and (root/"touchline_v5/view.py").is_file():
        if st.toggle("V5 verification",value=True,key="v5_"+str(key)):
            from runpy import run_path
            run_path(str(root/"touchline_v5/view.py"))["show"](data)
            return
    # Touchline 4.3 review
    if (data/"review_v43"/"selected.json").exists() and (root/"touchline_v43/panel.py").exists():
        if st.toggle("V4.3 ball review",value=True,key="review43_"+str(key)):
            from runpy import run_path
            run_path(str(root/"touchline_v43/panel.py"))["show"](data)
            return
    # Touchline 4.2 switch
    if (data/"review_v42"/"summary.json").is_file() and (root/"touchline_v42"/"view.py").exists():
        if st.toggle("V4.2 player & possession review",value=True,key="touchline42_"+str(key)):
            from runpy import run_path
            run_path(str(root/"touchline_v42"/"view.py"))["show"](data)
            return
    def read(name):
        p=data/name
        if p.exists():
            try:return pd.read_csv(p)
            except pd.errors.EmptyDataError:pass
            except (ValueError,OSError) as e:st.warning(f"{name} could not be read. {e}")
        return pd.DataFrame()
    teams=[]
    if (data/"match.json").exists():
        try:teams=list(json.loads((data/"match.json").read_text(encoding="utf-8-sig"))["team_names"].values())
        except (KeyError,ValueError,AttributeError,OSError):st.warning("Using team labels from the CSV files.")
    report=data/"v3_run.json"
    show_replay=True
    if report.exists():
        try:
            info=json.loads(report.read_text(encoding="utf8"))
        except (OSError, ValueError):
            info={}
        if not info.get("complete"):
            st.warning("Analysis is in progress or stopped early. Run analysis again if it stopped.")
            return
        show_replay=info["replay"]
        if not show_replay:
            st.info("Replay skipped on the latest run. Analyse with replay enabled to refresh it.")
    else:
        st.caption("Earlier results · Run analysis with cached tracking to update this match to V3.")
    stats=read("player_metrics.csv")
    events=read("pass_detection.csv")
    options={label:name for label,name in zip(["Velocity","Distance"],files[:2]) if (data/name).exists()}
    adaptive=(data/"review_v32"/"summary.json").is_file()
    if adaptive:options={"Adaptive V3.2":"review_v32/possession_review.csv",**options}
    if options:
        mode=controls.radio("Possession method",list(options),horizontal=True)
        df=read(options[mode])
        if mode=="Adaptive V3.2":
            df["V3_Team"]=df.Possession_Team
            df["Possession_Team"]=df.Review_Team
            df["V3_ID"]=df.Player_ID
            df["Player_ID"]=df.Review_ID
            events=read("review_v32/pass_review.csv")
    else:df=pd.DataFrame()
    if "Team" in stats:teams+=stats.Team.dropna().astype(str).unique().tolist()
    total,active,assigned,counts,other=possession(df,teams)
    n_pass=int(events.Event.eq("Possible Completed Pass").sum()) if "Event" in events else None
    if adaptive and mode=="Adaptive V3.2":
        n_pass=int((events.Event.eq("Possible Completed Pass") & events.Review.eq("Supported candidate")).sum())
    icons=['M3 4h18v16H3z M12 4v16 M3 9h4v6H3 M21 9h-4v6h4','M5 12l5 5L20 6','M3 20V12M9 20V5M15 20V9M21 20V3','M3 18L19 5M9 5h10v10']
    cards=[('Active frames',f'{active:,}' if total else '—',f'{total-active:,} out of play'),
           ('Assigned frames',f'{assigned:,}' if total else '—',f'{active-assigned:,} unassigned'),
           ('Possession coverage',f'{assigned/active:.1%}' if active else '—','Of all active frames'),
           ('Possible completions',str(n_pass) if n_pass is not None else '—','Adaptive pass review' if mode=='Adaptive V3.2' else 'Velocity pass review')]
    html='<div class="deck">'
    for (title,value,note),icon in zip(cards,icons):
        html+=f'<div class="tile"><div class="pair">{title}<svg viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.8" fill="none" stroke-linecap="round" stroke-linejoin="round"><path d="{icon}"/></svg></div><b>{value}</b><div class="detail">{note}</div></div>'
    st.markdown(html+'</div>',unsafe_allow_html=True)
    palette=['#365c88','#bd1b30','#693d74','#aa5611'] if cream else ['#649efe','#52e2b3','#c28df9','#fcab74']
    colors={t:palette[i%len(palette)] for i,t in enumerate(counts)}
    neutral='#cfbda4' if cream else '#78869a'
    def swatch(c):
        return f'<i class="dot" style="background:{c}"></i>'
    def clock(t):
        t=max(0,int(t))
        return f'{t//60:02d}:{t%60:02d}'
    def timeline():
        if not total:return
        labels=df.Possession_Team.fillna("Unknown").astype(str).str.strip()
        seq=[colors.get(x,'#313944' if x=='Out of Play' else neutral) for x in labels]
        from itertools import groupby
        track=''.join(f'<span style="flex:{sum(1 for _ in g)};background:{c}"></span>' for c,g in groupby(seq))
        timed='Time' in df and df.Time.notna().any()
        ticks=[clock(df.Time.max()*i/4) if timed else f'F{round((total-1)*i/4)}' for i in range(5)]
        legend=''.join(f'<span>{swatch(c)}{escape(str(t))}</span>' for t,c in colors.items())
        legend+=f'<span>{swatch(neutral)}Unassigned</span>'
        if total>active:legend+=f'<span>{swatch("#313944")}Out of play</span>'
        st.markdown('<div class="pair">Possession timeline</div><div class="band">'+track+'</div><div class="ruler">'+''.join('<span>'+x+'</span>' for x in ticks)+'</div><div class="legend">'+legend+'</div>',unsafe_allow_html=True)
    tab,heat,passes,players=st.tabs(["Replay & possession","Team heatmaps","Pass review","Player stats"])
    with tab:
        a,b=st.columns([2,1])
        with a:
            st.subheader("Tactical replay")
            web=None
            video=output/"videos/full_tactical_replay.mp4"
            if show_replay and video.is_file():
                try:
                    with st.spinner("Preparing browser playback…"):
                        web=browser_copy(video)
                    st.video(str(web))
                    timeline()
                except (RuntimeError,OSError,subprocess.SubprocessError):
                    st.warning("Browser conversion failed. Open the original replay in your video player.")
                    st.code(str(video))
                if video.stat().st_size<100_000_000:
                    st.download_button("Download tactical replay",video.read_bytes(),video.name,"video/mp4")
            else:st.info("No full replay was exported for this match.")
        with b:
            st.subheader("Active play")
            if active:
                parts=[(t,n,colors[t]) for t,n in counts.items()]+[('Unassigned',active-assigned,neutral)]
                bars=''.join(f'<span style="width:{100*n/active}%;background:{c}"></span>' for t,n,c in parts)
                html=f'<div class="breakdown"><div class="pair">Frame distribution<span class="detail">{active:,} active</span></div><div class="track">{bars}</div>'
                for t,n,c in parts:
                    html+=f'<div class="keyrow"><span>{swatch(c)}{escape(str(t))}</span><strong>{n:,}</strong><span>{n/active:.1%}</span></div>'
                if assigned:
                    shares=' · '.join(f'{escape(str(t))} {n/assigned:.1%}' for t,n in counts.items())
                    html+=f'<hr><div class="pair">Assigned frames only</div><div class="detail">{shares}</div>'
                if len(other):
                    html+='<hr><div class="pair">Unassigned frames</div>'
                    for t,n in other.items():
                        html+=f'<div class="keyrow"><span>{escape(str(t))}</span><strong>{n:,}</strong></div>'
                st.markdown(html+'</div>',unsafe_allow_html=True)
            else:st.info("No active frames to compare.")
            if total:
                st.download_button("Download possession CSV",df.to_csv(index=False),Path(options[mode]).name,"text/csv")
        with st.expander("Tracking and scoring notes"):
            if report.exists():
                st.write(f"Ball tracker V3 estimated positions in {info['positions']:,} of {info['frames']:,} frames, including {info['visual']:,} local visual matches.")
            st.write("Possession uses visual candidates. Predictions, optical flow and interpolation alone cannot establish possession. Coverage measures how often a team was assigned.")
            if adaptive:
                st.write("Adaptive V3.2 checks V3 assignments against player proximity and movement. Scores from 0 to 100 indicate evidence strength. They are not probabilities. ID links remain provisional.")
    with heat:
        st.subheader("Observed player locations")
        st.caption("Warmer areas show more observations. Read each map separately. Camera coverage affects the result.")
        maps=sorted((output/"graphs").glob("team_*_heatmap.png"))
        cols=st.columns(2)
        for i,img in enumerate(maps):
            with cols[i%2]:
                st.image(str(img),width="stretch")
                st.download_button("Download map",img.read_bytes(),img.name,"image/png",key=img.name)
        if not maps:st.info("No heatmaps were exported for this match.")
    def table(frame,name):
        if frame.empty:
            st.info("No records available for this match.")
            return
        view=frame
        for col in ("Team","From_Team","Event"):
            if col in frame:
                picked=st.multiselect(col.replace("_"," "),sorted(frame[col].dropna().astype(str).unique()),key=key+name+col)
                if picked:view=view[view[col].astype(str).isin(picked)]
        st.dataframe(view,hide_index=True,width="stretch")
        st.download_button("Download filtered CSV",view.to_csv(index=False),name,"text/csv",key=name)
    with passes:
        st.subheader("Pass review")
        if not events.empty and web is not None and "Time" in df and "Frame" in df:
            def event_name(i):
                r=events.iloc[i]
                return f"#{i+1}   ·   {r.From_Team}   ·   ID {int(r.Passer_ID)} → {int(r.Receiver_ID)}   ·   Frames {int(r.Start_Frame)}–{int(r.End_Frame)}"
            picked=st.selectbox("Watch a candidate",range(len(events)),index=None,format_func=event_name,key=f"event_{key}_{mode}")
            if picked is not None:
                r=events.iloc[picked]
                end=r.get("Reception_frame")
                if pd.isna(end):end=r.End_Frame
                times=df.set_index("Frame").Time
                start_s=times.get(r.Start_Frame)
                end_s=times.get(end)
                if pd.notna(start_s) and pd.notna(end_s):
                    st.video(str(web),start_time=max(0,int(start_s)-1),end_time=int(end_s)+2)
                    st.caption(f"Release near {start_s:.2f} s · Estimated reception near {end_s:.2f} s · {r.get('Review',r.Event)}")

        st.caption("Events use velocity-based possession. Check the start and end frames in the replay before counting a pass as completed.")
        if adaptive and mode=="Adaptive V3.2":
            st.caption("All V3 candidates are shown. The count above includes supported completions only. Distance and speed use original V3 timing.")
            table(events,"pass_review.csv")
        else:table(events,"pass_detection.csv")
    with players:
        st.subheader("Visible player tracks")
        st.caption("Distance and speed are estimates for visible track segments. A player can receive multiple tracking IDs.")
        table(stats,"player_metrics.csv")
        if adaptive:
            st.subheader("Suggested ID links")
            st.caption("Player metrics and replay keep the original tracks.")
            table(read("review_v32/id_links.csv"),"id_links.csv")

if __name__=="__main__":main()
