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
    st.markdown("""<style>
    .block-container{max-width:1380px;padding-top:3.5rem}
    .brand{color:#168666;letter-spacing:.16em;font-size:.82rem;font-weight:800}
    [data-testid="stMetric"]{border:1px solid #819b922f;border-radius:12px;padding:14px 18px}
    [data-testid="stMetricValue"]{font-weight:650;letter-spacing:-.04em}
    video{border-radius:10px;background:#10221d}
    </style><div class="brand">TOUCHLINE &nbsp; / &nbsp; FOOTBALL ANALYTICS</div>""",unsafe_allow_html=True)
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
    left,right=st.columns([3,2])
    left.title("Match review")
    key=right.selectbox("Processed match",matches,key="selected_match")
    data=root/"data"/key
    output=root/"outputs"/key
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
    stats=read("player_metrics.csv")
    events=read("pass_detection.csv")
    options={label:name for label,name in zip(["Velocity","Distance"],files[:2]) if (data/name).exists()}
    if options:
        mode=st.radio("Possession method",list(options),horizontal=True)
        df=read(options[mode])
    else:df=pd.DataFrame()
    if "Team" in stats:teams+=stats.Team.dropna().astype(str).unique().tolist()
    total,active,assigned,counts,other=possession(df,teams)
    n_pass=int(events.Event.eq("Possible Completed Pass").sum()) if "Event" in events else None
    cards=st.columns(4)
    for c,label,value in zip(cards,["Active frames","Assigned frames","Possession coverage","Possible completed passes"],
        [f"{active:,}" if total else "—",f"{assigned:,}" if total else "—",f"{assigned/active:.1%}" if active else "—",n_pass if n_pass is not None else "—"]):
        c.metric(label,value)
    st.write("")
    tab,heat,passes,players=st.tabs(["Replay & possession","Team heatmaps","Pass review","Player stats"])
    with tab:
        a,b=st.columns([2,1])
        with a:
            st.subheader("Tactical replay")
            video=output/"videos/full_tactical_replay.mp4"
            if video.is_file():
                try:
                    with st.spinner("Preparing browser playback…"):
                        web=browser_copy(video)
                    st.video(str(web))
                    st.caption("Original footage on the left · Estimated pitch positions on the right")
                except (RuntimeError,OSError,subprocess.SubprocessError):
                    st.warning("Browser conversion failed. Open the original replay in your video player.")
                    st.code(str(video))
                if video.stat().st_size<100_000_000:
                    st.download_button("Download original replay",video.read_bytes(),video.name,"video/mp4")
            else:st.info("No full replay was exported for this match.")
        with b:
            st.subheader("Possession")
            if assigned:
                st.caption(f"Share of {assigned:,} assigned frames. {active-assigned:,} active frames remain unassigned.")
                for team,n in counts.items():
                    st.text(f"{team}   {n/assigned:.1%}   ·   {n:,} frames")
                    st.progress(n/assigned)
            else:st.info("No frames assigned to a team.")
            if total:
                st.divider()
                for label,n in other.items():st.text(f"{label}   {n:,}")
                st.text(f"Out of play   {total-active:,}")
                st.caption("Out-of-play intervals can be manually annotated. Missing team assignments limit interpretation.")
                st.download_button("Possession CSV",df.to_csv(index=False),options[mode],"text/csv")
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
        st.subheader("Candidate events")
        st.caption("Events use velocity-based possession. Check the start and end frames in the replay before counting a pass as completed.")
        table(events,"pass_detection.csv")
    with players:
        st.subheader("Visible player tracks")
        st.caption("Distance and speed are estimates for visible track segments. A player can receive multiple tracking IDs.")
        table(stats,"player_metrics.csv")

if __name__=="__main__":main()
