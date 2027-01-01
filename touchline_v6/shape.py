"""Visible team shape from saved metre coordinates. No inference or video decoding."""
import csv
import math
import statistics as stats
from collections import defaultdict
from itertools import groupby
from pathlib import Path

def read(path):
    teams = defaultdict(lambda: defaultdict(dict))
    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        rows = csv.DictReader(file)
        if not {"Frame","X_m","Y_m"} <= set(rows.fieldnames or []):
            raise ValueError("This file lacks mapped player positions.")
        for row in rows:
            if row.get("Role","Player") != "Player" or row.get("Interpolated","").lower() in ("1","true","1.0"):
                continue
            team = (row.get("Kit") or row.get("Team") or "").strip()
            pid = row.get("Review_ID") or row.get("Player_ID")
            if not pid or team.lower() in ("","nan","unknown","referee","unassigned","other"):
                continue
            try:
                frame = int(float(row["Frame"]))
                x,y = float(row["X_m"]),float(row["Y_m"])
            except (ValueError,TypeError,OverflowError):
                continue
            if 0 <= x <= 105 and 0 <= y <= 68:
                teams[team][frame][pid] = (x,y)
    return {team:dict(frames) for team,frames in teams.items()}

def shape(points, right, keeper=""):
    pts = sorted(((x if right else 105-x,y,p) for p,(x,y) in points.items() if p!=keeper))
    removed = keeper if keeper in points else ""
    if not keeper and len(pts)==11 and pts[0][0]<20 and abs(pts[0][1]-34)<15 and pts[1][0]-pts[0][0]>=10:
        removed = pts.pop(0)[2]
    n = len(pts)
    row = dict(Visible=n,Excluded_GK=removed,Width_m=None,Depth_m=None,Radius_m=None,
               Bands="",Candidate="",Status="Partial view")
    if n<2:
        return row,[pts] if pts else []
    x,y,_ = zip(*pts)
    cx,cy = sum(x)/n,sum(y)/n
    row.update(Width_m=round(max(y)-min(y),1),Depth_m=round(max(x)-min(x),1),
               Radius_m=round(sum(math.hypot(a-cx,b-cy) for a,b in zip(x,y))/n,1))
    lines = []
    for pt in pts:
        if not lines or pt[0]-lines[-1][-1][0]>=6 or pt[0]-lines[-1][0][0]>10:
            lines.append([])
        lines[-1].append(pt)
    row["Bands"] = "-".join(str(len(line)) for line in lines)
    if n>10:
        row["Status"]="Check keeper or extra tracks"
    elif n==10:
        row["Status"]="Ambiguous shape"
        means = [stats.mean(t[0] for t in line) for line in lines]
        if (3<=len(lines)<=5 and 3<=len(lines[0])<=5 and len(lines[-1])<=4
            and max(map(len,lines))<=5 and row["Width_m"]>=18 and row["Depth_m"]>=16
            and all(b-a>=7 for a,b in zip(means,means[1:]))
            and all(b[0][0]-a[-1][0]>=5 for a,b in zip(lines, lines[1:]))
            and all(math.dist(a[:2],b[:2])>=0.8 for i,a in enumerate(pts) for b in pts[i+1:])):
            row.update(Candidate=row["Bands"],Status="Brief shape")
    return row,lines

def analyse(frames,right,keeper=""):
    rows=[]
    for f,points in sorted(frames.items()):
        info,_=shape(points,right,keeper)
        rows.append(dict(Frame=f,Formation="",**info))
    for (_,label),group in groupby(enumerate(rows),lambda pair:(pair[1]["Frame"]-pair[0],pair[1]["Candidate"])):
        block=list(group)
        if label and len(block)>=5:
            for _,r in block:
                r.update(Formation=label,Status="Provisional")
    return rows

def pitch(lines,right):
    from PIL import Image,ImageDraw,ImageFont
    im=Image.new("RGB",(1100,730),"#102e29")
    draw=ImageDraw.Draw(im)
    font=ImageFont.load_default(size=15)
    chalk="#acd5bb"
    for i in range(10):
        draw.rectangle((25+i*105,25,130+i*105,705),fill=["#195747","#1e6050"][i%2])
    draw.rectangle((25,25,1075,705),outline=chalk,width=3)
    draw.line((550,25,550,705),chalk,2)
    draw.ellipse((458,273,642,457),outline=chalk,width=2)
    draw.ellipse((546,361,554,369),fill=chalk)
    for x,s in [(25,1),(1075,-1)]:
        for d,h in [(165,202),(55,92)]:
            a,b=sorted((x,x+s*d))
            draw.rectangle((a,365-h,b,365+h),outline=chalk,width=2)
        draw.ellipse((x+s*110-3,362,x+s*110+3,368),fill=chalk)
    for i,line in enumerate(lines):
        col=["#86ddff","#ffcd75","#ff967d","#c7afff","#fff7de"][i%5]
        coords=[(25+10*(x if right else 105-x),25+10*y,p) for x,y,p in sorted(line,key=lambda t:t[1])]
        if len(coords)>1:
            draw.line([(x,y) for x,y,p in coords],col,4)
        for x,y,p in coords:
            draw.ellipse((x-11,y-11,x+11,y+11),fill=col,outline="#091f20",width=3)
            draw.text((x,y-14),p[:9],anchor="mb",font=font,fill="white",stroke_width=2,stroke_fill="#102e29")
    return im

def show(data):
    import streamlit as st
    import pandas as pd
    st.subheader("Team shape")
    sources=[p for p in (data/"review_v42/people.csv",data/"player_coordinates_meters.csv") if p.is_file()]
    if not sources:
        st.info("Run match analysis and export player coordinates first.")
        return
    path=st.selectbox("Player tracks",sources,format_func=lambda p:"V4.2 kit tracks" if p.name=="people.csv" else "Original team tracks")
    @st.cache_data(max_entries=2,show_spinner=False)
    def load_file(filename,mtime):
        return read(filename)
    try:
        teams=load_file(str(path),path.stat().st_mtime_ns)
    except (ValueError,OSError,csv.Error) as exc:
        st.error(str(exc))
        return
    if not teams:
        st.warning("No usable on-pitch tracks. Check calibration and team labels.")
        return
    a,b,c=st.columns(3)
    team=a.selectbox("Team",sorted(teams))
    frames=teams[team]
    k=f"shape_{path}_{team}"
    right=b.radio("Attack direction",["Right","Left"],horizontal=True,key=k+"dir")=="Right"
    ids=sorted({p for pts in frames.values() for p in pts})
    keeper=c.selectbox("Goalkeeper ID",[""]+ids,format_func=lambda p:p or "Auto if 11 visible",key=k+"gk")
    st.caption("Check direction on the map. Reverse it after a change of ends. With ten visible tracks, select the keeper if present.")
    rows=analyse(frames,right,keeper)
    df=pd.DataFrame(rows)
    stable=df[df.Formation!=""]
    counts=stable.Formation.value_counts()
    if len(stable):
        st.write(f"Most frequent estimate **{counts.index[0]}** · {counts.iloc[0]} frames. Provisional estimates on {len(stable)} of {len(rows)} frames with visible tracks.")
    else:
        st.info("No stable ten-player shape. The lines below group visible players by depth.")
    best=int(stable.iloc[0].Frame if len(stable) else df.iloc[(df.Visible-10).abs().argmin()].Frame)
    options=list(df.Frame)
    frame=st.select_slider("Frame",options,value=best,key=k+"frame") if len(options)>1 else best
    row=rows[options.index(frame)]
    _,lines=shape(frames[frame],right,keeper)
    left,side=st.columns([2,1])
    left.image(pitch(lines,right),width="stretch")
    left.caption("Attack →" if right else "← Attack")
    side.markdown("#### "+(row["Formation"] or row["Status"]))
    side.write(f'{row["Visible"]} visible tracks · Keeper excluded: {row["Excluded_GK"] or "none"}')
    for label,field in [("Width","Width_m"),("Depth","Depth_m"),("Mean radius","Radius_m")]:
        value=row[field]
        side.write(f"**{label}**  {value} m" if value is not None else f"{label} unavailable")
    side.caption("Smaller mean distance to the group centre indicates a tighter visible group. Missing players can make it look tighter.")
    st.caption("From back to front, colours separate depth bands. A formation needs ten presumed outfield tracks and five consecutive matching frames. Check shirt labels, keeper and calibration against the replay.")
    st.download_button("Download team shape CSV",df.assign(Team=team,Attack="Right" if right else "Left").to_csv(index=False).encode(), "team_shape.csv","text/csv")
