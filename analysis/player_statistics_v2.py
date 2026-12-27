"""Visible-track distance/speed and spatial occupancy. No full-match extrapolation."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import config as cfg
import match_settings as ms
import match_geometry as geo
import pandas as pd
import numpy as np
import cv2 as cv

def calculate(p):
    p=p.sort_values(["Player_ID","Frame"]).drop_duplicates(["Player_ID","Frame"]).copy()
    interp=p["Interpolated"].astype(str).str.lower().isin(["true","1"])
    p["valid"]=p.X_m.between(0,105)&p.Y_m.between(0,68)&~interp
    rows=[]
    for pid,g in p.groupby("Player_ID"):
        g=g.copy()
        ok=g.valid & g.valid.shift(fill_value=False) & g.Frame.diff().eq(1)
        dt=g.Time.diff()
        displacement=np.hypot(g.X_m.diff(),g.Y_m.diff())
        speed=displacement/dt.where(dt>0)
        use=ok & speed.between(0,12)
        # Smoothed speed via rolling displacement and elapsed time over contiguous valid pairs.
        smoothed=displacement.where(use).rolling(5,min_periods=5).sum()/dt.where(use).rolling(5,min_periods=5).sum()
        team=g.Team.mode()
        rows.append({"Player_ID":pid,"Team":team.iloc[0] if len(team) else "Unknown",
                     "Observed_frames":int(g.valid.sum()),"Valid_motion_pairs":int(use.sum()),
                     "Motion_time_s":round(float(dt.where(use).sum()),3),
                     "Visible_distance_m":round(float(displacement.where(use).sum()),2) if use.any() else np.nan,
                     "Mean_speed_kmh":round(float(displacement.where(use).sum()/dt.where(use).sum()*3.6),2) if use.any() else np.nan,
                     "Top_smoothed_speed_kmh":round(float(smoothed.max()*3.6),2) if smoothed.notna().any() else np.nan})
    return pd.DataFrame(rows,columns=["Player_ID","Team","Observed_frames","Valid_motion_pairs","Motion_time_s","Visible_distance_m","Mean_speed_kmh","Top_smoothed_speed_kmh"]),p

def main():
    r,p=calculate(pd.read_csv(cfg.DATA_DIR/"player_coordinates_meters.csv"))
    r.to_csv(cfg.DATA_DIR/"player_metrics.csv",index=False)
    for j,(role,g) in enumerate(p[p.valid & ~p.Team.astype(str).str.lower().isin(["unknown","referee","nan"])].groupby("Team")):
        hist,_,_=np.histogram2d(g.Y_m,g.X_m,bins=(68,105),range=((0,68),(0,105)))
        heat=cv.GaussianBlur(cv.resize(hist.astype(np.float32),(735,476)),(0,0),14)
        if heat.max()<=0:continue
        normalized=(heat/heat.max()*255).astype(np.uint8)
        color=cv.applyColorMap(normalized,cv.COLORMAP_TURBO)
        pitch=geo.field()
        area=pitch[20:496,20:755]
        alpha=(normalized.astype(np.float32)/255*.85)[:,:,None]
        pitch[20:496,20:755]=(area*(1-alpha)+color*alpha).astype(np.uint8)
        geo.label(pitch,f"{ms.team_name(role)} | observed player locations",15,512)
        cv.imwrite(str(cfg.GRAPH_OUTPUT_DIR/f"team_{j+1}_heatmap.png"),pitch)
    print("Visible-track statistics and heatmaps saved. Distance and speed are estimated from usable camera mappings.")
if __name__=="__main__":main()
