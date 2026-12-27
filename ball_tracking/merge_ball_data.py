"""Use reviewed optional recovery data when specified for the selected clip."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import config as cfg
import match_settings as ms
import pandas as pd

def main():
    df=pd.read_csv(cfg.DATA_DIR/"advanced_ball_tracking.csv")
    file=cfg.DATA_DIR/"goal_ball_recovery.csv"
    seed=ms.SETTINGS.get("goal_recovery")
    before=df.Ball_X.notna().sum()
    if file.exists() and seed:
        g=pd.read_csv(file)
        g=g[g.Status.eq("Matched") & g.Frame.between(seed["start_frame"],seed["end_frame"])].dropna(subset=["Ball_X","Ball_Y"])
        for row in g.itertuples():
            m=df.Frame.eq(row.Frame)&df.Status.eq("Missing")
            df.loc[m,["Ball_X","Ball_Y","Status"]]=[row.Ball_X,row.Ball_Y,"Goal_Recovered"]
    df.to_csv(cfg.DATA_DIR/"final_ball_tracking.csv",index=False)
    print("Additional reviewed goal positions:",df.Ball_X.notna().sum()-before)
    print("Position coverage:",round(df[["Ball_X","Ball_Y"]].notna().all(axis=1).mean()*100,2))
if __name__=="__main__":main()
