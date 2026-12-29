"""Streamlit review. Uses saved CSV data only."""
from pathlib import Path
import json,math
from html import escape
import streamlit as st
import pandas as pd

def field(players,row):
    svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="-32 -32 1114 744" width="100%" role="img" aria-label="Estimated pitch positions"><rect x="-32" y="-32" width="1114" height="744" rx="22" fill="#16463b"/>']
    for i in range(0,10,2):
        svg.append(f'<rect x="{i*105}" width="105" height="680" fill="#1b5144"/>')
    svg+=['<g stroke="#b7d4c7" stroke-width="2" fill="none"><rect width="1050" height="680"/><path d="M525 0V680"/><circle cx="525" cy="340" r="91.5"/>']
    for edge,sign in [(0,1),(1050,-1)]:
        svg.append(f'<path d="M{edge} 138h{sign*165}v404h{-sign*165}M{edge} 248h{sign*55}v184h{-sign*55}"/><circle cx="{edge+sign*110}" cy="340" r="3"/>')
    svg.append('</g>')
    for p in players.itertuples():
        x,y=10*p.X_m,10*p.Y_m
        if not (0<=x<=1050 and 0<=y<=680):continue
        col={'Kit 1':'#ff635e','Kit 2':'#fff1ce'}.get(p.Kit,'#9ba6b1') if p.Role=='Player' else '#9ba6b1'
        label=escape(str(p.Review_ID)) if p.Role=='Player' else '?'
        if p.Review_ID and p.Review_ID==row.Review_ID:
            svg.append(f'<circle cx="{x}" cy="{y}" r="20" fill="none" stroke="#ffe553" stroke-width="3"/>')
        svg.append(f'<circle cx="{x}" cy="{y}" r="12" fill="{col}" stroke="#0a2522" stroke-width="3"/><text x="{x}" y="{y-18}" font-family="sans-serif" font-size="18" text-anchor="middle" fill="white">{label}</text>')
    x,y=10*row.Ball_X_m,10*row.Ball_Y_m
    if 0<=x<=1050 and 0<=y<=680:svg.append(f'<circle cx="{x}" cy="{y}" r="8" fill="#ffe553" stroke="#071918" stroke-width="3"/>')
    return ''.join(svg)+'</svg>'

def show(data):
    folder=data/'review_v42'
    summary=json.loads((folder/'summary.json').read_text(encoding='utf8'))
    people,states,events,links=[pd.read_csv(folder/(name+'.csv'),keep_default_na=False) for name in ('people','possession','events','links')]
    for frame,cols in [(people,('X_m','Y_m')),(states,('Ball_X_m','Ball_Y_m'))]:
        for col in cols:frame[col]=pd.to_numeric(frame[col],errors='coerce')
    n=len(states)
    active=n-summary['states'].get('Out of play',0)
    c=summary['control']
    total=sum(c.values())
    st.caption('V4.2  /  Experimental review   ·   Kit labels are local to this clip. All links and control estimates are provisional.')
    a,b,d,e=st.columns(4)
    a.metric('Ball on pitch',f"{summary['usable_ball']} / {n}")
    b.metric('Control coverage',f'{total/active:.1%}' if active else '—')
    d.metric('Possible passes',summary['pass_candidates'])
    e.metric('Provisional ID links',summary['links'])
    if total<.35*active or not all(c.get(k,0) for k in ('Kit 1','Kit 2')):
        st.warning('Too little balanced evidence for a possession split. Review the assigned frames below.')
    if not summary['kit_RGB']:st.info('Shirt recheck unavailable. Existing kit labels were used.')
    a,b,d=st.tabs(['Pitch & control','Pass candidates','Track audit'])
    with a:
        prefix=str(data)
        options=states.index[states.State=='Control'].tolist()
        start=options[0] if options else 0
        f=st.slider('Frame',0,n-1,int(start),key=prefix+'frame42')
        frame=people[people.Frame==f]
        left,right=st.columns([2,1])
        row=states.iloc[f]
        with right:
            st.subheader(f'{float(row.Seconds):.2f}s  ·  {row.State}')
            st.write(row.Reason)
            if row.Review_ID:st.write(row.Kit,' · ',row.Review_ID)
            st.caption(f'{total} control frames out of {active} active frames')
            st.write(f"Kit 1  ·  {c.get('Kit 1',0)} frames")
            st.write(f"Kit 2  ·  {c.get('Kit 2',0)} frames")
            unknown=st.checkbox('Show excluded on-pitch observations',key=prefix+'excluded42')
        with left:
            st.markdown(field(frame if unknown else frame[frame.Role=='Player'],row),unsafe_allow_html=True)
            st.caption('Red = darker kit   ·   Cream = lighter kit   ·   Yellow = ball or control ring   ·   Grey = excluded')
        st.dataframe(frame,hide_index=True)
    with b:
        if events.empty:st.info('No pass or turnover met the evidence checks. Other passes may have occurred.')
        else:st.dataframe(events,hide_index=True)
        st.caption('Requires sustained control at both ends and ball observations along the path. Distances are estimated in metres.')
    with d:
        st.write('Observations by screening decision')
        st.dataframe(pd.DataFrame(summary['roles'].items(),columns=['Decision','Rows']),hide_index=True)
        st.caption('Other shirt may include officials, keepers or colour errors. Outside includes people beyond the pitch and invalid projections.')
        st.write('Suggested ID links')
        st.dataframe(links,hide_index=True)
        st.caption('A segment is listed as original ID @ first frame. The saved tracking IDs remain unchanged.')
        for name,col in zip(['people','possession','events','links'],st.columns(4)):
            col.download_button(name+'.csv',(folder/(name+'.csv')).read_bytes(),file_name=name+'_v42.csv',key=str(folder)+name)
if __name__=='__main__':
    st.set_page_config(page_title='Touchline V4.2',layout='wide')
    st.title('Touchline  /  Match review')
    root=Path(__file__).resolve().parents[1]
    matches=sorted(p.parent.parent.name for p in (root/'data').glob('*/review_v42/summary.json'))
    if matches:show(root/'data'/st.selectbox('Processed match',matches))
    else:st.info('Run the V4.2 review first.')
