import streamlit as st
import runpy,io,csv
from pathlib import Path

def show(d):
    mod=runpy.run_path(str(Path(__file__).with_name('model.py')))
    votes,manual,other,checks,suggestions,skipped,n=mod['evaluate'](d)
    accepted=sum(y=='accept' for _,y,_ in manual)
    st.subheader('V5  /  Ball verification')
    st.caption('Local review · Only manual decisions train the model. Switch off V5 to edit decisions in V4.3.')
    for col,k,v in zip(st.columns(4),['Reviewed','Accepted','Rejected','Other clips · labels'],[f'{len(manual)} / {n}',accepted,len(manual)-accepted,len(other)]):col.metric(k,v)
    if skipped:st.warning('Skipped incomplete review data for '+', '.join(skipped))
    if checks:
        ok=sum((x>=.5)==y for x,y in checks)
        positives=[y for x,y in checks if x>=.85]
        baseline=max(sum(y for x,y in checks),sum(not y for x,y in checks))
        st.write(f'Within-clip check · {ok}/{len(checks)} correct versus {baseline}/{len(checks)} for always choosing the more common label.')
        st.caption('Each gap stays together in one of five test groups. Neighbouring gaps may still look similar. Test on a separate match before trusting automatic labels.')
        if positives:st.caption(f'Of {len(positives)} held-out proposals scoring at least 0.85, you accepted {sum(positives)}.')
    elif manual:st.info('More reviewed gaps or more examples of both decisions are needed for a local check.')
    if len(manual)==n and n:st.success('Review complete. Your labels are available for scoring other processed matches.')
    if suggestions:
        st.write('Automatic suggestions from other reviewed matches')
        st.caption('Scores are ranking signals. They do not overwrite decisions or enter control estimates.')
        st.dataframe([{'Frame':i,'Score':round(s,3),'Suggestion':'Likely ball' if s>=.85 else 'Likely miss' if s<=.15 else 'Check manually'} for i,s in sorted(suggestions.items(),key=lambda q:-q[1])],hide_index=True)
    elif n>len(manual):st.info('A different processed clip needs at least 24 reviewed examples, including five of each class, for automatic scoring.')
    base,extended,passes,original=mod['review'](d,votes)
    st.subheader('Control & pass review')
    added=sum(bool(r['id']) for r in extended)-sum(bool(r['id']) for r in base)
    a,b,c=st.columns(3)
    a.metric('Reviewed control',sum(bool(r['id']) for r in base))
    b.metric('Continuity candidates',added)
    c.metric('Possible passes',sum(r[-1]=='Possible pass' for r in passes))
    st.caption('Continuity is provisional. Only short, slow gaps between touches by the same ID qualify. Control coverage alone cannot establish team possession.')
    if passes:st.dataframe([dict(zip('Start End Passer Receiver From To Metres Seconds Event'.split(),e)) for e in passes],hide_index=True)
    else:st.write('No event met the evidence checks.')
    buf=io.StringIO();out=csv.writer(buf);out.writerow(['Frame','Manual','Control','ID','Provisional_ID','Reason','Other_clip_score'])
    for i,(r,t) in enumerate(zip(base,extended)):out.writerow([i,votes.get(str(i),''),r['status'],r['id'],t['id'],t['reason'],suggestions.get(i,'')])
    st.download_button('Download V5 review',buf.getvalue(),'review_v5.csv')
