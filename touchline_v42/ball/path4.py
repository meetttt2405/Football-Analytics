import numpy as np
def track(layers,fps):
    n=len(layers)
    # Look for recurring turf features in field coordinates, independent of panning.
    layers=[a.copy() for a in layers]
    reach=max(6,round(fps*1.25))
    for i,c in enumerate(layers):
        if not len(c): continue
        hits=np.zeros(len(c))
        checks=0
        for j in range(max(0,i-reach),min(n,i+reach+1),max(1,round(fps/9))):
            if abs(i-j)<.35*fps:continue
            z=layers[j]
            checks+=1
            if len(z):
                hits+=(np.square(c[:,None,2:4]-z[:,2:4]).sum(2)<.7**2).any(1)
        c[:,4]-=.58*np.clip((hits/max(checks,1)-.29)/.42,0,1)*np.where(c[:,4]>1.32,.3,1)
    best=[(0,None)]
    scores=[];prev=[];vel=[]
    gap=max(3,round(.36*fps))
    for i,c in enumerate(layers):
        value=np.full(len(c),best[max(0,i-gap)][0]-(.42 if i==0 else 2.6))
        links=[best[max(0,i-gap)][1]]*len(c)
        for j in range(max(0,i-gap),i):
            z=layers[j]
            if not len(z) or not len(c):continue
            dt=(i-j)/fps
            dist=np.linalg.norm(c[:,None,2:4]-z[:,2:4],axis=2)
            cost=.07*(i-j-1)+.055*(dist/(dt*22+.15))**2
            deviation=c[:,None,2:4]-z[:,2:4]-vel[j]*dt
            cost+=np.minimum(.25,.17*np.square(deviation).sum(2)/(i-j))
            cost[dist>.52+dt*42]=1e6
            table=scores[j]-cost
            ix=table.argmax(1)
            options=table[np.arange(len(c)),ix]
            for k in np.flatnonzero(options>value):
                value[k]=options[k];links[k]=(j,ix[k])
        value+=np.minimum(c[:,4],1.55)-.92
        velocity=np.zeros((len(c),2))
        for k,t in enumerate(links):
            if t is not None and i-t[0]<=gap:
                j,m=t
                velocity[k]=(c[k,2:4]-layers[j][m,2:4])*fps/(i-j)
        vel.append(velocity)
        scores.append(value);prev.append(links)
        if len(c) and value.max()>best[-1][0]:
            best.append((value.max(),(i,value.argmax())))
        else:best.append(best[-1])
    p=best[-1][1];out=np.full((n,7),np.nan)
    while p is not None:
        i,k=p
        out[i]=layers[i][k]
        p=prev[i][k]
    return out
