from shape import analyse,shape
def test():
    for pattern in ("433","442","4231","352"):
        pts={f"{i}_{j}":(23+i*13,34+(j-(int(n)-1)/2)*11) for i,n in enumerate(pattern) for j in range(int(n))}
        label="-".join(pattern)
        assert analyse(dict.fromkeys(range(5),pts),True)[0]["Formation"]==label
        assert shape({k:(105-x,y) for k,(x,y) in pts.items()},False)[0]["Candidate"]==label
        assert shape(dict(pts,gk=(4,34)),True)[0]["Candidate"]==label
        assert not shape(dict(pts,extra=(55,35)),True)[0]["Candidate"]
        assert not any(r["Formation"] for r in analyse(dict.fromkeys([0,1,3,4,5],pts),True))
        pts.pop(next(iter(pts)))
        assert not shape(pts,True)[0]["Candidate"]
    print("Shape tests passed")
if __name__=="__main__":test()
