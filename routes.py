"""Deterministic experiments: cost surfaces, refinement strategies, grid planners,
parameters. usage: routes.py AREA main|corridor|scale REPS [PART PARTS]"""
import os,sys
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']: os.environ[key]='1'
from data import OUT,load,od_list,cost,FLOOR
from search import solve
from refine import fit,refine,smooth
import numpy as np,pandas as pd
from time import perf_counter
SETS={'VARIC':{},'NoTaut':dict(taut=False),'NoFootprint':dict(body=False),'Bilinear':dict(method='Bilinear'),'NoInterp':dict(method='Nearest'),
      'Kriging':dict(method='Kriging'),'TurnsOnly':dict(contact=False),'ContactOnly':dict(threshold=999),
      'th90':dict(threshold=90),'n5':dict(n=5),'n7':dict(n=7),'r2':dict(r=2),'r3':dict(r=3)}
def main(area,kind,reps,part=0,parts=1):
    ic,blocked,_,surfaces,tr,info=load(area)
    assert info['mismatch']==0
    cell,n=info['cell'],info['n']
    folder=OUT/area/'routes'; folder.mkdir(parents=True,exist_ok=True)
    rows=od_list(blocked,tr); pd.DataFrame(rows).to_csv(OUT/area/'OD.csv',index=False)
    for z in surfaces: z[blocked]=-1
    model=fit(ic)
    def local(q,**kw):
        kw=dict(kw); return refine(ic,blocked,q,cell,model,kw.pop('n',n),**kw)
    h,w=np.array(ic.shape)//3
    def blocks(x): return x[:3*h,:3*w].reshape(h,3,w,3).mean((1,3))
    coarse=blocks(ic); cb=blocks(blocked)>.5; cz=cost(coarse,floor=FLOOR); cz[cb]=-1; cm=fit(coarse)
    warm=np.array([[10,15],[11,15],[11,16]])
    for kw in SETS.values(): local(warm,**kw)
    for m in (0,1,3): solve(surfaces[-1],(15,15),(25,25),m)
    def record(label,name,fn,prior=0.):
        p=folder/f'{label}_{name}.npz'
        if p.exists():
            with np.load(p) as d: return d['path'],float(d['time'])
        ts=[]
        for _ in range(reps):
            t0=perf_counter(); out=fn(); ts.append(perf_counter()-t0)
        path,stats=(out[0],out[1]) if isinstance(out,tuple) else (out,{})
        t=float(np.median(ts))+prior
        np.savez_compressed(p,path=path,time=t,**stats)
        return path,t
    for row in rows[part::parts]:
        od=row['od'];s=(row['sy'],row['sx']);t=(row['ty'],row['tx'])
        def plan(m,z): 
            q=solve(z,s,t,m); assert len(q); return q
        base,tb=record(od,'F5',lambda:plan(1,surfaces[-1]))
        if kind=='scale':
            q=solve(cz,tuple(i//3 for i in s),tuple(i//3 for i in t),1)
            if not len(q): print(od,'no coarse path'); continue
            record(od,'Coarse',lambda:q*3.+1)
            for name in ('Nearest','Bilinear','Kriging','Capped'):
                def go():
                    p,st,_=refine(coarse,cb,q,cell*3,cm,3,method=name); return p*3+1,st
                record(od,'Coarse'+name,go)
        elif kind=='corridor':
            record(od,'Corridor',lambda:local(base,corridor=True),tb)
        else:
            for i in range(4): record(od,f'F{i+1}',lambda:plan(1,surfaces[i]))
            record(od,'Smooth',lambda:smooth(base),tb)
            for name,kw in SETS.items(): record(od,name,lambda:local(base,**kw),tb)
            for name,m in (('Dijkstra',0),('Theta',3)):
                q,u=record(od,name+'Raw',lambda:plan(m,surfaces[-1]))
                record(od,name,lambda:local(q),u)
        print(area,od,kind,flush=True)
main(sys.argv[1],sys.argv[2],*map(int,sys.argv[3:]))
