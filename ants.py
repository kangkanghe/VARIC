"""Ant colony experiments on the main area. usage: ants.py PART PARTS | ants.py timing"""
import os,sys
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']: os.environ[key]='1'
from matched import run
from data import OUT,load
from refine import fit,refine
from metrics import Metrics
import numpy as np,pandas as pd
from time import perf_counter
NAMES=['Seeded','NoSeed','NoPWAM','NoIPDUM','ACO']
ic,blocked,m,surfaces,tr,info=load('third'); cell,n=info['cell'],info['n']
a=np.ascontiguousarray(np.pad((ic.astype(float)-ic.min())/(ic.max()-ic.min()),1))
z=surfaces[-1];z[blocked]=-1.
obj=np.ascontiguousarray(np.pad(z.astype(float),1,constant_values=-1.))
model=fit(ic); ev=Metrics(ic,blocked,m,cell)
run(np.ones((5,5)),np.ones((5,5)),np.array([[1,1],[2,2]]),0,0,2)
refine(ic,blocked,np.array([[10,15],[11,15],[11,16]]),cell,model,n)
length=lambda q:float(np.dot(np.linalg.norm(np.diff(q,axis=0),axis=1),z[tuple(q[1:].T)]))
od=pd.read_csv(OUT/'third/OD.csv'); folder=OUT/'third/ants'; folder.mkdir(exist_ok=True)
timing=sys.argv[1]=='timing'
jobs=[(r,v,i) for r in od.itertuples() for v in ((0,4) if timing else range(5)) for i in range(1 if timing else 10)]
if not timing: part,parts=map(int,sys.argv[1:]); jobs=jobs[part::parts]
rows=[]
for r,v,i in jobs:
    with np.load(OUT/'third/routes'/f'{r.od}_F5.npz') as s: seed=s['path'];t0=float(s['time'])
    base=np.ascontiguousarray(seed+1)
    tic=perf_counter(); q,hist,arr,alpha,score,maximum,dead,draws=run(a,obj,base,v,20261217+i); sec=perf_counter()-tic
    row=dict(od=r.od,group=r.od[0],new=int(r.od[1:])>5,variant=NAMES[v],seed=i,success=int(len(q)>0),search_s=sec+(0 if v in (1,4) else t0),alpha=alpha,seed_cost=length(seed))
    if len(q):
        assert np.array_equal(q[[0,-1]],seed[[0,-1]]) and not blocked[tuple(q.T)].any()
        assert np.isclose(length(q),hist[-1])
        tic=perf_counter(); p,st,_=refine(ic,blocked,q,cell,model,n); rs=perf_counter()-tic
        same=len(set(map(tuple,q))&set(map(tuple,seed)))/len(q)
        row.update(final_cost=hist[-1],tc=int(np.argmin(hist)+1),refine_s=rs,shared=same,raw_Rfc=ev(q)['Rfc_pct'],**st,**ev(p))
        if not timing: np.savez_compressed(folder/f'{r.od}_{NAMES[v]}_{i}.npz',path=q,refined=p,history=hist)
    elif not timing: np.savez_compressed(folder/f'{r.od}_{NAMES[v]}_{i}.npz',path=q,history=hist)
    rows.append(row)
name='ants_timing.csv' if timing else f'ants_part{part}.csv'
pd.DataFrame(rows).to_csv(OUT/'third'/name,index=False); print('done',name,len(rows),flush=True)
