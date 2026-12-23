"""Sensitivity of VARIC to the subdivision n and the window radius r. usage: sens.py AREA PART PARTS"""
import os,sys
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']: os.environ[key]='1'
from data import OUT,load
from refine import fit,refine
from metrics import Metrics
import numpy as np,pandas as pd
from time import perf_counter
area=sys.argv[1]; part,parts=map(int,sys.argv[2:])
ic,blocked,m,surfaces,tr,info=load(area); cell=info['cell']; ev=Metrics(ic,blocked,m,cell); model=fit(ic)
refine(ic,blocked,np.array([[10,15],[11,15],[11,16]]),cell,model,5)
sets=[(n,1) for n in (1,3,5,7,9,11,13,15)]+[(11,r) for r in (2,3,4,5)]
rows=[]
for od in pd.read_csv(OUT/area/'OD.csv').od[part::parts]:
    base=np.load(OUT/area/'routes'/f'{od}_F5.npz')['path']
    for n,r in sets:
        t=perf_counter(); p,st,_=refine(ic,blocked,base,cell,model,n,r=r); t=perf_counter()-t
        rows.append(dict(od=od,n=n,r=r,refine_s=t,cells=st['cells'],fallbacks=st['fallbacks'],**ev(p)))
pd.DataFrame(rows).to_csv(OUT/area/f'sens_part{part}.csv',index=False); print('done',area,part)
