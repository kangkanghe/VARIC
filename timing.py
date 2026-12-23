"""Serial wall-clock times on the main area (one process, nothing else running). Median of REPS."""
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']: os.environ[key]='1'
from data import *; from search import solve; from refine import fit,refine,smooth
import pandas as pd,sys
from time import perf_counter
ic,b,m,zs,tr,info=load('third');cell,n=info['cell'],info['n'];model=fit(ic);z=zs[-1];z[b]=-1
q0=np.array([[10,15],[11,15],[11,16]])
for kw in ({},dict(body=False),dict(method='Kriging'),dict(taut=False)): refine(ic,b,q0,cell,model,n,**kw)
for k in (0,1,3): solve(z,(15,15),(25,25),k)
def t(f,reps=3):
    x=[]
    for _ in range(reps): a=perf_counter();r=f();x.append(perf_counter()-a)
    return float(np.median(x)),r
rows=[]
for o in pd.read_csv(OUT/'third/OD.csv').itertuples():
    s,g=(o.sy,o.sx),(o.ty,o.tx); r=dict(od=o.od,km=o.km)
    for name,k in (('Dijkstra',0),('AStar',1),('Theta',3)):
        r[name],q=t(lambda:solve(z,s,g,k)); r[name+'_ref'],_=t(lambda:refine(ic,b,q,cell,model,n))
        if k==1: p=q
    r['Smooth'],_=t(lambda:smooth(p)); r['NoFootprint'],_=t(lambda:refine(ic,b,p,cell,model,n,body=False)); r['Kriging'],_=t(lambda:refine(ic,b,p,cell,model,n,method='Kriging'))
    r['TurnsOnly'],_=t(lambda:refine(ic,b,p,cell,model,n,contact=False)); r['NoTaut'],_=t(lambda:refine(ic,b,p,cell,model,n,taut=False))
    r['NoInterp'],_=t(lambda:refine(ic,b,p,cell,model,n,method='Nearest')); r['Bilinear'],_=t(lambda:refine(ic,b,p,cell,model,n,method='Bilinear'))
    r['Corridor'],_=t(lambda:refine(ic,b,p,cell,model,n,corridor=True),1); rows.append(r)
    pd.DataFrame(rows).to_csv(OUT/'third/timing.csv',index=False)
print('timing done')
