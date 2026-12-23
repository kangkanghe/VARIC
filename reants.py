"""Refine the stored ant colony paths again with the current refine(). usage: reants.py PART PARTS"""
import os,sys
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']: os.environ[k]='1'
from data import OUT,load; from refine import fit,refine; from metrics import Metrics
import numpy as np,pandas as pd
part,parts=map(int,sys.argv[1:]); ic,b,m,z,tr,info=load('third'); cell,n=info['cell'],info['n']; model=fit(ic); ev=Metrics(ic,b,m,cell)
d=pd.read_csv(OUT/'third/ants_old.csv').iloc[part::parts].copy(); d['clear']=d['clear'].map({True:1.,False:0.,'True':1.,'False':0.})
for i,r in d[d.success==1].iterrows():
    f=OUT/'third/ants'/f'{r.od}_{r.variant}_{r.seed}.npz'; a=dict(np.load(f)); p,st,_=refine(ic,b,a['path'],cell,model,n)
    a['refined']=p; np.savez_compressed(f,**a); e={**st,**ev(p)}; e['clear']=float(e['Rfc_pct']<1e-9)
    for k,v in e.items():
        if k in d.columns: d.loc[i,k]=v
d.to_csv(OUT/'third'/f'ants_part{part}.csv',index=True,index_label='idx')
