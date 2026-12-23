"""Evaluate every stored deterministic route. usage: evaluate.py AREA"""
import sys
from data import OUT,load
from metrics import Metrics
import numpy as np,pandas as pd
def main(area):
    ic,b,m,z,tr,info=load(area); ev=Metrics(ic,b,m,info['cell'])
    od=pd.read_csv(OUT/area/'OD.csv').set_index('od'); rows=[]
    for p in sorted((OUT/area/'routes').glob('*.npz')):
        tag,name=p.stem.split('_')
        with np.load(p) as a:
            q=a['path']; extra={k:a[k].item() for k in a.files if k!='path'}
        o=od.loc[tag]; assert np.allclose(q[0],(o.sy,o.sx)) and np.allclose(q[-1],(o.ty,o.tx)),p
        rows.append(dict(area=area,od=tag,group=tag[0],new=int(tag[1:])>5,variant=name,**extra,**ev(q)))
    df=pd.DataFrame(rows); df['clear']=(df.Rfc_pct<1e-9).astype(int)
    df.to_csv(OUT/area/'routes.csv',index=False); return df
if __name__=='__main__':
    for a in sys.argv[1:]: main(a)
