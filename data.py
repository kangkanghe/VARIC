"""Read original Djibouti grids. Coordinates in all arrays are (row, column)."""
from pathlib import Path
import json
import numpy as np
import rasterio
from pyproj import Geod
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parents[1]
OUT = ROOT/'results'
RADIUS = np.hypot(7.92, 3.66)/2
GEOD = Geod(ellps='WGS84')
# Per-metre floor added to every planning cost (manuscript Eq. for c(i,j)).
# Without it the best cells cost 0 and least-cost routes take free detours.
# Route evaluation (metrics.py) still calls cost() with floor=0.
FLOOR = 0.05
PAIRS = 20

def cost(ic, limits=None, floor=0.):
    lo, hi = limits or (ic.min(),ic.max())
    x = (1/np.clip(ic,lo,hi)-1/hi) / (1/lo-1/hi) + floor
    return np.ascontiguousarray(x, dtype=np.float32)

def load(area='third'):
    raw = BASE/'data'/'data_all(1)'/area
    cache = BASE/'IC'/'AHPcode'
    out = OUT/area
    out.mkdir(parents=True,exist_ok=True)
    index = 3 if area=='third' else 2
    files=[]
    def read(name):
        p=raw/(name+'.tif')
        files.append(str(p))
        with rasterio.open(p) as f:
            if f.shape!=ic.shape or not f.transform.almost_equals(tr, precision=1.e-6):
                raise ValueError((name,f.shape,f.transform,tr))
            return f.read(1)
    def saved(name):
        p=cache/(area+'_'+name+'_data1.npy')
        files.append(str(p))
        a=np.load(p)
        assert a.shape==ic.shape
        return a
    p=raw/('third_IC31.tif' if index==3 else 'second_IC2.tif')
    files.append(str(p))
    with rasterio.open(p) as f:
        ic=f.read(1)
        tr=f.transform
        assert f.crs.to_epsg()==4326
    H,W=ic.shape
    lon,lat=tr*(W/2,H/2)
    dx=GEOD.inv(lon,lat,lon+tr.a,lat)[2]
    dy=GEOD.inv(lon,lat,lon,lat+tr.e)[2]
    cell=(dx+dy)/2
    slope=read('坡度')
    land=saved('land')
    rci=read('RCI_map'+str(index))
    joint=saved('struct')
    haz=read('hazard_map'+str(1 if index==3 else 2))
    rock=read('rocksoil_map'+str(index))
    spi=read('水流力指数')
    twi=read('地形湿度指数')
    tpi=read('坡位指数')
    dem=read('DEM')
    def score(a,edges,values):
        return np.where(a<-998,0,np.take(values,np.digitize(a,edges)))
    def lut(a,values):
        b=np.zeros(a.shape)
        for k,v in values.items():
            b[a==k]=v
        return b
    s=score(slope,[7,14,21,28,35],[9,8,6,5,3,1])
    b=s*.1401+.1273*lut(land,{10:2,9:5,80:2,79:5,50:1,49:5,90:3,89:6,40:8,30:6,60:8})
    c=(b+.1043*score(twi,[-9.646480643,-1.20733932],[9,6,2])
       +.0672*score(tpi,[-24.23928462,13.59426437,60.32982489],[7,2,9,2])
       +.0303*score(spi,[-13.35234833],[8,4])+.0295*score(dem,[2000],[8,5]))
    d=c+.2807*lut(haz,{0:9,1:1})
    e=(d+.0835*lut(rci,{126:9,86:9,46:2,145:9,109:9,73:9,111:9,57:6,3:1})
       +lut(rock,{1:8*.0808,2:4*.0808,3:5*.0808,4:7*.0203})
       +.036*lut(joint,{1:8,2:6,3:3}))
    error=np.abs(e-ic)
    masks=dict(haz=haz==1,soil=(rci>=0)&(rci<25),known=rci>=0,joint=joint==3,slope=slope>21)
    blocked=(slope>31)|np.isin(land,[79,80])|~np.isfinite(ic)|(ic<=0)
    info=dict(area=area,files=files,shape=[H,W],transform=list(tr)[:6],dx=dx,dy=dy,cell=cell,
              n=int(np.ceil(cell/3.66)),range=[float(ic.min()),float(ic.max())],
              max_error=float(error.max()),mismatch=int((error>1e-5).sum()),
              blocked=int(blocked.sum()),RCI_min=float(rci[rci>=0].min()),
              masks={k:int(a.sum()) for k,a in masks.items()})
    (out/'inputs.json').write_text(json.dumps(info,indent=2,ensure_ascii=False),encoding='utf8')
    # A constant scaling of each surface cancels in inverse min-max normalization.
    surfaces=[s,b/.2674,c/.4987,d/.7794,ic]
    return ic,blocked,masks,[cost(x,floor=FLOOR) for x in surfaces],tr,info

def od_list(blocked,tr):
    rng=np.random.default_rng(20261217)
    labels,_=ndi.label(~blocked,np.ones((3,3)))
    # Common centres of native pixels and 3x3 aggregate blocks
    candidates=np.argwhere((labels[1::3,1::3]>0)&
                           (ndi.uniform_filter(blocked.astype(float),3)[1::3,1::3]<.5))*3+1
    rows=[]
    for group,lo,hi in [('S',0,10),('M',10,50),('L',50,1e3)]:
        count=0
        for _ in range(100000):
            s,t=candidates[rng.integers(len(candidates),size=2)]
            a,b=tr*(s[1]+.5,s[0]+.5)
            c,d=tr*(t[1]+.5,t[0]+.5)
            km=GEOD.inv(a,b,c,d)[2]/1000
            if not lo<km<hi or labels[tuple(s)]!=labels[tuple(t)]: continue
            count+=1
            rows.append(dict(od=group+str(count),group=group,sy=int(s[0]),sx=int(s[1]),
                             ty=int(t[0]),tx=int(t[1]),km=km,lon1=a,lat1=b,lon2=c,lat2=d))
            if count==5: break
        assert count==5
    # Extension to PAIRS per distance group. The first five of each group are the
    # original pairs; the rest were drawn afterwards and never used for design.
    for group,lo,hi in [('S',0,10),('M',10,50),('L',50,1e3)]:
        count=5
        while count<PAIRS:
            s,t=candidates[rng.integers(len(candidates),size=2)]
            a,b=tr*(s[1]+.5,s[0]+.5)
            c,d=tr*(t[1]+.5,t[0]+.5)
            km=GEOD.inv(a,b,c,d)[2]/1000
            if not lo<km<hi or labels[tuple(s)]!=labels[tuple(t)]: continue
            count+=1
            rows.append(dict(od=group+str(count),group=group,sy=int(s[0]),sx=int(s[1]),
                             ty=int(t[0]),tx=int(t[1]),km=km,lon1=a,lat1=b,lon2=c,lat2=d))
    return rows

if __name__=='__main__':
    for area in ('third','second'):
        ic,blocked,masks,surfaces,tr,info=load(area)
        print(area,{k:v for k,v in info.items() if k!='files'})
        print([round(x['km'],1) for x in od_list(blocked,tr)])
