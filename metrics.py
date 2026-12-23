"""Metric integration in original pixel coordinates, with lengths in metres."""
import numpy as np
import shapely as shp
from scipy.spatial import cKDTree
from data import RADIUS,cost,FLOOR
from search import njit
import math

def densify(p,step):
    d=np.diff(p,axis=0)
    n=np.maximum(1,np.ceil(np.linalg.norm(d,axis=1)/step).astype(int))
    i=np.repeat(np.arange(len(n)),n)
    f=(np.arange(len(i))-(np.cumsum(n)-n)[i])/n[i]
    return np.vstack([p[i]+f[:,None]*d[i],p[-1]])

@njit(cache=True)
def shares(p,grid):
    # Split each segment on every half-integer cell boundary.
    result=np.zeros(grid.shape[-1])
    for i in range(len(p)-1):
        y,x=p[i,0]+.5,p[i,1]+.5
        dy,dx=p[i+1,0]-p[i,0],p[i+1,1]-p[i,1]
        length=math.hypot(dy,dx)
        u,v=math.floor(y),math.floor(x)
        a=b=0.
        if dy!=0: a=(u+(dy>0)-y)/dy
        else: a=2.
        if dx!=0: b=(v+(dx>0)-x)/dx
        else: b=2.
        last=0.
        while last<1.:
            t=min(a,b,1.)
            if t>last:
                if not (0<=u<grid.shape[0] and 0<=v<grid.shape[1]): raise ValueError('Out of grid')
                for k in range(len(result)):
                    result[k]+=(t-last)*length*grid[u,v,k]
            if t==1.: break
            if a==t:
                u+=1 if dy>0 else -1
                a+=1./abs(dy)
            if b==t:
                v+=1 if dx>0 else -1
                b+=1./abs(dx)
            last=t
    return result

@njit(cache=True)
def under_body(p,c,r,step=.02):
    # Length-weighted worst cost under the vehicle disc, on the original cells.
    h,w=c.shape; tot=0.; L=0.
    for i in range(len(p)-1):
        dy,dx=p[i+1,0]-p[i,0],p[i+1,1]-p[i,1]; l=math.hypot(dy,dx); k=max(1,int(math.ceil(l/step)))
        for q in range(k):
            y=p[i,0]+dy*(q+.5)/k; x=p[i,1]+dx*(q+.5)/k
            u=int(math.floor(y+.5)); v=int(math.floor(x+.5)); worst=0.
            for a in range(max(u-1,0),min(u+2,h)):
                for e in range(max(v-1,0),min(v+2,w)):
                    if max(abs(y-a)-.5,0.)**2+max(abs(x-e)-.5,0.)**2<r*r: worst=max(worst,c[a,e])
            tot+=worst*l/k
        L+=l
    return tot/L

class Metrics:
    def __init__(self,ic,blocked,masks,cell):
        self.cell=cell
        self.grid=np.stack([cost(ic),masks['haz'],masks['soil'],masks['known'],
                            masks['joint'],masks['slope'],blocked],axis=-1).astype('f')
        y,x=np.where(blocked)
        self.boxes=shp.box(x-.5,y-.5,x+.5,y+.5)
        self.index=shp.STRtree(self.boxes)
        self.buffer=shp.buffer(self.boxes,RADIUS/cell,quad_segs=64)
        self.keep={}
    def __call__(self,p,reference=None):
        if len(p)<2: return {'success':0}
        p=p.astype(float)
        p=p[np.r_[True,np.linalg.norm(np.diff(p,axis=0),axis=1)>1e-9]]
        key=(p.tobytes(),reference is not None)
        if key in self.keep and reference is None:return self.keep[key].copy()
        cell=self.cell
        diff=np.diff(p,axis=0)
        l=np.linalg.norm(diff,axis=1)
        theta=np.arctan2(diff[:,0],diff[:,1])
        angles=abs((np.diff(theta)+np.pi)%(2*np.pi)-np.pi)
        km=l.sum()*cell/1000.
        turns=angles>1e-7
        dl=l*cell/np.ceil(l*cell/3.18)
        curv=2*angles/(dl[:-1]+dl[1:])
        line=np.asarray([shp.LineString(p[i:i+65,::-1]) for i in range(0,len(p)-1,64)])
        d=float(shp.distance(line,self.boxes[self.index.nearest(line)]).min())*cell
        conflict=0.
        if d<RADIUS:
            # Segment-wise intersections also count traversals of a repeated edge.
            segments=shp.linestrings(np.stack((p[:-1,::-1],p[1:,::-1]),axis=1))
            a,b=self.index.query(segments,predicate='dwithin',distance=RADIUS/cell)
            if len(a):
                pieces=shp.intersection(segments[a],self.buffer[b])
                _,first,counts=np.unique(a,return_index=True,return_counts=True)
                conflict=shp.length(pieces[first[counts==1]]).sum()
                for i,n in zip(first[counts>1],counts[counts>1]):
                    conflict+=shp.length(shp.union_all(pieces[i:i+n]))
        c,h,s,k,j,t,illegal=shares(p,self.grid)/l.sum()
        cb=under_body(p,self.grid[:,:,0].astype(np.float64),RADIUS/cell)
        row=dict(success=1,Cbody=cb,Jbody=(cb+FLOOR)*km,J=(c+FLOOR)*km,PL_km=km,S_rad_km=angles.sum()/km,kappa=float(curv[turns].mean()) if turns.any() else 0.,
                 d_obs_m=d,Rfc_pct=100.*conflict/l.sum(),Cbar=c,cost_m=c*km*1000,
                 E_haz_pct=100*h,E_soil_pct=100*s/k if k>0 else np.nan,RCI_coverage_pct=100*k,
                 E_joint_pct=100*j,E_slope_pct=100*t,blocked_pct=100*illegal,
                 haz_km=h*km,turns=int(turns.sum()))
        if reference is not None:
            a=densify(p,3.18/cell);b=densify(reference,3.18/cell)
            row['DH_m']=cell*max(cKDTree(a).query(b)[0].max(),cKDTree(b).query(a)[0].max())
        else: self.keep[key]=row.copy()
        return row

