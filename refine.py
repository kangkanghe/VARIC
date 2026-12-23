"""Local or corridor subdivision with a compact per-tile index."""
from search import njit,DS,DY,DX
import math, heapq
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import least_squares
from scipy.spatial.distance import cdist
from scipy.interpolate import make_interp_spline
from functools import lru_cache
from data import RADIUS,cost,FLOOR

def sphere(d,r):
    u=np.minimum(d/r,1.)
    return 1.5*u-.5*u**3

def fit(ic):
    lags=np.arange(1,min(51,min(ic.shape)//2))
    empirical=np.array([.25*(np.mean((ic[t:]-ic[:-t])**2)+np.mean((ic[:,t:]-ic[:,:-t])**2)) for t in lags])
    def residual(x):
        return (x[0]+x[1]*sphere(lags,x[2])-empirical)/lags
    p=least_squares(residual,[.01,.5,10.],bounds=([0.,1.e-6,1.],[100.,100.,200.]))
    return tuple(p.x)

@lru_cache(32)
def stencil(n,model,method):
    coords=np.mgrid[-3:4,-3:4].reshape(2,-1).T
    weights=np.zeros((n*n,49))
    nugget,sill,r=model
    for j in range(n*n):
        d=np.linalg.norm(coords-((np.array(divmod(j,n))+.5)/n-.5),axis=1)
        ind=d.argsort(kind='stable')[:16]
        if method=='Nearest' or d[ind[0]]<1e-9: weights[j,ind[0]]=1.
        elif method=='Bilinear':
            weights[j]=np.maximum(0,1-abs(coords-((np.array(divmod(j,n))+.5)/n-.5))).prod(axis=1)
        else:
            mat=np.ones((17,17))
            mat[:16,:16]=nugget+sill*sphere(cdist(coords[ind],coords[ind]),r)
            np.fill_diagonal(mat,0)
            rhs=np.r_[nugget+sill*sphere(d[ind],r),1.]
            weights[j,ind]=np.linalg.solve(mat,rhs)[:16]
    use=np.any(weights!=0,axis=0)
    return coords[use],np.ascontiguousarray(weights[:,use].T,np.float32)

def interp(ic,yy,xx,n,model,method):
    # 'Capped': bilinear interpolation that never exceeds the IC of the parent cell.
    if method=='Capped': return np.minimum(interp(ic,yy,xx,n,model,'Bilinear'),ic[yy,xx][:,None]).astype('f')
    coords,wt=stencil(n,model,method)
    y=(yy[:,None]+coords[:,0]).clip(0,ic.shape[0]-1)
    x=(xx[:,None]+coords[:,1]).clip(0,ic.shape[1]-1)
    return ic[y,x].astype('f')@wt

@njit(cache=True)
def tiled_search(z,tiles,ys,xs,n,s,t,s_offset,t_offset):
    # tiles has one border tile of padding, z contains only active cells.
    size=n*n
    first=tiles[s[0]+1,s[1]+1]*size+s_offset
    last=tiles[t[0]+1,t[1]+1]*size+t_offset
    parent=np.full(len(z),-1,np.int32)
    best=np.full(len(z),np.inf)
    done=np.zeros(len(z),np.uint8)
    best[first]=0.
    heap=[(0.,0.,first)]
    while heap:
        key,g,i=heapq.heappop(heap)
        if done[i] or g>best[i]: continue
        done[i]=1
        if i==last: break
        a=i//size
        y,x=ys[a],xs[a]
        u,v=(i%size)//n,i%n
        for k in range(8):
            b,c=u+DY[k],v+DX[k]
            if 0<=b<n and 0<=c<n: j=i+DY[k]*n+DX[k]
            else:
                tile=tiles[y+1+b//n,x+1+c//n]
                if tile<0: continue
                j=tile*size+(b%n)*n+c%n
            if done[j] or z[j]<0: continue
            d=g+DS[k]*z[j]
            if d<best[j]:
                best[j]=d; parent[j]=i
                h=FLOOR*math.hypot(ys[j//size]*n+(j%size)//n-t[0]*n-t_offset//n,
                                   xs[j//size]*n+(j%size)%n-t[1]*n-t_offset%n)
                heapq.heappush(heap,(d+h,d,j))
    if not done[last]: return np.empty((0,2))
    u=last; m=1
    while u!=first:
        u=parent[u];m+=1
    result=np.empty((m,2))
    for j in range(m-1,-1,-1):
        result[j,0]=ys[last//size]+((last%size)//n+.5)/n-.5
        result[j,1]=xs[last//size]+(last%n+.5)/n-.5
        last=parent[last]
    return result

@njit(cache=True)
def footprint(values,tiles,ys,xs,n,count,delta):
    out=values[:count].copy()
    for i in range(count):
        for k in range(n*n):
            for a,b in delta:
                u,v=k//n+a,k%n+b
                tile=tiles[ys[i]+1+u//n,xs[i]+1+v//n]
                if tile>=0:
                    out[i,k]=min(out[i,k],values[tile,(u%n)*n+v%n])
    return out

@njit(cache=True)
def touches(y0,x0,y1,x1,blocked,reach,step=.02):
    h,w=blocked.shape
    m=max(1,int(math.ceil(math.hypot(y1-y0,x1-x0)/step)))
    for k in range(m+1):
        y=y0+(y1-y0)*k/m; x=x0+(x1-x0)*k/m
        u=int(math.floor(y+.5)); v=int(math.floor(x+.5))
        for a in range(max(u-1,0),min(u+2,h)):
            for b in range(max(v-1,0),min(v+2,w)):
                if blocked[a,b]:
                    c=max(abs(y-a)-.5,0.); d=max(abs(x-b)-.5,0.)
                    if c*c+d*d<reach*reach: return True
    return False

@njit(cache=True)
def chord(y0,x0,y1,x1,z,tiles,n,step=.02):
    # Cost of a straight line through the sub-cells, inf if it leaves the windows.
    l=math.hypot(y1-y0,x1-x0); m=max(1,int(math.ceil(l/step))); total=0.
    for k in range(m):
        y=(y0+(y1-y0)*(k+.5)/m+.5)*n; x=(x0+(x1-x0)*(k+.5)/m+.5)*n
        u=int(math.floor(y)); v=int(math.floor(x))
        tile=tiles[u//n+1,v//n+1]
        if tile<0: return np.inf
        c=z[tile*n*n+(u%n)*n+v%n]
        if c<0: return np.inf
        total+=c
    return total*l/m

@njit(cache=True)
def tighten(p,z,tiles,n,blocked,reach,look):
    # Replace a stretch of the local path by its chord when the chord costs no more.
    m=len(p); acc=np.zeros(m)
    for i in range(1,m): acc[i]=acc[i-1]+chord(p[i-1,0],p[i-1,1],p[i,0],p[i,1],z,tiles,n)
    keep=[0]; i=0
    while i<m-1:
        for j in range(min(m-1,i+look),i,-1):
            if j==i+1: break
            if chord(p[i,0],p[i,1],p[j,0],p[j,1],z,tiles,n)<=acc[j]-acc[i]+1e-9 and not touches(p[i,0],p[i,1],p[j,0],p[j,1],blocked,reach): break
        i=j; keep.append(i)
    return p[np.array(keep)]

def smooth(p):
    return make_interp_spline(np.arange(len(p)),p,k=min(3,len(p)-1))(np.linspace(0,len(p)-1,8*(len(p)-1)+1))

@njit(cache=True)
def contacts(p,blocked,reach,step=.02):
    # Cells of the path from which the vehicle disc touches an impassable cell.
    h,w=blocked.shape
    out=np.zeros((h,w),np.bool_)
    for i in range(len(p)-1):
        dy,dx=p[i+1,0]-p[i,0],p[i+1,1]-p[i,1]
        m=max(1,int(math.ceil(math.hypot(dy,dx)/step)))
        for k in range(m+1):
            y=p[i,0]+dy*k/m; x=p[i,1]+dx*k/m
            u=int(math.floor(y+.5)); v=int(math.floor(x+.5))
            for a in range(max(u-1,0),min(u+2,h)):
                for b in range(max(v-1,0),min(v+2,w)):
                    if blocked[a,b]:
                        c=max(abs(y-a)-.5,0.); d=max(abs(x-b)-.5,0.)
                        if c*c+d*d<reach*reach: out[min(max(u,0),h-1),min(max(v,0),w-1)]=True
    return out

def refine(ic,blocked,path,cell,model,n,threshold=45,r=1,method='Capped',
           body=True,corridor=False,contact=True,rounds=30,taut=True):
    # Windows are centred on turning points and on cells where the vehicle body
    # would touch impassable ground. A window that stays in conflict grows by a cell.
    path=np.asarray(path,np.int64)
    mask=np.zeros_like(blocked)
    reach=(RADIUS+.05)/cell
    if corridor:
        mask[tuple(path.T)]=True
        if np.max(np.abs(np.diff(path,axis=0)))>1: raise ValueError('grid path needed')
        mask=ndi.distance_transform_edt(~mask)<=2000/cell
        out,stats,detail=replan(ic,blocked,path,mask,cell,model,n,method,body,taut=taut)
        stats['rounds']=1
        return out,stats,detail
    d=np.diff(path.astype(float),axis=0)
    a=np.arctan2(d[:,0],d[:,1])
    angle=np.abs((np.diff(a)+np.pi)%(2*np.pi)-np.pi)
    turns=path[1:-1][np.degrees(angle)>=threshold-1e-6]
    mask[tuple(turns.T)]=True
    if contact:
        hit=contacts(path.astype(float),blocked,reach)
        extra=int(hit.sum()); mask|=hit
    else: extra=0
    mask=ndi.maximum_filter(mask,2*r+1)
    total=0
    for k in range(1,rounds+1):
        out,stats,detail=replan(ic,blocked,path,mask,cell,model,n,method,body,taut=taut)
        total+=stats['cells']
        if not contact or not body: break
        hit=contacts(out,blocked,reach-.04/cell)
        if not hit.any(): break
        mask|=ndi.maximum_filter(hit,2*(r+k)+1)
    stats.update(cells=total,rounds=k,turn_nodes=len(turns),contact_cells=extra)
    return out,stats,detail

def replan(ic,blocked,path,mask,cell,model,n,method='Capped',body=True,validate=False,taut=True):
    ys,xs=np.nonzero(mask)
    count=len(ys)
    stats={'cells':count*n*n,'fallbacks':0}
    if not count: return path.astype(float),stats,None
    tiles=np.full((ic.shape[0]+2,ic.shape[1]+2),-1,np.int32)
    offset=np.mgrid[-n:n+1,-n:n+1].reshape(2,-1).T
    radius=np.hypot(RADIUS*n/cell,np.sqrt(.5))
    gap=np.linalg.norm(np.maximum(np.abs(offset)-.5,0),axis=1)
    delta=offset[(gap<=radius)&(offset!=0).any(axis=1)]
    pad=body and len(delta)>0
    if pad:
        a,b=np.nonzero(ndi.maximum_filter(mask,3)&~mask)
        ys=np.r_[ys,a]; xs=np.r_[xs,b]
    tiles[ys+1,xs+1]=np.arange(len(ys),dtype=np.int32)
    values=interp(ic,ys,xs,n,model,method)
    if validate:
        ignore=interp(blocked,ys,xs,n,model,method)>=.5
        detail=(ys[:count],xs[:count],values[:count].copy(),ignore[:count].copy())
        values[ignore]=-1.
    else:
        detail=None
        values[blocked[ys,xs]]=-1.
    if pad:
        values=footprint(values,tiles,ys,xs,n,count,delta)
        tiles[ys[count:]+1,xs[count:]+1]=-1
    z=cost(values,(ic.min(),ic.max()),floor=FLOOR)
    z[values<0]=-1.
    del values
    z=z.ravel()
    # Theta* can cross several disjoint windows with just one long edge.
    # Sample that edge at half a sub-cell, retain the original line outside,
    # and snap each local entry and exit to its own sub-cell for search.
    sparse=np.max(np.abs(np.diff(path,axis=0)))>1
    if sparse:
        from metrics import densify
        path=densify(path,.5/n)
        fine=np.floor((path+.5)*n).astype(np.int64)
        index=fine//n
        offsets=(fine[:,0]%n)*n+fine[:,1]%n
        inside=mask[tuple(index.T)]
    else:
        index=path
        offsets=np.full(len(path),n//2*n+n//2,np.int64)
        inside=mask[tuple(path.T)]
    switch=np.diff(np.r_[0,inside,0].astype(int))
    parts=[]; cur=0
    for i,j in zip(np.where(switch==1)[0],np.where(switch==-1)[0]):
        if j-i<2: continue
        parts.append(path[cur:i])
        p=tiled_search(z,tiles,ys,xs,n,index[i],index[j-1],offsets[i],offsets[j-1])
        if len(p)==1:
            p=path[[i,j-1]].astype(float)
        if len(p):
            p[0]=path[i];p[-1]=path[j-1]
            if taut and len(p)>2: p=tighten(p,z,tiles,n,blocked,(RADIUS+.02)/cell if body else -1.,3*n)
        else:
            p=path[i:j];stats['fallbacks']+=1
        parts.append(p);cur=j
    parts.append(path[cur:])
    return np.vstack(parts).astype(float),stats,detail
