"""Static-grid solvers, directed edge cost = step length * normalized inverse IC."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent.parent/'varic'/'.deps'))
from numba import njit
import numpy as np
import math, heapq

DY=(-1,-1,-1,0,0,1,1,1)
DX=(-1,0,1,-1,1,-1,0,1)
DS=(math.sqrt(2.),1.,math.sqrt(2.),1.,1.,math.sqrt(2.),1.,math.sqrt(2.))

@njit(cache=True)
def line_cost(z,i,j):
    # Integrate the cost of the cells crossed by a line between centres.
    w=z.shape[1]
    y,x=i//w,i%w
    dy,dx=j//w-y,j%w-x
    sy,sx=np.sign(dy),np.sign(dx)
    ay,ax=abs(dy),abs(dx)
    length=math.hypot(dy,dx)
    a=b=0
    prev=total=0.
    while True:
        if z[y,x]<0: return np.inf
        u=(a+.5)/ay if ay else 2.
        v=(b+.5)/ax if ax else 2.
        r=min(u,v,1.)
        total+=(r-prev)*z[y,x]
        if r==1.: return length*total
        if u<=v: y+=sy; a+=1
        if v<=u: x+=sx; b+=1
        prev=r

@njit(cache=True,nogil=True)
def solve(z,start,goal,mode=1):
    # mode 0 Dijkstra, 1 paper A*, 2 static D* Lite, 3 weighted Theta*
    h,w=z.shape
    s=start[0]*w+start[1]; t=goal[0]*w+goal[1]
    if mode==2: s,t=t,s
    gy,gx=t//w,t%w
    diag=math.hypot(h,w)
    parent=np.full(h*w,-1,np.int32)
    best=np.full(h*w,np.inf)
    done=np.zeros(h*w,np.uint8)
    best[s]=0.
    heap=[(0.,0.,s)]
    # On a fixed grid with h=0, D* Lite propagates rhs from the goal.
    # g is infinite until popped, then g=rhs. No edge updates/underconsistent states.
    while heap:
        key,g,i=heapq.heappop(heap)
        if done[i] or g>best[i]: continue
        done[i]=1
        if i==t: break
        y,x=i//w,i%w
        for k in range(8):
            yy,xx=y+DY[k],x+DX[k]
            if yy<0 or yy>=h or xx<0 or xx>=w or z[yy,xx]<0: continue
            j=yy*w+xx
            if done[j]: continue
            val=g+DS[k]*(z[y,x] if mode==2 else z[yy,xx])
            p=i
            if mode==3 and parent[i]>=0:
                a=parent[i]
                v=best[a]+line_cost(z,a,j)
                if v<=val: val=v; p=a
            if val<best[j]:
                best[j]=val
                parent[j]=p
                heuristic=.5*(z[yy,xx]+math.hypot(gy-yy,gx-xx)/diag) if mode in (1,3) else 0.
                heapq.heappush(heap,(val+heuristic,val,j))
    if not done[t]: return np.empty((0,2),np.int64)
    n=1; a=t
    while a!=s:
        n+=1; a=parent[a]
    result=np.empty((n,2),np.int64)
    for k in range(n):
        j=k if mode==2 else n-1-k
        result[j,0]=t//w; result[j,1]=t%w
        t=parent[t]
    return result

