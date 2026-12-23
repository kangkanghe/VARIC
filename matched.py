from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
import numpy as np
import math, os, argparse
from search import njit
from data import load,ROOT
from data import OUT

VARIANTS=['VARIC','NoSeed','NoPWAM','NoIPDUM','ACO']
OUTDIR=OUT/'matched'

@njit(cache=True,nogil=True)
def run(a,z,base,v,seed,rounds=3000,tape=None):
    np.random.seed(seed)
    h,w=a.shape
    size=h*w
    jumps=np.array([-w-1,-1,w-1,-w,w,-w+1,1,w+1])
    lengths=np.array([math.sqrt(2.),1.,math.sqrt(2.),1.,1.,math.sqrt(2.),1.,math.sqrt(2.)])
    origin=base[0,0]*w+base[0,1]
    target=base[-1,0]*w+base[-1,1]
    gy,gx=base[-1,0],base[-1,1]
    d0=math.sqrt((gy-base[0,0])**2+(gx-base[0,1])**2)+1e-6
    quality=a.ravel()
    objective=z.ravel()
    # Boundary guard is excluded by the visitation check.
    seen=np.zeros(size,np.int32)
    seen[:w]=-1; seen[-w:]=-1; seen[::w]=-1; seen[w-1::w]=-1
    seen[objective<0.]=-1
    tau=np.full(size,5.)
    stamp=np.zeros(size,np.int32)
    ratios=np.zeros(size)
    age=np.zeros(size,np.int32)
    weight=np.empty(size)
    score=0.
    for j in range(len(base)-1):
        y,x=base[j]; yy,xx=base[j+1]
        u=y*w+x; k=yy*w+xx
        if v!=1 and v!=4:
            if quality[u]!=0:tau[u]+=200.
            if quality[k]!=0:tau[k]+=200.
        score+=math.sqrt((y-yy)**2+(x-xx)**2)*quality[k]
    alpha=1. if v==2 or v==4 else max(.925,min(1.4,.9+.0004*score))
    maximum=tau.max()
    # Lazy decay. At most ~820 multiplications before zero, no artificial
    # pheromone floor. Preserve the old float64 underflow for long runs.
    decay=np.ones(rounds+1)
    for j in range(1,rounds+1):decay[j]=decay[j-1]*.4
    scratch=np.empty(size,np.int32)
    winner=np.empty(size,np.int32)
    best=np.inf; nbest=0
    history=np.empty(rounds)
    arrivals=np.zeros(rounds,np.int32)
    attempts=0; dead=0; draws=0
    # Evaporation is a factor common to all cells and cancels in the transition
    # rule until the first deposit. The clock therefore starts with the first
    # best path; later deposits are scaled by the decay left out. This avoids the
    # float64 underflow after ~815 rounds, which zeroed ordinary cells before the
    # seed cells and forced all ants onto the seed path.
    clock=0; scale=1.
    prob=np.empty(8)
    # Cache the exact conditional probability interval at each step of ant 0.
    # Other ants still use an independent variate at every step. They follow
    # the cached prefix up to the first different move, at which point the
    # visited set and accumulated cost are restored before normal traversal.
    reference=np.empty(size,np.int32)
    interval=np.empty((size,4))
    first_len=0
    for it in range(rounds):
        f=it/3000.
        num=int(50-35*f)
        beta=5.*(1.+f)
        wd=.8-.5*f; wc=30.+30.*f
        if v in (3,4):wd=.55;wc=45.;beta=7.5

        for ant in range(num):
            attempts+=1
            pos=origin; seen[pos]=attempts
            m=1; scratch[0]=pos
            value=0.
            replay=False
            if ant>0:
                for r in range(first_len-1):
                    rand=np.random.random() if tape is None else tape[draws]
                    draws+=1
                    mark=rand*interval[r,2]
                    if not (interval[r,0]<=mark<interval[r,1]):
                        replay=True
                        m=r+1
                        for b in range(m):
                            scratch[b]=reference[b]
                            seen[reference[b]]=attempts
                        pos=reference[r]
                        value=interval[r,3]
                        break
                if not replay:
                    if reference[first_len-1]==target:arrivals[it]+=1
                    elif first_len==1:dead+=1
                    continue
            while pos!=target:
                total=0.
                for k in range(8):
                    u=pos+jumps[k]
                    if seen[u]!=attempts and seen[u]!=-1:
                        if age[u]!=it+1:
                            if ratios[u]==0.:
                                ratios[u]=d0/(math.sqrt((u//w-gy)**2+(u%w-gx)**2)+1.e-6)
                            gap=clock-stamp[u]
                            if gap>=1300:
                                pher=0.
                            elif gap<=780:
                                pher=tau[u]*decay[gap]
                            else:
                                pher=tau[u]*decay[780]
                                for _ in range(780,gap):
                                    pher*=.4
                                    if pher==0.:break
                            weight[u]=0. if pher==0. else pher**alpha*(ratios[u]*wd+quality[u]*wc)**beta
                            age[u]=it+1
                        total+=weight[u]
                    prob[k]=total
                if total==0:
                    if m==1:dead+=1
                    break
                if replay:
                    replay=False
                else:
                    rand=np.random.random() if tape is None else tape[draws]
                    draws+=1
                mark=rand*total
                k=0
                while k<7 and prob[k]<=mark:k+=1
                while k>0 and prob[k]==prob[k-1]:k-=1
                if ant==0:
                    interval[m-1,0]=prob[k-1] if k else 0.
                    interval[m-1,1]=prob[k]
                    interval[m-1,2]=total
                    interval[m-1,3]=value
                pos+=jumps[k]
                value+=lengths[k]*objective[pos]
                seen[pos]=attempts
                scratch[m]=pos; m+=1
            if ant==0:
                first_len=m
                reference[:m]=scratch[:m]
            if pos==target:
                arrivals[it]+=1
                if value<best:
                    best=value; nbest=m
                    winner[:m]=scratch[:m]
        if nbest:
            delta=(10./best if best else 1.e-6)*scale
            for j in range(nbest):
                u=winner[j]
                g_=clock-stamp[u]
                tau[u]=(tau[u]*decay[min(g_,rounds)]+delta)*.4
                stamp[u]=clock+1
            clock+=1
        elif scale<1.e150: scale/=.4
        history[it]=best
    result=np.empty((nbest,2),np.int64)
    for j in range(nbest):
        result[j,0]=winner[j]//w-1; result[j,1]=winner[j]%w-1
    return result,history,arrivals,alpha,score,maximum,dead,draws

