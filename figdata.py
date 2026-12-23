"""Real-data extracts for the schematic figures (Figs. 1, 3, 4, 5). Writes figdata.npz.
usage: python figdata.py; copy results/figdata.npz to latex/figures/code/"""
from data import *; from refine import *; from metrics import Metrics
import pandas as pd
R=lambda a,o,v:np.load(OUT/a/'routes'/f'{o}_{v}.npz')['path']
D={a:load(a) for a in ('third','second')}; F={}
def heading_turns(p):
    d=np.diff(p.astype(float),axis=0); a=np.arctan2(d[:,0],d[:,1]); return p[1:-1][np.abs((np.diff(a)+np.pi)%(2*np.pi)-np.pi)>.1]
def window(area,o,r0,r1,c0,c1,key,variants):
    ic,bl,m,s=D[area][:4]; cell=D[area][5]['cell']; w=np.s_[r0:r1,c0:c1]
    F[key+'_ic']=ic[w]; F[key+'_bl']=bl[w]; F[key+'_haz']=m['haz'][w]; F[key+'_org']=np.array([r0,c0])
    f2=s[1][w].copy(); F[key+'_f2']=1-(f2-FLOOR)                     # suitability on F2, 1 = best
    for v in variants: F[f'{key}_{v}']=R(area,o,v)-[r0,c0]
    p=R(area,o,'F5'); T=heading_turns(p); H=contacts(p.astype(float),bl,(RADIUS+.05)/cell)
    mk=H.copy(); mk[tuple(T.astype(int).T)]=True
    F[key+'_win']=ndi.maximum_filter(mk,3)[w]; F[key+'_turns']=T-[r0,c0]; F[key+'_hit']=np.argwhere(H)-[r0,c0]
window('third','S6',277,342,925,1010,'s6',['F2','F5'])
window('third','L13',903,923,1708,1730,'l13',['F5','Corridor','VARIC'])
window('second','L2',519,535,438,466,'l2',['F5','NoTaut','VARIC'])
ic,bl,_,_,_,info=D['second']; mk=np.zeros_like(bl); mk[526:531,448:453]=True; p,_,_=replan(ic,bl,R('second','L2','F5'),mk,info['cell'],fit(ic),11); F['l2_All']=p-[519,438]   # every cell of Fig. 1d refined
window('third','L10',644,662,1446,1461,'l10',['F5','NoTaut','VARIC'])
window('third','S13',79,275,1197,1393,'s13',['F2','F5'])
window('second','L1',913,931,1398,1416,'tp',['F5','NoTaut','VARIC'])
o=pd.read_csv(OUT/'third/OD.csv').set_index('od').loc['S7']
window('third','S7',165,335,1378,1555,'s7',['F2','F5','VARIC'])
# distance to the destination of S7 in cells
yy,xx=np.mgrid[165:335,1378:1555]; F['s7_dist']=np.hypot(yy-o.ty,xx-o.tx)
# --- sub-cell IC (capped bilinear interpolation) and footprint cost of (2k+1) x (2k+1) cells around a turning point
def subcells(area,y,x,n,k):
    ic,bl=D[area][:2]; cell=D[area][5]['cell']; q=k+1; yy,xx=np.mgrid[y-q:y+q+1,x-q:x+q+1]; m=2*q+1
    v=interp(ic,yy.ravel(),xx.ravel(),n,fit(ic),'Capped'); v[bl[yy.ravel(),xx.ravel()]]=0
    v=v.reshape(m,m,n,n).transpose(0,2,1,3).reshape(m*n,m*n); off=np.mgrid[-n:n+1,-n:n+1].reshape(2,-1).T; rad=np.hypot(RADIUS*n/cell,np.sqrt(.5))
    gap=np.linalg.norm(np.maximum(np.abs(off)-.5,0),axis=1); f=ndi.minimum_filter(v,footprint=(gap<=rad).reshape(2*n+1,-1)); return v[n:-n,n:-n],f[n:-n,n:-n]
for o,(r0,r1,c0,c1),pts in (('L7',(517,535,446,461),[(527,455),(529,453)]),('L2',(519,537,441,456),[(530,453),(527,446)])):
    window('second',o,r0,r1,c0,c1,'r'+o,['F5','NoTaut','VARIC'])
    for y,x in pts:
        F[f'r{o}_{y}_{x}_v'],F[f'r{o}_{y}_{x}_f']=subcells('second',y,x,11,1); F[f'r{o}_{y}_{x}_v3'],F[f'r{o}_{y}_{x}_f3']=subcells('second',y,x,3,2)
# --- first iteration of the ant colony on pair S6 (rules and values of matched.py)
ic,bl,m,s,tr,info=D['third']; a=(ic.astype(float)-ic.min())/(ic.max()-ic.min()); base=R('third','S6','F5'); S,G=tuple(base[0]),tuple(base[-1])
score=float(np.dot(np.linalg.norm(np.diff(base,axis=0),axis=1),a[tuple(base[1:].T)])); alpha=max(.925,min(1.4,.9+.0004*score)); d0=np.hypot(S[0]-G[0],S[1]-G[1])
for tag,add in (('none',0.),('seed',200.)):
    tau=np.full(ic.shape,5.)
    if add:
        for p,q in zip(base[:-1],base[1:]): tau[tuple(p)]+=add; tau[tuple(q)]+=add
    rng=np.random.default_rng(1); ok=[]
    for k in range(50):
        u=S; seen={S}; path=[S]
        while u!=G:
            c=[(u[0]+i,u[1]+j) for i in (-1,0,1) for j in (-1,0,1) if (i or j)]
            c=[q for q in c if q not in seen and 0<=q[0]<ic.shape[0] and 0<=q[1]<ic.shape[1] and not bl[q]]
            if not c: break
            w=np.array([tau[q]**alpha*(.8*d0/(np.hypot(q[0]-G[0],q[1]-G[1])+1e-6)+30*a[q])**5 for q in c])
            u=c[rng.choice(len(c),p=w/w.sum())]; seen.add(u); path.append(u)
        ok.append(u==G)
        if k<15: F[f'ant_{tag}_{k}']=np.array(path)-[277,925]
    F[f'ant_{tag}_ok']=np.array(ok); print(tag,'arrived',sum(ok[:15]),'of 15;',sum(ok),'of 50','alpha',alpha)
F['alpha_S6']=alpha
# --- seed-path length L_s and alpha of the 60 main-area pairs
q=[]
for od in pd.read_csv(OUT/'third/OD.csv').od:
    p=R('third',od,'F5'); q.append(np.dot(np.linalg.norm(np.diff(p,axis=0),axis=1),a[tuple(p[1:].T)]))
F['Ls']=np.array(q); print('Ls',np.percentile(q,(0,25,50,75,100)))
np.savez_compressed(OUT/'figdata.npz',**F); print(len(F))
