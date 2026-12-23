import pandas as pd,numpy as np
from scipy.stats import wilcoxon,binomtest
pd.set_option('display.width',260);pd.set_option('display.max_columns',40);pd.set_option('display.max_rows',200)
D={a:pd.read_csv(f'results/{a}/routes.csv') for a in ('third','second')}
cols=['PL_km','S_rad_km','kappa','Rfc_pct','Cbar','J','Cbody','Jbody','E_haz_pct','E_joint_pct','E_slope_pct','cells']
for a,d in D.items():
    g=d.groupby('variant');t=g[cols].mean().round(4);t.insert(0,'clear',g.clear.sum());t.insert(1,'n',g.size());t.insert(2,'clear_new',d[d.new].groupby('variant').clear.sum());t['rounds']=g.rounds.max();t['fb']=g.fallbacks.sum()
    print('=====',a);print(t.to_string())
def test(a,x,refs,metrics,sub=None):
    d=D[a] if sub is None else D[a][D[a].new==sub]
    for m in metrics:
        v=d.pivot(index='od',columns='variant',values=m);fam=[]
        for r in refs:
            if r not in v: continue
            q=(v[x]-v[r]).dropna();fam.append([r,q.mean(),100*q.mean()/v.loc[q.index,r].mean() if v[r].mean() else np.nan,(q<-1e-9).sum(),1. if np.allclose(q,0) else wilcoxon(q).pvalue,len(q)])
        fam.sort(key=lambda f:f[-2]);prev=0
        for i,f in enumerate(fam): prev=max(prev,min(1,f[-2]*(len(fam)-i)));print(f'{a:6s} {x} vs {f[0]:12s} {m:11s} d={f[1]:9.4f} ({f[2]:6.2f}%) lower {f[3]}/{f[5]} pHolm={prev:.2g}')
def mcn(a,x,r):
    v=D[a].pivot(index='od',columns='variant',values='clear');b=int(((v[x]==1)&(v[r]==0)).sum());c=int(((v[x]==0)&(v[r]==1)).sum());return b,c,binomtest(b,b+c).pvalue if b+c else 1
if __name__=='__main__':
    for a in D:
        test(a,'F5',['F1','F2','F3','F4'],['PL_km','E_haz_pct','E_joint_pct'])
        test(a,'VARIC',['F5','Smooth','Corridor','NoFootprint','Kriging','Bilinear','NoInterp','NoTaut'],['PL_km','S_rad_km','Jbody','E_haz_pct'])
        test(a,'VARIC',['F5'],['Jbody','PL_km','S_rad_km','J'],True)
        for r in ('F5','Smooth','TurnsOnly','NoFootprint'): print(a,'McNemar VARIC vs',r,mcn(a,'VARIC',r))
    both=pd.concat([D[a].assign(od=a+D[a].od) for a in D]);D['both']=both
    for r in ('F5','Smooth','TurnsOnly','NoFootprint'): print('both McNemar',r,mcn('both','VARIC',r))
    for a in ('third','second'):
        d=D[a];print(a);print(d[d.variant.isin(['F1','F2','F3','F4','F5'])].pivot_table(index='group',columns='variant',values=['E_haz_pct','PL_km']).round(1).to_string())
        test(a,'CoarseNearest',['Coarse','CoarseBilinear','CoarseKriging'],['J','Jbody'])
