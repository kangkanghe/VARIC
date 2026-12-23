import pandas as pd,numpy as np
from scipy.stats import wilcoxon
d=pd.read_csv('results/third/ants.csv');d['gap']=100*(d.final_cost/d.seed_cost-1)
a=d.pivot_table(index='od',columns='variant',values='success',aggfunc='sum');km=pd.read_csv('results/third/OD.csv').set_index('od').km
print(a.groupby(a.index.str[0]).sum())
f=[(r,wilcoxon(a.Seeded-a[r]).pvalue,(a.Seeded<a[r]).sum(),(a.Seeded>a[r]).sum()) for r in ('NoSeed','NoPWAM','NoIPDUM','ACO')];f.sort(key=lambda x:x[1]);p=0
for i,x in enumerate(f): p=max(p,min(1,x[1]*(4-i)));print('arrive',x,p)
print('seeded failures',a.Seeded[a.Seeded<10].to_dict(),km[a.Seeded[a.Seeded<10].index].to_dict())
print('arrive all', (a==10).sum().to_dict()); print('max km all10',{v:km[a.index[a[v]==10]].max() for v in a})
s=d[d.success==1]
for k in ('gap','tc','Jbody','PL_km','S_rad_km'):
    m=s.groupby(['od','variant'])[k].mean().unstack();md=s.groupby(['od','variant'])[k].median().unstack()
    print(k,'median of od-means',m.median().round(3).to_dict())
    f=[]
    for r in ('NoPWAM','NoIPDUM','NoSeed','ACO'):
        q=(m.Seeded-m[r]).dropna();f.append((r,len(q),round(m.Seeded[q.index].mean(),3),round(m[r][q.index].mean(),3),(q<-1e-9).sum(),(q>1e-9).sum(),wilcoxon(q).pvalue))
    f.sort(key=lambda x:x[-1]);p=0
    for i,x in enumerate(f): p=max(p,min(1,x[-1]*(4-i)));print('  ',x,'pH',round(p,5))
S=s[s.variant=='Seeded'];print('seeded gap: ==0',(S.gap.abs()<1e-7).mean(),'min',S.gap.min(),'median',S.gap.median(),'mean',S.gap.mean(),'q90',S.gap.quantile(.9),'max',S.gap.max())
print('raw clear',(S.raw_Rfc<1e-9).sum(),'clear',S.clear.sum(),len(S), 'rounds',s.rounds.max(),'fb',s.fallbacks.sum())
def psd(g,k): x=g.groupby('od')[k].agg(['var','count']);x=x[x['count']>1];return np.sqrt((x['var']*(x['count']-1)).sum()/(x['count']-1).sum())
t=pd.read_csv('results/third/ants_timing.csv');t['t']=t.search_s+t.refine_s.fillna(0)
print('time',t.groupby('variant').t.mean(),t[t.success==1].groupby('variant').t.mean())
r=pd.read_csv('results/third/routes.csv').pivot(index='od',columns='variant',values='Jbody')
ods=S.od.unique();print('J seeded vs astar on same',S.groupby('od').Jbody.mean().mean(),r.VARIC[ods].mean())
A=s[s.variant=='ACO'];o=A.od.unique();print('ACO short subset: J',A.groupby('od').Jbody.mean().mean(),'A*',r.VARIC[o].mean(),'PL astar',pd.read_csv('results/third/routes.csv').pivot(index='od',columns='variant',values='PL_km').VARIC[o].mean())
print(s.groupby('variant').search_s.mean())
