import pandas as pd, numpy as np
from scipy import stats
r=lambda f: pd.read_csv(f,sep=';',encoding='utf-8-sig')
k=r('test_sonuc.csv').set_index('olgu'); ts=r('karsi_ts.csv').set_index('olgu'); e=r('karsi_esik.csv')
es=e[e.yontem=='esik'].set_index('olgu'); eb=e[e.yontem=='esik_buyuk'].set_index('olgu')
idx=k.index
rng=np.random.default_rng(0)
def boot(d,f=np.median,B=10000):
    d=np.asarray(d); s=[f(d[rng.integers(0,len(d),len(d))]) for _ in range(B)]
    return f(d),np.percentile(s,2.5),np.percentile(s,97.5)
def rb(d):
    d=np.asarray(d); d=d[d!=0]; rk=stats.rankdata(abs(d)); return (rk[d>0].sum()-rk[d<0].sum())/rk.sum()
def wil(n,x):
    lo,hi=stats.binomtest(x,n).proportion_ci(method='wilson'); return x/n,lo,hi
print('basarisizlik 11/83',wil(83,11)); print('femur 9/83',wil(83,9)); print('TS 0/83',wil(83,0))
print('dice>=0.90 64/83',wil(83,64))
ps={}
for ad,o in [('ts',ts),('esik',es),('esik_buyuk',eb)]:
    for m in ['dice','assd_mm','hd95_mm']:
        d=(k[m]-o.loc[idx,m]).values
        p=stats.wilcoxon(d).pvalue; ps[(ad,m)]=p
        print(ad,m,'medfark %.4f (%.4f, %.4f)'%boot(d),'rb=%.2f'%rb(d),'p=%.2g'%p)
d=(abs(k.hacim_farki_yuzde)-abs(ts.loc[idx,'hacim_farki_yuzde'])).values
print('mutlak hacim farki k-ts',boot(d),rb(d),stats.wilcoxon(d).pvalue)
d=(k.hacim_farki_yuzde-ts.loc[idx,'hacim_farki_yuzde']).values
print('hacim farki k-ts',boot(d),rb(d),stats.wilcoxon(d).pvalue)
# Holm
it=sorted(ps.items(),key=lambda x:x[1]); m=len(it); mx=0
for i,(kk,p) in enumerate(it):
    a=min(1,(m-i)*p); mx=max(mx,a); print('holm',kk,'%.3g'%mx)
# basarisiz olmayan 72
bas=pd.read_csv('basarisiz_olgular.csv',sep=None,engine='python',encoding='utf-8-sig')
print(bas.columns.tolist(), len(bas))
bo=set(bas.iloc[:,0]); ok=[i for i in idx if i not in bo]; print(len(ok))
for m in ['dice','assd_mm','hd95_mm']:
    d=(k.loc[ok,m]-ts.loc[ok,m]).values
    print('72',m,'medfark %.4f (%.4f, %.4f)'%boot(d),'rb=%.2f'%rb(d),'p=%.2g'%stats.wilcoxon(d).pvalue, 'ort %.4f'%d.mean())
# duyarlilik analizi: olcut esikleri
for h in [10,15,20,30]:
    for v in [-10,-15,-20,-25]:
        n=(((k.hd95_mm>h)&(k.hacim_farki_yuzde>0))|(k.hacim_farki_yuzde<v)).sum()
        print('hd95>',h,'hacim<',v,'->',n, end=' | ')
    print()
print('TS ayni olcut', (((ts.hd95_mm>20)&(ts.hacim_farki_yuzde>0))|(ts.hacim_farki_yuzde<-20)).sum())
