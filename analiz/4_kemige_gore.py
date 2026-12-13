import pandas as pd, numpy as np
from scipy import stats
d=pd.read_csv('kemik_test.csv',sep=';',encoding='utf-8-sig')
d=d.drop_duplicates(['olgu','yontem','bolge'],keep='last')
print(d.shape, d.groupby('yontem').olgu.nunique().to_dict(), d['not'].dropna().unique())
k=pd.read_csv('test_sonuc.csv',sep=';',encoding='utf-8-sig').set_index('olgu')
t=pd.read_csv('karsi_ts.csv',sep=';',encoding='utf-8-sig').set_index('olgu')
for y,o in [('klasik',k),('ts',t)]:
    x=d[(d.bolge=='tumu')&(d.yontem==y)].set_index('olgu'); print(y,'tumu maxdiff dice',(x.dice-o.loc[x.index,'dice']).abs().max(),'assd',(x.assd_mm-o.loc[x.index,'assd_mm']).abs().max())
bas=set(pd.read_csv('basarisiz_olgular.csv',sep=None,engine='python',encoding='utf-8-sig').olgu); d['bas']=d.olgu.isin(bas)
rng=np.random.default_rng(0)
def q(s,n=3): return f"{s.median():.{n}f} ({s.quantile(.25):.{n}f}–{s.quantile(.75):.{n}f})"
def boot(x):
    x=np.asarray(x); s=[np.median(x[rng.integers(0,len(x),len(x))]) for _ in range(10000)]; return np.median(x),np.percentile(s,2.5),np.percentile(s,97.5)
for grp,sub in [('83',d),('72',d[~d.bas])]:
    print('==',grp)
    for b in ['kalca_kemikleri','sakrum','lomber','pelvik_halka']:
        for m,n in [('dice',3),('assd_mm',2),('hd95_mm',1),('hacim_farki_yuzde',1),('duyarlilik',3),('kesinlik',3)]:
            p=sub[sub.bolge==b].pivot(index='olgu',columns='yontem',values=m).dropna()
            df=p.klasik-p.ts; w=stats.wilcoxon(df).pvalue
            extra=' fark %.3f (%.3f,%.3f)'%boot(df) if m in('dice','assd_mm') else ''
            print(f"{b:16s}{m:18s} K {q(p.klasik,n)} | TS {q(p.ts,n)} | p={w:.2g} | K>TS {int((df>0).sum())}/{len(p)}{extra}")
s=d[(d.bolge=='sakrum')&(d.yontem=='klasik')]
print('sakrum hacim<-20:',(s.hacim_farki_yuzde<-20).sum(),'/',len(s),' 72de:',(s[~s.bas].hacim_farki_yuzde<-20).sum(), 'ref->model',s.ref_model_ort_mm.median(),'model->ref',s.model_ref_ort_mm.median())
s=d[(d.bolge=='sakrum')&(d.yontem=='ts')]; print('ts sakrum hacim<-20:',(s.hacim_farki_yuzde<-20).sum())
f=d[d.bas&(d.yontem=='klasik')&d.bolge.isin(['sakrum','kalca_kemikleri','lomber'])].pivot(index='olgu',columns='bolge',values='hacim_farki_yuzde').round(0); print(f)
# holm for 8 primary region tests (dice, assd x 4 regions) in 83
