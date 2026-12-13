import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
p=pd.read_csv("test_sonuc.csv",sep=";").set_index("olgu")
t=pd.read_csv("karsi_ts.csv",sep=";").set_index("olgu").reindex(p.index)
e=pd.read_csv("karsi_esik.csv",sep=";")
M=[("Threshold\nonly",e[e.yontem=="esik"].set_index("olgu").reindex(p.index),"#8a8a8a"),
   ("Threshold +\nlargest part",e[e.yontem=="esik_buyuk"].set_index("olgu").reindex(p.index),"#5c5c5c"),
   ("Classical\npipeline",p,"#257de0"),("Total-\nSegmentator",t,"#f47230")]
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
fig,ax=plt.subplots(1,3,figsize=(11.5,3.9),dpi=300)
rng=np.random.default_rng(1)
for a,(c,lab,log) in zip(ax,[("dice","Dice similarity coefficient",False),("assd_mm","Average symmetric surface distance (mm)",True),("hd95_mm","95th-percentile Hausdorff distance (mm)",True)]):
    for i,(n,d,col) in enumerate(M):
        y=d[c].values
        a.boxplot(y,positions=[i],widths=0.5,showfliers=False,patch_artist=True,medianprops=dict(color="#222",lw=1.6),
                  boxprops=dict(facecolor="none",edgecolor="#444"),whiskerprops=dict(color="#444"),capprops=dict(color="#444"))
        a.scatter(i+rng.uniform(-0.17,0.17,len(y)),y,s=9,color=col,alpha=0.75,linewidths=0,zorder=3)
    a.set_xticks(range(4)); a.set_xticklabels([m[0] for m in M],fontsize=8.5)
    a.set_ylabel(lab); a.grid(axis="y",color="#e6e6e6",lw=0.8); a.set_axisbelow(True)
    if log:
        a.set_yscale("log"); a.set_yticks([0.5,1,2,5,10,20,50,100,200]); a.get_yaxis().set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g")); a.minorticks_off()
fig.tight_layout(); fig.savefig("Figure4_comparison.png"); fig.savefig("Figure4_comparison.tif",dpi=300,pil_kwargs={"compression":"tiff_lzw"})
