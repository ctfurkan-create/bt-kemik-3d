import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import stats
d = pd.read_csv("test_sonuc.csv", sep=";")
d = d[d.dice.notna()].copy()
d["no"] = d.olgu.str[-4:]
# Başarısızlık tanımı (önceden: kaba yüzey hatası): HD95 > 20 mm
d["femur"] = (d.hd95_mm > 20) & (d.hacim_farki_yuzde > 0)
d["eksik"] = (d.hacim_farki_yuzde < -20)
def ozet(x):
    q1, m, q3 = np.percentile(x, [25, 50, 75]); return f"{x.mean():.3f} ± {x.std(ddof=1):.3f} | ortanca {m:.3f} [{q1:.3f}–{q3:.3f}] | aralık {x.min():.3f}–{x.max():.3f}"
cols = ["dice","jaccard","duyarlilik","kesinlik","hacim_farki_yuzde","assd_mm","hd95_mm","mesh_ort_mm","mesh_p95_mm","sure_sn"]
print("TEST n =", len(d))
for c in cols: print(f"  {c:18s}", ozet(d[c]))
print("\nBaşarısızlık: femur ayrılamadı (HD95>20 & hacim fazlası):", d.femur.sum(), list(d.no[d.femur]))
print("Belirgin eksik (hacim < -%20):", d.eksik.sum(), list(d.no[d.eksik]))
ok = d[~d.femur & ~d.eksik]
print(f"\nBaşarısızlıklar dışında n={len(ok)}")
for c in ["dice","assd_mm","hd95_mm","mesh_ort_mm"]: print(f"  {c:18s}", ozet(ok[c]))
# eşik oranları
for t in (0.90, 0.85): print(f"Dice ≥ {t}: {(d.dice>=t).sum()}/{len(d)} (%{100*(d.dice>=t).mean():.0f})")
print(f"Basılacak model ort. hata ≤ 1,5 mm: {(d.mesh_ort_mm<=1.5).sum()}/{len(d)}")
# Bland-Altman hacim
a, b = d.prog_hacim_cm3, d.ref_hacim_cm3; diff = a-b; mean = (a+b)/2
bias, sd = diff.mean(), diff.std(ddof=1); loa = (bias-1.96*sd, bias+1.96*sd)
icc_r = stats.pearsonr(a, b)
# ICC(2,1) mutlak uyum
X = np.c_[b, a]; n, k = X.shape; gm = X.mean()
msr = k*((X.mean(1)-gm)**2).sum()/(n-1); msc = n*((X.mean(0)-gm)**2).sum()/(k-1)
mse = ((X - X.mean(1)[:,None] - X.mean(0)[None,:] + gm)**2).sum()/((n-1)*(k-1))
icc = (msr-mse)/(msr+(k-1)*mse+k*(msc-mse)/n)
print(f"\nHacim: program {a.mean():.0f}±{a.std():.0f} cm³, referans {b.mean():.0f}±{b.std():.0f} cm³; fark {bias:.1f} cm³, %95 uyum sınırı {loa[0]:.1f} – {loa[1]:.1f}; r={icc_r[0]:.3f}; ICC(2,1)={icc:.3f}")
w = stats.wilcoxon(a, b); print(f"Wilcoxon p={w.pvalue:.4f}")
# Ayar vs test (175 HU)
s = pd.read_csv("ayar.csv", sep=";"); s = s[(s.esik_HU==175)]
print(f"\nAyar grubu (175 HU, n={len(s)}) Dice ortanca {s.dice.median():.3f} | test {d.dice.median():.3f}; Mann-Whitney p={stats.mannwhitneyu(s.dice, d.dice).pvalue:.3f}")
print("Voksel düzlem içi aralık:", d.voksel_mm.str.split('x').str[0].astype(float).agg(['min','max']).tolist())
print("Süre ortanca", d.sure_sn.median(), "sn")
# korelasyon: voksel boyutu vs dice
vx = d.voksel_mm.str.split('x').str[0].astype(float); print("Spearman voksel–Dice:", stats.spearmanr(vx, d.dice))

# ---- ŞEKİLLER
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#222222", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.edgecolor":INK2,"axes.labelcolor":INK,"xtick.color":INK2,"ytick.color":INK2,"axes.spines.top":False,"axes.spines.right":False})
lab = {"ok":"Successful", "femur":"Femur not separated", "eksik":"Marked under-segmentation (volume < −20%)"}
d["grup"] = np.where(d.femur, "femur", np.where(d.eksik, "eksik", "ok"))
STY = {"ok":(BLUE,"o"), "femur":(ORANGE,"^"), "eksik":(INK2,"s")}
fig, ax = plt.subplots(1, 3, figsize=(9.5, 3.4))
rng = np.random.default_rng(1)
for i,(c,t) in enumerate([("dice","Dice similarity coefficient"),("assd_mm","Average symmetric surface distance (mm)"),("hd95_mm","95th-percentile Hausdorff distance (mm)")]):
    A = ax[i]; A.boxplot(d[c], widths=0.45, showfliers=False, medianprops=dict(color=INK, lw=1.5), boxprops=dict(color=INK2), whiskerprops=dict(color=INK2), capprops=dict(color=INK2))
    for g,(col,m) in STY.items():
        y = d[c][d.grup==g]; A.scatter(1+rng.uniform(-.16,.16,len(y)), y, s=16, color=col, marker=m, alpha=.9, edgecolors="white", linewidths=.5, label=lab[g], zorder=3)
    A.set_xticks([]); A.set_title(t, fontsize=9, color=INK); A.yaxis.grid(True, color=GRID, lw=.6); A.set_axisbelow(True)
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=8, ncol=3, loc="upper right", bbox_to_anchor=(0.99, 0.99))
fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig("Figure2_accuracy.png", dpi=300); fig.savefig("Figure2_accuracy.tif", dpi=300)
fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
A = ax[0]; lim = [min(a.min(), b.min())*0.95, max(a.max(), b.max())*1.03]
A.plot(lim, lim, color=INK2, lw=1, ls="--", label="Line of identity")
for g,(col,m) in STY.items():
    A.scatter(b[d.grup==g], a[d.grup==g], s=18, color=col, marker=m, edgecolors="white", linewidths=.5, label=lab[g], zorder=3)
A.set_xlim(lim); A.set_ylim(lim); A.set_xlabel("Reference volume (cm³)"); A.set_ylabel("Classical pipeline volume (cm³)"); A.set_title(f"A. Volume agreement (ICC = {icc:.2f})", fontsize=9, loc="left")
A = ax[1]
for g,(col,m) in STY.items():
    A.scatter(mean[d.grup==g], diff[d.grup==g], s=18, color=col, marker=m, edgecolors="white", linewidths=.5, zorder=3)
x0 = mean.min() - 0.02*(mean.max()-mean.min())
for y,t in ((bias,f"Mean diff. {bias:+.0f}"),(loa[0],f"−1.96 SD {loa[0]:+.0f}"),(loa[1],f"+1.96 SD {loa[1]:+.0f}")):
    A.axhline(y, color=INK2, lw=1, ls="-" if y==bias else "--", zorder=1)
    A.text(x0, y + (6 if y != loa[0] else -6), t + " cm³", va="bottom" if y != loa[0] else "top", ha="left", fontsize=7.5, color=INK, bbox=dict(fc="white", ec="none", pad=1), zorder=4)
A.axhline(0, color=GRID, lw=.8); A.set_xlabel("Mean volume (cm³)"); A.set_ylabel("Classical pipeline − reference (cm³)"); A.set_title("B. Bland–Altman plot", fontsize=9, loc="left")
for x in ax: x.grid(True, color=GRID, lw=.6); x.set_axisbelow(True)
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=8, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig("Figure3_volume.png", dpi=300); fig.savefig("Figure3_volume.tif", dpi=300)
# Tablo
rows=[]
for c,ad in [("dice","Dice"),("jaccard","Jaccard"),("duyarlilik","Duyarlılık"),("kesinlik","Kesinlik"),("hacim_farki_yuzde","Hacim farkı (%)"),("assd_mm","ASSD (mm)"),("hd95_mm","HD95 (mm)"),("mesh_ort_mm","Basılacak model ort. hata (mm)"),("mesh_p95_mm","Basılacak model %95 hata (mm)"),("sure_sn","İşlem süresi (sn)")]:
    x=d[c]; q1,m,q3=np.percentile(x,[25,50,75]); rows.append([ad, f"{x.mean():.2f} ± {x.std(ddof=1):.2f}", f"{m:.2f} ({q1:.2f}–{q3:.2f})", f"{x.min():.2f}–{x.max():.2f}"])
pd.DataFrame(rows, columns=["Ölçüt","Ortalama ± SS","Ortanca (ÇAA)","Aralık"]).to_csv("Tablo1_dogruluk.csv", sep=";", index=False, encoding="utf-8-sig")
d[d.femur|d.eksik][["olgu","dice","hacim_farki_yuzde","hd95_mm","hd_maks_mm","parca_sayisi"]].to_csv("basarisiz_olgular.csv", sep=";", index=False, encoding="utf-8-sig")
