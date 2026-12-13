# Sakrumdaki eksik segmentasyonun nedeni (sakrum_kontrol.py çıktısından)
import pandas as pd
from scipy import stats
d = pd.read_csv("sakrum_kontrol.csv", sep=";", encoding="utf-8-sig")
q = lambda s, n=1: f"{s.median():.{n}f} ({s.quantile(.25):.{n}f}-{s.quantile(.75):.{n}f})"
for b in ["sakrum", "kalca_kemikleri", "lomber"]:
    s = d[d.bolge == b]
    print(f"{b}: ortanca HU {q(s.ref_hu_ortanca, 0)} | esik alti % {q(s.ref_esik_alti_yuzde)} | "
          f"esik altindan yakalanan % {q(s.esik_alti_yakalanan_yuzde)} | esik ustunden yakalanan % {q(s.esik_ustu_yakalanan_yuzde, 2)} | "
          f"kacan: esik alti % {q(s.kacan_esik_alti_yuzde)}, HU {q(s.kacan_hu_ortanca, 0)}, derinlik mm {q(s.kacan_derinlik_ortanca_mm)}")
p = d.pivot(index="olgu", columns="bolge")
for m in ["ref_esik_alti_yuzde", "esik_alti_yakalanan_yuzde"]:
    a, b = p[m]["sakrum"], p[m]["kalca_kemikleri"]
    print(m, "sakrum vs kalca: Wilcoxon p =", f"{stats.wilcoxon(a, b).pvalue:.2g}", "| sakrum daha yuksek:", int((a > b).sum()), "/", len(a))
s = d[d.bolge == "sakrum"]
r = stats.spearmanr(s.duyarlilik, s.ref_hu_ortanca)
print(f"sakrum duyarliligi ~ ortanca HU: Spearman rho = {r.statistic:.2f}, p = {r.pvalue:.2g}")
