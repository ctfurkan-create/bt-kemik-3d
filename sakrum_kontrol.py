# -*- coding: utf-8 -*-
"""
sakrum_kontrol.py  (v1.0)  -  Klasik yöntem sakrumu neden eksik buluyor?

Kayıtlı maskeleri (klasik_cikti) kullanır; hiçbir şeyi yeniden hesaplamaz.
Sakrum ve kalça kemikleri için ayrı ayrı şunları ölçer:
  - referans kemiğin ne kadarı eşiğin (175 HU) altında
  - eşik altındaki bu voksellerin ne kadarını yöntem yine de modele katmış (doldurma başarısı)
  - kaçırılan voksellerin HU değeri, kemik yüzeyinden derinliği
  - kaçırılan voksellerin ne kadarı dışarıya açık bir boşlukta (kapalı bir boşlukta değil)

Kullanım:
    python sakrum_kontrol.py --klasor "C:\\...\\dogrulama_veri" --atla 20 --cikti sakrum_kontrol.csv
"""
import argparse
import csv
import os
import sys

import numpy as np
from scipy import ndimage as ndi

import dogrulama as D

BOLGE = [("sakrum", (1,)), ("kalca_kemikleri", (2, 3)), ("lomber", (4,))]
SUTUN = ["olgu", "bolge", "ref_hacim_cm3", "duyarlilik", "ref_hu_ortanca", "ref_esik_alti_yuzde",
         "esik_alti_yakalanan_yuzde", "esik_ustu_yakalanan_yuzde", "kacan_hacim_cm3", "kacan_hu_ortanca",
         "kacan_esik_alti_yuzde", "kacan_derinlik_ortanca_mm", "kacan_2mm_derin_yuzde", "kacan_disari_acik_yuzde"]


def olc(hu, lab, seg, sp, etk, thr):
    rk = np.isin(lab, etk)
    if not rk.any():
        return None
    idx = np.argwhere(rk)
    pay = np.ceil(15.0 / np.array(sp)).astype(int)            # 15 mm pay
    lo = np.maximum(idx.min(0) - pay, 0)
    hi = np.minimum(idx.max(0) + 1 + pay, rk.shape)
    box = tuple(slice(a, b) for a, b in zip(lo, hi))
    hu, lab, seg, rk = hu[box], lab[box], seg[box], rk[box]
    vox = float(np.prod(sp)) / 1000.0
    alt = hu < thr
    kacan = rk & ~seg
    nr, nk = int(rk.sum()), int(kacan.sum())
    r = dict(ref_hacim_cm3=nr * vox, duyarlilik=1 - nk / nr, ref_hu_ortanca=float(np.median(hu[rk])),
             ref_esik_alti_yuzde=100.0 * (rk & alt).sum() / nr,
             esik_alti_yakalanan_yuzde=100.0 * (rk & alt & seg).sum() / max((rk & alt).sum(), 1),
             esik_ustu_yakalanan_yuzde=100.0 * (rk & ~alt & seg).sum() / max((rk & ~alt).sum(), 1),
             kacan_hacim_cm3=nk * vox)
    if nk:
        derin = ndi.distance_transform_edt(lab > 0, sampling=sp)[kacan]   # referans kemik yüzeyinden içeri (mm)
        # dışarıya açık mı: model dışındaki vokseller içinde, kutunun kenarına bağlı olan bileşen(ler)
        bos, _ = ndi.label(~seg)
        kenar = np.zeros_like(seg)
        kenar[0], kenar[-1], kenar[:, 0], kenar[:, -1], kenar[:, :, 0], kenar[:, :, -1] = (True,) * 6
        acik_etiket = np.unique(bos[kenar & ~seg])
        acik = np.isin(bos, acik_etiket[acik_etiket > 0])
        r.update(kacan_hu_ortanca=float(np.median(hu[kacan])), kacan_esik_alti_yuzde=100.0 * (kacan & alt).sum() / nk,
                 kacan_derinlik_ortanca_mm=float(np.median(derin)), kacan_2mm_derin_yuzde=100.0 * (derin > 2.0).mean(),
                 kacan_disari_acik_yuzde=100.0 * (kacan & acik).sum() / nk)
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--klasor", required=True)
    ap.add_argument("--esik", type=int, default=175)
    ap.add_argument("--atla", type=int, default=0)
    ap.add_argument("--en-fazla", type=int, default=0, dest="en_fazla")
    ap.add_argument("--cikti", default="sakrum_kontrol.csv")
    ap.add_argument("--klasik-klasor", default="klasik_cikti", dest="klasik_klasor")
    args = ap.parse_args()
    olgular = D.otomatik_esle(args.klasor)[args.atla:]
    if args.en_fazla:
        olgular = olgular[: args.en_fazla]
    with open(args.cikti, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, SUTUN, delimiter=";")
        w.writeheader()
        for i, (ad, ct_yolu, kaynak) in enumerate(olgular, 1):
            yol = os.path.join(args.klasik_klasor, ad + ".nii.gz")
            if not os.path.isfile(yol):
                print(f"[{i}/{len(olgular)}] {ad} | maske yok: {yol}")
                continue
            try:
                ct_img = D.oku(ct_yolu)
                sp = tuple(float(s) for s in ct_img.GetSpacing())
                hu = D.dizi(ct_img).astype(np.int16)
                lab = D.dizi(D.maskeyi_esle(D.oku(kaynak[1]), ct_img)).astype(np.int16)
                seg = D.dizi(D.maskeyi_esle(D.oku(yol), ct_img)) > 0
                ozet = []
                for b, etk in BOLGE:
                    r = olc(hu, lab, seg, sp, etk, args.esik)
                    if r is None:
                        continue
                    w.writerow(dict(olgu=ad, bolge=b, **{k: f"{v:.3f}" for k, v in r.items()}))
                    ozet.append(f"{b}: eşik altı %{r['ref_esik_alti_yuzde']:.0f}, yakalanan %{r['esik_alti_yakalanan_yuzde']:.0f}")
                f.flush()
                print(f"[{i}/{len(olgular)}] {ad} | " + " | ".join(ozet))
            except Exception as e:  # noqa: BLE001
                print(f"[{i}/{len(olgular)}] {ad} | HATA: {e}")
    print("Bitti ->", os.path.abspath(args.cikti))


if __name__ == "__main__":
    main()
