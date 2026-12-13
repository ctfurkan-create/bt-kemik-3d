# -*- coding: utf-8 -*-
"""
karsilastirma.py  |  sürüm 1.0
Aynı BT'lerde karşılaştırma yöntemlerini çalıştırır ve dogrulama.py ile AYNI ölçütleri hesaplar.
dogrulama.py ve bt_kemik_3d.py ile aynı klasörde durmalıdır.

Yöntemler (--yontem, virgülle birden çok verilebilir):
  esik        : yalnız eşikleme (HU >= eşik). Doldurma, ayırma, seçim yok.
  esik_buyuk  : eşikleme + en büyük bağlı bileşen (elle yapılan en basit temizlik).
  ts          : TotalSegmentator (derin öğrenme). Kalça kemikleri + sakrum + lomber omurlar birleşimi.
                Önce kur:  pip install TotalSegmentator
                İlk çalıştırmada model ağırlıklarını internetten indirir (bir kez).

Örnek:
  python karsilastirma.py --klasor C:\\...\\dogrulama_veri --atla 20 --yontem esik,esik_buyuk --cikti karsi_esik.csv
  python karsilastirma.py --klasor C:\\...\\dogrulama_veri --atla 20 --yontem ts --cikti karsi_ts.csv

Yarıda kesilirse aynı komut kaldığı yerden devam eder (CSV'de olan olgu+yöntem atlanır).
"""
import argparse
import csv
import os
import sys
import time

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dogrulama as D  # noqa: E402

TS_YAPILAR = ["hip_left", "hip_right", "sacrum", "vertebrae_S1",
              "vertebrae_L5", "vertebrae_L4", "vertebrae_L3", "vertebrae_L2", "vertebrae_L1"]
SUTUN = ["olgu", "yontem", "ref_hacim_cm3", "prog_hacim_cm3", "hacim_farki_yuzde", "dice", "jaccard",
         "duyarlilik", "kesinlik", "assd_mm", "hd95_mm", "hd_maks_mm", "sure_sn", "not"]


def esik_maskesi(hu, thr, buyuk):
    m = hu >= thr
    if buyuk and m.any():
        lab, n = ndi.label(m)
        if n > 1:
            m = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    return m


def ts_maskesi(ct_yolu, ct_img, ad, args):
    """TotalSegmentator'ı çalıştırır; çıktı ts_cikti/<ad>.nii.gz olarak saklanır."""
    try:
        from totalsegmentator.python_api import totalsegmentator
    except ImportError:
        raise RuntimeError("TotalSegmentator kurulu değil. Terminale yaz: pip install TotalSegmentator")
    os.makedirs(args.ts_klasor, exist_ok=True)
    out = os.path.join(args.ts_klasor, ad + ".nii.gz")
    girdi = D.B.ascii_yol(ct_yolu) if hasattr(D.B, "ascii_yol") else ct_yolu
    totalsegmentator(girdi, out, ml=True, roi_subset=TS_YAPILAR, device=args.cihaz,
                     fast=args.hizli, quiet=True)
    return D.dizi(D.maskeyi_esle(D.oku(out), ct_img)) > 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--klasor", required=True, help="BT ve maskelerin olduğu klasör (dogrulama.py ile aynı)")
    ap.add_argument("--yontem", default="esik,esik_buyuk", help="esik, esik_buyuk, ts (virgülle)")
    ap.add_argument("--esik", type=float, default=175)
    ap.add_argument("--atla", type=int, default=0)
    ap.add_argument("--en-fazla", type=int, default=0, dest="en_fazla")
    ap.add_argument("--cikti", default="karsilastirma.csv")
    ap.add_argument("--cihaz", default="cpu", help="TotalSegmentator için: cpu veya gpu")
    ap.add_argument("--hizli", action="store_true", help="TotalSegmentator hızlı (3 mm) modeli; makalede kullanma")
    ap.add_argument("--ts-klasor", default="ts_cikti", dest="ts_klasor")
    args = ap.parse_args()
    yontemler = [y.strip() for y in args.yontem.split(",") if y.strip()]
    for y in yontemler:
        if y not in ("esik", "esik_buyuk", "ts"):
            sys.exit(f"Bilinmeyen yöntem: {y}")

    olgular = D.otomatik_esle(args.klasor)
    olgular = olgular[args.atla:]
    if args.en_fazla:
        olgular = olgular[: args.en_fazla]
    print(f"{len(olgular)} olgu, yöntem(ler): {yontemler}")

    yapilan = set()
    if os.path.isfile(args.cikti):
        with open(args.cikti, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f, delimiter=";"):
                if r.get("dice"):
                    yapilan.add((r["olgu"], r["yontem"]))
    else:
        with open(args.cikti, "w", newline="", encoding="utf-8-sig") as f:
            csv.writer(f, delimiter=";").writerow(SUTUN)

    for i, (ad, ct_yolu, kaynak) in enumerate(olgular, 1):
        kalan = [y for y in yontemler if (ad, y) not in yapilan]
        if not kalan:
            continue
        try:
            ct_img = D.oku(ct_yolu)
            ref = D.referans(ct_img, kaynak, [])
            sp = tuple(float(s) for s in ct_img.GetSpacing())
            hu = D.dizi(ct_img).astype(np.int16)
        except Exception as e:  # noqa: BLE001
            print(f"[{i}/{len(olgular)}] {ad} | OKUMA HATASI: {e}")
            continue
        for y in kalan:
            t0 = time.time()
            satir = dict(olgu=ad, yontem=y)
            try:
                if y == "ts":
                    seg = ts_maskesi(ct_yolu, ct_img, ad, args)
                    satir["yontem"] = y = "ts_hizli" if args.hizli else "ts"
                else:
                    seg = esik_maskesi(hu, args.esik, y == "esik_buyuk")
                sure = time.time() - t0
                r, _ = D.olc(seg, ref, sp)
                satir.update({k: f"{v:.4f}" for k, v in r.items()})
                satir["sure_sn"] = f"{sure:.1f}"
                print(f"[{i}/{len(olgular)}] {ad} | {y:10s} | Dice {r['dice']:.4f} | ASSD {r['assd_mm']:.2f} mm | "
                      f"HD95 {r['hd95_mm']:.1f} mm | {sure:.0f} sn")
            except Exception as e:  # noqa: BLE001
                satir["not"] = f"HATA: {e}"
                print(f"[{i}/{len(olgular)}] {ad} | {y} | HATA: {e}")
                if "kurulu değil" in str(e):
                    sys.exit(1)
            with open(args.cikti, "a", newline="", encoding="utf-8-sig") as f:
                csv.DictWriter(f, SUTUN, delimiter=";", extrasaction="ignore").writerow(satir)
    print("Bitti ->", args.cikti)


if __name__ == "__main__":
    main()
