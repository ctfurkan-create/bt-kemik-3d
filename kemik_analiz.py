# -*- coding: utf-8 -*-
"""
kemik_analiz.py  (v1.0)  -  Hatanın kemiğe göre dökümü

Her olguda klasik yöntemin (bt_kemik_3d) ve TotalSegmentator'ın sonucunu
referans maskedeki kemik etiketlerine göre ayrı ayrı ölçer:
    sakrum, sağ kalça kemiği, sol kalça kemiği, lomber omurga,
    kalça kemikleri (ikisi birlikte), pelvik halka (sakrum + kalça kemikleri)

Nasıl: her voksel, kendisine en yakın referans kemiğe atanır. Böylece modeldeki
her parça (örneğin ayrılmamış femur) en yakın kemiğin hesabına yazılır.

Kullanım (dogrulama.py ve karsilastirma.py ile aynı klasörde):
    python kemik_analiz.py --klasor "C:\\...\\dogrulama_veri" --atla 20 --cikti kemik_test.csv

TotalSegmentator maskeleri ts_cikti klasöründen okunur (yeniden hesaplanmaz).
Klasik yöntemin maskeleri klasik_cikti klasörüne kaydedilir.
Yarıda kesilirse aynı komutla kaldığı yerden sürer.
"""
import argparse
import csv
import os
import sys
import time

import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi

import dogrulama as D

B = D.B
PAD = D.PAD
# CTPelvic1K etiketleri: 1 sakrum, 2 sağ kalça kemiği, 3 sol kalça kemiği, 4 lomber omurga
BOLGELER = [("sakrum", (1,)), ("sag_kalca", (2,)), ("sol_kalca", (3,)), ("lomber", (4,)),
            ("kalca_kemikleri", (2, 3)), ("pelvik_halka", (1, 2, 3)), ("tumu", (1, 2, 3, 4))]
SUTUN = ["olgu", "yontem", "bolge", "ref_hacim_cm3", "prog_hacim_cm3", "hacim_farki_yuzde", "dice",
         "duyarlilik", "kesinlik", "assd_mm", "hd95_mm", "ref_model_ort_mm", "model_ref_ort_mm", "not"]


def klasik_maske(ct_img, hu, sp, thr, ayirma):
    """dogrulama.py --secim otomatik ile aynı işlem; hu ile aynı boyutta maske döner."""
    p = B.PRESETS["Pelvis"]
    mask = B.segment(hu, thr, p["closing"], p["opening"], True, p["seal"], None, p["frac"], 0, strong=True)
    if mask.any():
        lab, n = B.split_bones(mask, hu, sp, thr, ayirma)
        nz = ct_img.GetSize()[2]
        alt_bas = (ct_img.TransformIndexToPhysicalPoint((0, 0, 0))[2]
                   < ct_img.TransformIndexToPhysicalPoint((0, 0, nz - 1))[2])
        mask = B.auto_pelvis(lab, n, sp, alt_bas=alt_bas)[lab]
    if mask.shape != hu.shape:                       # segment() kenarlara PAD ekler
        mask = mask[tuple(slice(PAD, s - PAD) for s in mask.shape)]
    return mask


def kaydet(mask, ct_img, yol):
    img = sitk.GetImageFromArray(np.transpose(mask.astype(np.uint8), (2, 1, 0)))
    img.CopyInformation(ct_img)
    sitk.WriteImage(img, yol, True)


def bolge_olc(seg, lab, sp):
    """seg: ikili maske, lab: referans etiket haritası (aynı boyut). Bölge başına ölçüt sözlüğü döner."""
    ref = lab > 0
    idx = np.argwhere(seg | ref)
    lo = np.maximum(idx.min(0) - 8, 0)
    hi = np.minimum(idx.max(0) + 9, seg.shape)
    box = tuple(slice(a, b) for a, b in zip(lo, hi))
    seg, lab, ref = seg[box], lab[box], ref[box]
    ss, sr = D.yuzey(seg), D.yuzey(ref)
    d_ref, ind = ndi.distance_transform_edt(~sr, sampling=sp, return_indices=True)
    d_ref = d_ref.astype(np.float32)
    bolge = np.where(ref, lab, lab[tuple(ind)])       # her voksel -> en yakın referans kemik
    del ind
    d_seg = ndi.distance_transform_edt(~ss, sampling=sp).astype(np.float32) if seg.any() else None
    vox = float(np.prod(sp)) / 1000.0
    out = {}
    for ad, etk in BOLGELER:
        rk = np.isin(lab, etk)
        nr = np.count_nonzero(rk)
        if nr == 0:
            continue
        R = np.isin(bolge, etk)
        sk = seg & R
        ns, tp = np.count_nonzero(sk), np.count_nonzero(sk & rk)
        r = dict(ref_hacim_cm3=nr * vox, prog_hacim_cm3=ns * vox, hacim_farki_yuzde=100.0 * (ns - nr) / nr,
                 dice=2.0 * tp / (ns + nr), duyarlilik=tp / nr, kesinlik=tp / ns if ns else np.nan)
        a = d_ref[ss & R]                              # model yüzeyi -> referans
        b = d_seg[sr & rk] if d_seg is not None else np.array([])   # referans yüzeyi -> model
        if a.size and b.size:
            r.update(assd_mm=float((a.sum() + b.sum()) / (a.size + b.size)),
                     hd95_mm=float(max(np.percentile(a, 95), np.percentile(b, 95))),
                     ref_model_ort_mm=float(b.mean()), model_ref_ort_mm=float(a.mean()))
        out[ad] = r
    return out


def etiket_kontrol(lab, ct_img):
    """Etiket numaralarının beklenen kemiklere karşılık geldiğini kabaca sınar (lomber, sakrumun üstünde mi?)."""
    var = set(np.unique(lab).tolist()) - {0}
    notlar = []
    if not var <= {1, 2, 3, 4}:
        notlar.append(f"beklenmeyen etiket: {sorted(var)}")
    if 1 in var and 4 in var:
        nz = ct_img.GetSize()[2]
        bas_ust = (ct_img.TransformIndexToPhysicalPoint((0, 0, 0))[2]
                   < ct_img.TransformIndexToPhysicalPoint((0, 0, nz - 1))[2])
        z1 = np.argwhere(lab == 1)[:, 2].mean()
        z4 = np.argwhere(lab == 4)[:, 2].mean()
        if (z4 > z1) != bas_ust:
            notlar.append("etiket 4, etiket 1'in altında: etiket sırası beklenenden farklı olabilir")
    return "; ".join(notlar)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--klasor", required=True)
    ap.add_argument("--yontem", default="klasik,ts", help="klasik, ts (virgülle)")
    ap.add_argument("--esik", type=int, default=175)
    ap.add_argument("--ayirma", type=int, default=3)
    ap.add_argument("--atla", type=int, default=0)
    ap.add_argument("--en-fazla", type=int, default=0, dest="en_fazla")
    ap.add_argument("--cikti", default="kemik_analiz.csv")
    ap.add_argument("--ts-klasor", default="ts_cikti", dest="ts_klasor")
    ap.add_argument("--klasik-klasor", default="klasik_cikti", dest="klasik_klasor")
    args = ap.parse_args()
    yontemler = [y.strip() for y in args.yontem.split(",") if y.strip()]
    if not hasattr(B, "auto_pelvis"):
        sys.exit("bt_kemik_3d.py eski sürüm (auto_pelvis yok). 4.0 sürümünü bu klasöre koy.")
    print(f"bt_kemik_3d sürüm {getattr(B, 'SURUM', '?')}")

    olgular = D.otomatik_esle(args.klasor)[args.atla:]
    if args.en_fazla:
        olgular = olgular[: args.en_fazla]
    print(f"{len(olgular)} olgu, yöntem(ler): {yontemler}")
    os.makedirs(args.klasik_klasor, exist_ok=True)

    yapilan = set()
    if os.path.isfile(args.cikti):
        with open(args.cikti, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f, delimiter=";"):
                if r.get("bolge") == "tumu" and r.get("dice"):
                    yapilan.add((r["olgu"], r["yontem"]))
        print(f"{len(yapilan)} sonuç zaten var, atlanacak.")
    else:
        with open(args.cikti, "w", newline="", encoding="utf-8-sig") as f:
            csv.writer(f, delimiter=";").writerow(SUTUN)

    for i, (ad, ct_yolu, kaynak) in enumerate(olgular, 1):
        kalan = [y for y in yontemler if (ad, y) not in yapilan]
        if not kalan:
            continue
        try:
            ct_img = D.oku(ct_yolu)
            sp = tuple(float(s) for s in ct_img.GetSpacing())
            lab = D.dizi(D.maskeyi_esle(D.oku(kaynak[1]), ct_img)).astype(np.int16)
            uyari = etiket_kontrol(lab, ct_img)
        except Exception as e:  # noqa: BLE001
            print(f"[{i}/{len(olgular)}] {ad} | OKUMA HATASI: {e}")
            continue
        for y in kalan:
            t0 = time.time()
            try:
                if y == "klasik":
                    yol = os.path.join(args.klasik_klasor, ad + ".nii.gz")
                    if os.path.isfile(yol):
                        seg = D.dizi(D.maskeyi_esle(D.oku(yol), ct_img)) > 0
                    else:
                        seg = klasik_maske(ct_img, D.dizi(ct_img).astype(np.int16), sp, args.esik, args.ayirma)
                        kaydet(seg, ct_img, yol)
                elif y == "ts":
                    yol = os.path.join(args.ts_klasor, ad + ".nii.gz")
                    if not os.path.isfile(yol):
                        raise RuntimeError(f"TotalSegmentator maskesi yok: {yol} (önce karsilastirma.py --yontem ts)")
                    seg = D.dizi(D.maskeyi_esle(D.oku(yol), ct_img)) > 0
                else:
                    sys.exit(f"Bilinmeyen yöntem: {y}")
                sonuc = bolge_olc(seg, lab, sp)
                with open(args.cikti, "a", newline="", encoding="utf-8-sig") as f:
                    w = csv.DictWriter(f, SUTUN, delimiter=";", extrasaction="ignore")
                    for b, _ in BOLGELER:              # "tumu" en son yazılır: satırı varsa olgu tamamdır
                        if b in sonuc:
                            s = {k: f"{v:.4f}" for k, v in sonuc[b].items()}
                            w.writerow(dict(olgu=ad, yontem=y, bolge=b, **s, **{"not": uyari}))
                t, h = sonuc.get("tumu", {}), sonuc.get("pelvik_halka", {})
                print(f"[{i}/{len(olgular)}] {ad} | {y:6s} | tümü Dice {t.get('dice', float('nan')):.4f} | "
                      f"pelvik halka ASSD {h.get('assd_mm', float('nan')):.2f} mm, HD95 {h.get('hd95_mm', float('nan')):.1f} mm | "
                      f"{time.time() - t0:.0f} sn" + (f" | UYARI: {uyari}" if uyari else ""))
            except Exception as e:  # noqa: BLE001
                print(f"[{i}/{len(olgular)}] {ad} | {y} | HATA: {e}")
    print("Bitti ->", os.path.abspath(args.cikti))


if __name__ == "__main__":
    main()
