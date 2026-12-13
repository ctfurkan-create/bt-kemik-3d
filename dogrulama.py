#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bt_kemik_3d.py için toplu doğrulama betiği  |  sürüm 1.4

Uzmanlarca işaretlenmiş (referans maskeli) açık BT veri setlerinde programın kemik ayırmasını
pencere açmadan çalıştırır ve her BT için doğruluk ölçütlerini tek bir tabloya yazar.

Bu dosya bt_kemik_3d.py ile AYNI klasörde durmalıdır.

EN KOLAY KULLANIM
  Komutu hiçbir şey eklemeden çalıştır:
       python dogrulama.py
  Açılan pencerede indirdiğin arşiv dosyalarını (.tar.gz / .zip; BT arşivi ve maske arşivi
  birlikte) seç. Betik arşivleri kendisi açar, içindeki BT ve maske dosyalarını bulup
  eşleştirir ve çalışır. Aynısı komutla:
       python dogrulama.py --arsiv BT.tar.gz MASKE.tar.gz
  Arşivler zaten açılmışsa klasörü ver:
       python dogrulama.py --klasor ACILMIS_KLASOR

AYRINTILI KULLANIM
  1) BT ve maske ayrı klasörlerde, dosya adları eşleşiyor (ör. CTPelvic1K):
       python dogrulama.py --bt BT_KLASORU --maske MASKE_KLASORU --cikti sonuc.csv --secim parca
     Dosya adındaki ekler farklıysa:  --bt-ek _data.nii.gz  --maske-ek _mask_4label.nii.gz
     Yalnızca bazı etiketler referans olacaksa:  --etiketler 1,2,3

  2) Her hasta ayrı klasörde, yapılar ayrı dosyalarda (ör. TotalSegmentator):
       python dogrulama.py --ts KOK_KLASOR --yapilar hip_left,hip_right,sacrum --cikti sonuc.csv --secim parca

  Önce az sayıda BT ile dene:  --en-fazla 5
  Ayar grubunu (ilk 20) atlayıp kalanları çalıştır:  --atla 20
  Eşik duyarlılığı için:       --esikler 150,200,250

SEÇİM (--secim)
  hepsi : program kutudaki TÜM kemiği çıkarır; referans da tüm kemikleri içeriyorsa bunu kullan.
  otomatik (varsayılan, sürüm 1.4): tüm hacim işlenir; 'Parçalara ayır' sonrasında programın
          'Pelvisi otomatik seç' kuralı (auto_pelvis) uygulanır. Referans yalnızca ölçümde kullanılır.
  parca : (eski) programın 'Parçalara ayır' adımı çalıştırılır ve hacminin yarısından fazlası referansla
          örtüşen parçalar tutulur. Bu, kullanıcının femuru/omurları tıklayıp silmesini taklit
          eder (yöntem bölümünde belirtilmelidir).

ÖLÇÜTLER (hepsi kırpma kutusu içinde)
  dice, jaccard, duyarlilik, kesinlik, hacim_farki_yuzde
  assd_mm : ortalama simetrik yüzey mesafesi      hd95_mm : %95 Hausdorff mesafesi
  mesh_ort_mm / mesh_p95_mm : basılacak son modelin (yumuşatılmış mesh) noktalarının referans
                              yüzeye uzaklığı
  kapali : model baskıya uygun (deliksiz) mi      sure_sn : BT başına işlem süresi
"""
import argparse
import csv
import glob
import os
import sys
import time

import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bt_kemik_3d as B  # noqa: E402

PAD = B.PAD
ALANLAR = ["olgu", "esik_HU", "secim", "voksel_mm", "boyut", "ref_hacim_cm3", "prog_hacim_cm3",
           "hacim_farki_yuzde", "dice", "jaccard", "duyarlilik", "kesinlik", "assd_mm", "hd95_mm",
           "hd_maks_mm", "mesh_ort_mm", "mesh_p95_mm", "ucgen", "kapali", "parca_sayisi",
           "sure_sn", "not"]


def oku(path):
    """Görüntüyü hasta eksenlerine (LPS) çevirip (x, y, z) dizi olarak döndürür."""
    img = B.sitk_oku(path)
    if img.GetDimension() == 4:
        img = img[:, :, :, 0]
    return sitk.DICOMOrient(img, "LPS")


def dizi(img):
    return np.ascontiguousarray(sitk.GetArrayFromImage(img).transpose(2, 1, 0))


def maskeyi_esle(mask_img, ct_img):
    """Maske BT ile aynı ızgarada değilse en yakın komşu ile yeniden örnekler."""
    if (mask_img.GetSize() == ct_img.GetSize()
            and np.allclose(mask_img.GetSpacing(), ct_img.GetSpacing(), atol=1e-3)):
        return mask_img
    return sitk.Resample(mask_img, ct_img, sitk.Transform(), sitk.sitkNearestNeighbor, 0)


def yuzey(mask):
    return mask & ~ndi.binary_erosion(mask)


def olc(seg, ref, sp):
    """İki ikili maske arasındaki örtüşme ve yüzey mesafesi ölçütleri."""
    vox = float(np.prod(sp)) / 1000.0
    tp = np.count_nonzero(seg & ref)
    ns, nr = np.count_nonzero(seg), np.count_nonzero(ref)
    r = dict(ref_hacim_cm3=nr * vox, prog_hacim_cm3=ns * vox,
             hacim_farki_yuzde=100.0 * (ns - nr) / nr if nr else np.nan,
             dice=2.0 * tp / (ns + nr) if ns + nr else np.nan,
             jaccard=tp / (ns + nr - tp) if ns + nr - tp else np.nan,
             duyarlilik=tp / nr if nr else np.nan, kesinlik=tp / ns if ns else np.nan)
    if ns == 0 or nr == 0:
        r.update(assd_mm=np.nan, hd95_mm=np.nan, hd_maks_mm=np.nan)
        return r, None
    ss, sr = yuzey(seg), yuzey(ref)
    d_ref = ndi.distance_transform_edt(~sr, sampling=sp).astype(np.float32)   # referans yüzeye uzaklık
    d_seg = ndi.distance_transform_edt(~ss, sampling=sp).astype(np.float32)
    a, b = d_ref[ss], d_seg[sr]
    r.update(assd_mm=float((a.sum() + b.sum()) / (a.size + b.size)),
             hd95_mm=float(max(np.percentile(a, 95), np.percentile(b, 95))),
             hd_maks_mm=float(max(a.max(), b.max())))
    return r, d_ref


def bir_olgu(ad, ct_img, ref, args, thr):
    """Tek BT: kırp -> programla kemiği çıkar -> (gerekirse parça seç) -> ölç."""
    hu_all = dizi(ct_img).astype(np.int16)
    sp = tuple(float(s) for s in ct_img.GetSpacing())
    notlar = []
    if hu_all.min() > -500:
        notlar.append("HU ölçeği şüpheli (en küçük değer > -500)")
    if not ref.any():
        raise ValueError("referans maske boş")
    p = B.PRESETS[args.bolge]
    if args.secim == "otomatik":
        # referanstan bağımsız: tüm hacim işlenir, kutu referansa göre seçilmez
        idx = np.array([[0, 0, 0], np.array(ref.shape) - 1])
    else:
        # kırpma kutusu: referansın sınırları + pay (kullanıcının kırmızı kutusunu taklit eder)
        idx = np.argwhere(ref)
    pay = np.ceil(args.pay / np.array(sp)).astype(int)
    lo = np.maximum(idx.min(0) - pay, 0)
    hi = np.minimum(idx.max(0) + 1 + pay, ref.shape)
    box = tuple(slice(a, b) for a, b in zip(lo, hi))
    hu, refc = hu_all[box], np.pad(ref[box], PAD)

    t0 = time.time()
    kapama = p["closing"] if args.kapama < 0 else args.kapama
    mask = B.segment(hu, thr, kapama, p["opening"], True, p["seal"], None, p["frac"], 0,
                     strong=(args.doldurma == "guclu"))
    nparca = ""
    if args.secim == "otomatik" and mask.any():
        lab, n = B.split_bones(mask, hu, sp, thr, args.ayirma)
        nz = ct_img.GetSize()[2]
        alt_bas = (ct_img.TransformIndexToPhysicalPoint((0, 0, 0))[2]
                   < ct_img.TransformIndexToPhysicalPoint((0, 0, nz - 1))[2])   # LPS: +z baş
        tut = B.auto_pelvis(lab, n, sp, alt_bas=alt_bas)
        mask = tut[lab]
        nparca = f"{int(tut.sum())}/{n}"
    elif args.secim == "parca" and mask.any():
        lab, n = B.split_bones(mask, hu, sp, thr, args.ayirma)
        toplam = np.bincount(lab.ravel(), minlength=n + 1).astype(float)
        ortak = np.bincount(lab[refc], minlength=n + 1).astype(float)
        tut = ortak / np.maximum(toplam, 1) > 0.5
        tut[0] = False
        mask = tut[lab]
        nparca = f"{int(tut.sum())}/{n}"
    mesh = B.mask_to_mesh(mask, sp, lo, p["sigma"], p["smooth"], p["decim"]) if mask.any() else None
    sure = time.time() - t0

    r, d_ref = olc(mask, refc, sp)
    r.update(olgu=ad, esik_HU=thr, secim=f"{args.secim}|{args.doldurma}|k{kapama}|a{args.ayirma}", voksel_mm="x".join(f"{s:.2f}" for s in sp),
             boyut="x".join(map(str, hu_all.shape)), parca_sayisi=nparca, sure_sn=round(sure, 1),
             mesh_ort_mm=np.nan, mesh_p95_mm=np.nan, ucgen="", kapali="")
    if mesh is not None and d_ref is not None:
        st = B.mesh_stats(mesh)
        v = mesh.points / np.array(sp) - (lo - PAD)          # mm -> kırpılmış dizi indisi
        d = ndi.map_coordinates(d_ref, v.T, order=1, mode="nearest")
        r.update(mesh_ort_mm=float(d.mean()), mesh_p95_mm=float(np.percentile(d, 95)),
                 ucgen=st["ucgen"], kapali="evet" if st["kapali"] else "hayir")
    r["not"] = "; ".join(notlar)
    return r


GORUNTU_EK = (".nii.gz", ".nii", ".nrrd", ".mha", ".mhd")
MASKE_IZ = r"(mask|label|seg|annot|_gt)"
EK_TEMIZ = r"(_mask(_?\d*label)?|_anonymized|_data|_seg(mentation)?|_labels?|_gt|_image|_img|_ct)$"


def arsiv_ac(yollar):
    """Arşivleri (.tar.gz, .tgz, .tar, .zip) yanlarındaki 'dogrulama_veri' klasörüne açar.
    Yalnızca görüntü dosyaları çıkarılır; daha önce açılmış arşiv yeniden açılmaz."""
    import tarfile
    import zipfile
    hedef = os.path.join(os.path.dirname(os.path.abspath(yollar[0])), "dogrulama_veri")
    for yol in yollar:
        ad = os.path.basename(yol)
        alt = os.path.join(hedef, ad.split(".")[0])
        isaret = os.path.join(alt, ".tamam")
        if os.path.isfile(isaret):
            print(f"{ad}: daha önce açılmış, atlanıyor.")
            continue
        os.makedirs(alt, exist_ok=True)
        print(f"{ad} açılıyor (büyük dosyada birkaç dakika sürebilir)...")
        kok = os.path.realpath(alt)
        n = 0

        def guvenli(isim):
            tam = os.path.realpath(os.path.join(alt, isim))
            return tam.startswith(kok + os.sep) and isim.lower().endswith(GORUNTU_EK + (".raw", ".zraw"))

        if zipfile.is_zipfile(yol):
            with zipfile.ZipFile(yol) as z:
                for m in z.infolist():
                    if not m.is_dir() and guvenli(m.filename):
                        z.extract(m, alt)
                        n += 1
        elif tarfile.is_tarfile(yol):
            with tarfile.open(yol) as t:
                for m in t:
                    if m.isfile() and guvenli(m.name):
                        try:
                            t.extract(m, alt, filter="data")
                        except TypeError:          # eski Python sürümleri
                            t.extract(m, alt)
                        n += 1
        else:
            print(f"  UYARI: {ad} tanınan bir arşiv değil (.tar.gz / .zip bekleniyor), atlandı.")
            continue
        print(f"  {n} görüntü dosyası çıkarıldı.")
        if n:
            open(isaret, "w").close()
        else:
            print("  UYARI: içinde .nii / .nii.gz / .nrrd / .mha dosyası bulunamadı.")
    return hedef


def otomatik_esle(klasor):
    """Klasördeki (alt klasörler dahil) BT ve maske dosyalarını adlarından bulup eşleştirir."""
    import re
    bt, maske = {}, {}
    for kok, _, dosyalar in os.walk(klasor):
        for d in dosyalar:
            kucuk = d.lower()
            ek = next((e for e in GORUNTU_EK if kucuk.endswith(e)), None)
            if ek is None:
                continue
            govde = d[: -len(ek)]
            yol = os.path.join(kok, d)
            m = bool(re.search(MASKE_IZ, govde.lower())) or bool(re.search(MASKE_IZ, os.path.relpath(kok, klasor).lower()))
            anahtar, once = govde, None
            while anahtar != once:                 # sondaki _data, _mask_4label gibi ekleri at
                once, anahtar = anahtar, re.sub(EK_TEMIZ, "", anahtar, flags=re.I)
            (maske if m else bt).setdefault(anahtar, yol)
    ortak = sorted(set(bt) & set(maske))
    if not ortak and bt and maske:                 # adlar tutmadıysa içlerindeki sayılara göre dene
        def sayi(a):
            return "_".join(re.findall(r"\d+", a))
        bs = {sayi(k): v for k, v in bt.items() if sayi(k)}
        ms = {sayi(k): v for k, v in maske.items() if sayi(k)}
        bt, maske = bs, ms
        ortak = sorted(set(bs) & set(ms))
    print(f"Bulunan: {len(bt)} BT, {len(maske)} maske; eşleşen çift: {len(ortak)}")
    for a in ortak[:3]:
        print(f"   {os.path.basename(bt[a])}  <->  {os.path.basename(maske[a])}")
    if not ortak:
        ornek = [os.path.basename(v) for v in list(bt.values())[:3] + list(maske.values())[:3]]
        print("Eşleşme kurulamadı. Örnek dosya adları:", ornek or "(hiç görüntü dosyası yok)")
    return [(a, bt[a], ("tek", maske[a])) for a in ortak]


def dosya_sec():
    """Hiç parametre verilmediğinde: arşivleri pencereden seçtirir."""
    try:
        import tkinter as tk
        from tkinter import filedialog
        kok = tk.Tk()
        kok.withdraw()
        kok.attributes("-topmost", True)
        yollar = filedialog.askopenfilenames(
            title="İndirdiğin arşivleri seç (BT ve maske arşivi birlikte; Ctrl ile çoklu seçim)",
            filetypes=[("Arşiv", "*.tar.gz *.tgz *.tar *.zip"), ("Tümü", "*.*")])
        kok.destroy()
        return list(yollar)
    except Exception as e:
        print("Dosya seçme penceresi açılamadı:", e)
        return []


def olgulari_bul(args):
    """(ad, bt_yolu, referans_yükleyici) üçlüleri üretir."""
    out = []
    if args.klasor:
        return otomatik_esle(args.klasor)
    if args.ts:
        yapilar = [y.strip() for y in args.yapilar.split(",") if y.strip()]
        for d in sorted(glob.glob(os.path.join(args.ts, "*"))):
            ct = os.path.join(d, args.ts_bt)
            if not os.path.isfile(ct):
                continue
            yol = [os.path.join(d, args.ts_klasor, y + ".nii.gz") for y in yapilar]
            if not all(os.path.isfile(y) for y in yol):
                continue
            out.append((os.path.basename(d), ct, ("ts", yol)))
    else:
        maskeler = {os.path.basename(m)[: -len(args.maske_ek)]: m
                    for m in glob.glob(os.path.join(args.maske, "**", "*" + args.maske_ek), recursive=True)}
        for ct in sorted(glob.glob(os.path.join(args.bt, "**", "*" + args.bt_ek), recursive=True)):
            ad = os.path.basename(ct)[: -len(args.bt_ek)]
            if ad in maskeler:
                out.append((ad, ct, ("tek", maskeler[ad])))
    return out


def referans(ct_img, kaynak, etiketler):
    tur, yol = kaynak
    if tur == "ts":
        ref = None
        for y in yol:
            m = dizi(maskeyi_esle(oku(y), ct_img)) > 0
            ref = m if ref is None else ref | m
        return ref
    lab = dizi(maskeyi_esle(oku(yol), ct_img))
    return np.isin(lab, etiketler) if etiketler else lab > 0


def ozet(rows, path):
    """Eşik ve seçim bazında ortalama ± SS ve ortanca [ÇAA] tablosu."""
    olcut = ["dice", "jaccard", "duyarlilik", "kesinlik", "hacim_farki_yuzde", "assd_mm", "hd95_mm",
             "mesh_ort_mm", "mesh_p95_mm", "sure_sn"]
    gruplar = {}
    for r in rows:
        gruplar.setdefault((r["esik_HU"], r["secim"]), []).append(r)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["esik_HU", "secim", "n", "olcut", "ortalama", "ss", "ortanca", "q1", "q3", "en_kucuk", "en_buyuk"])
        for (thr, sec), rs in sorted(gruplar.items(), key=lambda kv: str(kv[0])):
            print(f"\n=== eşik {thr} HU | seçim: {sec} | n = {len(rs)}")
            for o in olcut:
                x = np.array([float(r[o]) for r in rs if str(r[o]) not in ("", "nan")], float)
                if x.size == 0:
                    continue
                q1, med, q3 = np.percentile(x, [25, 50, 75])
                w.writerow([thr, sec, x.size, o] + [f"{v:.4f}" for v in (x.mean(), x.std(ddof=1) if x.size > 1 else 0,
                                                                         med, q1, q3, x.min(), x.max())])
                print(f"  {o:18s} {x.mean():8.3f} ± {x.std(ddof=1) if x.size > 1 else 0:6.3f}   "
                      f"ortanca {med:7.3f} [{q1:.3f}-{q3:.3f}]")
            kap = [r["kapali"] for r in rs if r["kapali"]]
            if kap:
                print(f"  baskıya uygun (kapalı) model: {kap.count('evet')}/{len(kap)}")
                w.writerow([thr, sec, len(kap), "kapali_oran", f"{kap.count('evet') / len(kap):.4f}"])


def main():
    ap = argparse.ArgumentParser(description="bt_kemik_3d toplu doğrulama")
    ap.add_argument("--arsiv", nargs="+", help="indirilen arşiv dosyaları (.tar.gz / .zip); kendisi açar ve eşleştirir")
    ap.add_argument("--klasor", help="açılmış veri klasörü; BT ve maskeleri kendisi bulup eşleştirir")
    ap.add_argument("--bt", help="BT dosyalarının klasörü (alt klasörler dahil)")
    ap.add_argument("--maske", help="referans maske klasörü")
    ap.add_argument("--bt-ek", default=".nii.gz", help="BT dosya adı eki (vars. .nii.gz)")
    ap.add_argument("--maske-ek", default=".nii.gz", help="maske dosya adı eki (vars. .nii.gz)")
    ap.add_argument("--etiketler", default="", help="referans sayılacak etiket numaraları, ör. 1,2,3 (boş = hepsi)")
    ap.add_argument("--ts", help="hasta-başına-klasör düzeni için kök klasör (TotalSegmentator)")
    ap.add_argument("--ts-bt", default="ct.nii.gz")
    ap.add_argument("--ts-klasor", default="segmentations")
    ap.add_argument("--yapilar", default="hip_left,hip_right,sacrum")
    ap.add_argument("--bolge", default="Pelvis", choices=list(B.PRESETS))
    ap.add_argument("--esikler", default="", help="virgülle HU eşikleri (boş = bölgenin varsayılanı)")
    ap.add_argument("--secim", default="otomatik", choices=["hepsi", "parca", "otomatik"])
    ap.add_argument("--doldurma", default="guclu", choices=["klasik", "guclu"],
                    help="iç doldurma yöntemi (guclu = 3 yönlü; klasik = eski yöntem)")
    ap.add_argument("--kapama", type=int, default=-1, help="kapama (voksel); -1 = bölgenin varsayılanı")
    ap.add_argument("--ayirma", type=int, default=3, help="parçalara ayırma gücü (1-5)")
    ap.add_argument("--pay", type=float, default=10.0, help="kırpma kutusu payı (mm)")
    ap.add_argument("--en-fazla", type=int, default=0, help="yalnızca ilk N olgu (deneme için)")
    ap.add_argument("--atla", type=int, default=0,
                    help="ilk N olguyu atla (ayar grubunu test grubundan ayırmak için, ör. --atla 20)")
    ap.add_argument("--cikti", default="dogrulama_sonuc.csv")
    args = ap.parse_args()
    etkilesimli = len(sys.argv) == 1
    if etkilesimli:                                # çift tık / parametresiz: pencereden seç
        print("Arşiv seçme penceresi açılıyor (görünmüyorsa görev çubuğuna bak)...")
        args.arsiv = dosya_sec()
        if not args.arsiv:
            sys.exit("Dosya seçilmedi.")
        yanit = input("Kaç BT işlensin? (Enter = 5 BT ile deneme, 0 = hepsi): ").strip()
        args.en_fazla = int(yanit) if yanit.isdigit() else 5
    if args.arsiv:
        eksik = [a for a in args.arsiv if not os.path.isfile(a)]
        if eksik:
            sys.exit(f"Dosya bulunamadı: {eksik}")
        args.klasor = arsiv_ac(args.arsiv)
        if args.cikti == "dogrulama_sonuc.csv":    # sonuç arşivlerin yanına yazılsın
            ad = "dogrulama_deneme.csv" if args.en_fazla else "dogrulama_sonuc.csv"
            args.cikti = os.path.join(os.path.dirname(args.klasor), ad)
    if not args.ts and not args.klasor and not (args.bt and args.maske):
        ap.error("--arsiv, --klasor, --ts ya da (--bt ve --maske) vermelisin")

    etiketler = [int(e) for e in args.etiketler.split(",") if e.strip()]
    esikler = [int(e) for e in args.esikler.split(",") if e.strip()] or [B.PRESETS[args.bolge]["thr"]]
    olgular = olgulari_bul(args)
    if args.atla:
        olgular = olgular[args.atla:]
    if args.en_fazla:
        olgular = olgular[: args.en_fazla]
    print(f"{len(olgular)} olgu bulundu. Eşik(ler): {esikler} HU, bölge ayarı: {args.bolge}, seçim: {args.secim}")
    if not olgular:
        sys.exit("Eşleşen BT-maske çifti yok. Klasörleri ve --bt-ek / --maske-ek değerlerini kontrol et.")

    # yarıda kalırsa kaldığı yerden sürer
    kap = B.PRESETS[args.bolge]["closing"] if args.kapama < 0 else args.kapama
    etiket = f"{args.secim}|{args.doldurma}|k{kap}|a{args.ayirma}"
    rows, yapilan = [], set()
    if os.path.isfile(args.cikti):
        with open(args.cikti, encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f, delimiter=";"))
        yapilan = {(r["olgu"], str(r["esik_HU"]), r["secim"]) for r in rows}
        print(f"{len(yapilan)} sonuç zaten var, atlanacak.")
    yeni = not os.path.isfile(args.cikti)
    with open(args.cikti, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=ALANLAR, delimiter=";")
        if yeni:
            w.writeheader()
        for i, (ad, ct, kaynak) in enumerate(olgular, 1):
            bekleyen = [t for t in esikler if (ad, str(t), etiket) not in yapilan]
            if not bekleyen:
                continue
            try:
                ct_img = oku(ct)
                ref = referans(ct_img, kaynak, etiketler)
                for thr in bekleyen:
                    r = bir_olgu(ad, ct_img, ref, args, thr)
                    r = {k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()}
                    w.writerow(r)
                    f.flush()
                    rows.append(r)
                    print(f"[{i}/{len(olgular)}] {ad} | {thr} HU | Dice {r['dice']} | ASSD {r['assd_mm']} mm | "
                          f"HD95 {r['hd95_mm']} mm | {r['sure_sn']} sn")
            except Exception as e:
                print(f"[{i}/{len(olgular)}] {ad} | HATA: {e}")
                w.writerow(dict(olgu=ad, secim=etiket, **{"not": f"HATA: {e}"}))
                f.flush()
    iyi = [r for r in rows if r.get("dice") not in (None, "", "nan")]
    if iyi:
        ozet(iyi, os.path.splitext(args.cikti)[0] + "_ozet.csv")
        print(f"\nAyrıntı: {os.path.abspath(args.cikti)}\nÖzet:    {os.path.abspath(os.path.splitext(args.cikti)[0])}_ozet.csv")
    if etkilesimli:
        input("\nBitti. Kapatmak için Enter'a bas.")


if __name__ == "__main__":
    main()
