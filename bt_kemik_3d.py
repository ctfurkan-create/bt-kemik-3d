#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BT (DICOM) -> 3D baskıya hazır kemik modeli  |  sürüm 4.0

Ne yapar:
  - DICOM klasörü veya NIfTI/NRRD/MHA yükler, bölge seçilir (pelvis, omurga, kalça, diz ...)
  - Kemiği HU eşiğiyle çıkarır, temizler, 3B gösterir, silgiyle elle düzeltilir
  - Baskı profili: sert katı model / vida testi (A: tek filament, B: boş kabuk + PU köpük,
    C: korteks + medulla ayrı STL)
  - Sanal vida: giriş + hedef noktası seçilir, vida kemik dışına çıkıyor mu, kortekse en
    yakın mesafe, açılar; CSV olarak kaydedilir; istenirse kılavuz kanal modele açılır
  - STL / OBJ / PLY dışa aktarım, tablaya sığacak şekilde bölme, slicer ayarları (.txt) ve
    yöntem bölümü için parametre kaydı (.json)

Kurulum:
    pip install PyQt5 pyvista pyvistaqt SimpleITK numpy scipy scikit-image
Çalıştır:
    python bt_kemik_3d.py

UYARI: Eğitim ve araştırma amaçlıdır. Klinik karar veya ameliyat planı için doğrulanmış
bir tıbbi cihaz yazılımı değildir.
"""
import csv
import datetime
import json
import os
import sys

import numpy as np
import SimpleITK as sitk
import pyvista as pv
from scipy import ndimage as ndi
from skimage import measure

SURUM = "4.0"
PAD = 6  # maskenin çevresine eklenen boş voksel (kesit yüzeyleri kapalı çıksın diye)

# --------------------------------------------------------------------------- bölgeler
# thr: kemik eşiği (HU) | closing/opening: voksel | seal: delik kapatarak doldurma (voksel)
# frac: en büyük parçanın %'sinden küçükleri at | sigma: maske yumuşatma (mm)
# smooth: Taubin iterasyon | decim: üçgen azaltma (%) | cort: önerilen korteks kalınlığı (mm)
PRESETS = {
    "Pelvis": dict(
        # thr=175: açık veri doğrulamasında (CTPelvic1K, ayar grubu n=20) seçilen eşik
        thr=175, closing=2, opening=0, seal=3, frac=5, sigma=0.8, smooth=20, decim=50, cort=2.0,
        hint="Z alt sınırını küçük trokanter hizasına, üst sınırını iliak kanatların hemen "
             "üstüne getir. Femur başı asetabuluma yapışıksa silgiyle eklem aralığını aç."),
    "Sakrum / sakroiliak": dict(
        thr=180, closing=1, opening=0, seal=3, frac=5, sigma=0.6, smooth=15, decim=40, cort=1.5,
        hint="X ve Y sınırlarıyla sakrum ve iki SI eklemi kutuya al. İliosakral vida "
             "çalışması için L5 alt ucu ve S3 kutuda kalsın."),
    "Omurga: lomber": dict(
        thr=170, closing=1, opening=0, seal=3, frac=2, sigma=0.5, smooth=10, decim=30, cort=1.2,
        hint="Z sınırlarıyla seviyeleri seç, kesimi disk aralığından yap. Pedikül ince "
             "olduğu için eşik düşük, yumuşatma az tutuldu."),
    "Omurga: torakal": dict(
        thr=170, closing=1, opening=0, seal=2, frac=2, sigma=0.5, smooth=10, decim=30, cort=1.0,
        hint="Kaburgaları X/Y sınırlarıyla veya silgiyle at. Kesit kalınlığı 1 mm'den "
             "büyükse pediküller basamaklı çıkar."),
    "Omurga: servikal": dict(
        thr=160, closing=1, opening=0, seal=2, frac=1, sigma=0.4, smooth=8, decim=20, cort=1.0,
        hint="Yapılar küçük: ince kesit (≤0,6 mm) gerekir. Baskıda ölçeği %150-200 "
             "yapmak detayı kurtarır."),
    "Kalça / proksimal femur": dict(
        thr=220, closing=1, opening=0, seal=3, frac=5, sigma=0.7, smooth=15, decim=40, cort=2.5,
        hint="Tek taraf için X sınırını orta hatta getir. Femur ile asetabulumu ayırmak "
             "için silgiyle eklem aralığını aç, sonra 'bağlı parçayı sil' kullan."),
    "Diz": dict(
        thr=220, closing=1, opening=0, seal=3, frac=3, sigma=0.7, smooth=15, decim=40, cort=2.0,
        hint="Femur, tibia, patella ve fibula ayrı parçalar olarak çıkar; istemediğini "
             "'bağlı parçayı sil' ile at."),
    "Omuz / skapula": dict(
        thr=180, closing=1, opening=0, seal=2, frac=3, sigma=0.5, smooth=10, decim=30, cort=1.2,
        hint="Skapula gövdesi çok incedir (1-2 mm). Delik çıkarsa eşiği 150'ye indir, "
             "kapamayı 2 yap."),
    "Ayak / ayak bileği": dict(
        thr=200, closing=1, opening=0, seal=2, frac=1, sigma=0.5, smooth=10, decim=30, cort=1.2,
        hint="Çok sayıda küçük kemik var: 'küçük parçaları at' düşük tutuldu."),
    "El / el bileği": dict(
        thr=200, closing=1, opening=0, seal=2, frac=1, sigma=0.4, smooth=8, decim=20, cort=1.0,
        hint="Küçük kemikler: ince kesit ve baskıda büyütme (%150+) önerilir."),
    "Serbest": dict(
        thr=250, closing=1, opening=0, seal=2, frac=1, sigma=0.7, smooth=15, decim=40, cort=1.5,
        hint="İstediğin kemiği kesim kutusuyla seç."),
}

# --------------------------------------------------------------------------- baskı profilleri
PROFILES = {
    "Sert katı model": dict(
        outputs=("kati",),
        text="""SERT KATI MODEL (görsel / el modeli)
Dosya: *_kati.stl
Filament: PLA+ (bej/krem)     Nozzle 0,4 mm, 210 °C     Tabla 60 °C
Katman: 0,20 mm               Duvar: 4-5                Üst/alt katman: 5
Dolgu: %40 gyroid (tam katı için %100; pelvis 1 kg'ı geçer)
Destek: ağaç (tree), brim açık. Pelvis sırtüstü yatık basılır."""),
    "Vida testi A: tek filament (slicer ile)": dict(
        outputs=("kati",),
        text="""VİDA TESTİ A: tek filament, korteks/medulla slicer ayarıyla
Dosya: *_kati.stl
Filament: PLA+ (bej/krem)     Nozzle 0,4 mm, 210-215 °C  Tabla 60 °C
Katman: 0,12-0,16 mm          Duvar: 3 (~1,2 mm = korteks)  Üst/alt katman: 3-4
Dolgu: %5-10 gyroid (medulla)
Not: İç neredeyse boştur, vida içeride tutunmaz; yol ve açı pratiği içindir.
Duvar sayısı x 0,4 mm = baskıdaki korteks kalınlığıdır (BT'deki gerçek kalınlık değil)."""),
    "Vida testi B: boş kabuk + PU köpük": dict(
        outputs=("korteks",),
        text="""VİDA TESTİ B: korteks kabuğu basılır, içine sert poliüretan köpük dökülür
Dosya: *_korteks.stl (içi boş kabuk; duvar kalınlığı = programdaki korteks kalınlığı)
Filament: PLA+ (bej/krem)     Nozzle 0,4 mm, 210-215 °C  Tabla 60 °C
Katman: 0,16 mm               Dolgu: %100 (kabuk zaten ince; boşluk modelin kendisinde)
Destek: ağaç, sadece dıştan ("support on build plate only"); iç boşluğa destek koyma.
Köpük: baskıdan sonra üstte 8 mm doldurma deliği + karşı uçta 3 mm hava deliği aç.
2 bileşenli sert PU döküm köpüğünü boşluğun yarısına kadar dök (genleşir, kabuğu
çatlatabilir). Eldiven ve havalandırma şart."""),
    "Vida testi C: korteks + medulla ayrı (iki malzeme)": dict(
        outputs=("korteks", "medulla"),
        text="""VİDA TESTİ C: iki malzemeli baskı
Dosyalar: *_korteks.stl ve *_medulla.stl (aynı koordinatta; slicer'a birlikte yükle,
"tek nesnenin parçaları olarak yükle" sorusuna EVET de)
Korteks: PLA+, %100 dolgu     Medulla: TPU 95A veya PLA %10-15 gyroid
Katman: 0,16 mm               Nozzle 0,4 mm
Tek nozzle'lı yazıcıda (Ender 3 V3): medulla dosyasını "modifier" olarak yükle ve o
bölgeye %10 dolgu, 0 duvar ver; böylece tek filamentle korteks sert, medulla seyrek olur."""),
}

GENEL_NOT = """
GENEL
- Vida: 3,5 mm, kendinden kılavuzlu; 2 mm kılavuz delik, düşük devir (PLA ısınınca erir).
- Vidayı mümkünse katman düzlemine paralel yolla; Z yönünde giren vida katmanları ayırabilir.
- FDM baskı kemiğin mekanik özelliklerini taşımaz (kortikal kemik ~15-20 GPa, PLA ~3,5 GPa).
  Bu model eğitim ve yol/açı çalışması içindir; biyomekanik test veya klinik karar için değildir.
"""


# =========================================================================== çekirdek işlevler
def fill_strong(mask):
    """Üç yönlü doldurma: bir boşluk vokseli, üç dik kesit düzleminden (aksiyel, koronal, sagital)
    en az ikisinde kemikle çevriliyse dolu sayılır. Korteksinde delik olan veya süngerimsi
    (osteoporotik) kemiğin içini doldurur; kanal ve foramen gibi tek yönde halka olan
    açıklıklar (spinal kanal, sakral foramenler, obturator foramen, pelvis girimi) açık kalır."""
    oy = np.zeros(mask.shape, np.uint8)
    for eksen in range(3):
        st = ndi.generate_binary_structure(3, 1)
        idx = [slice(None)] * 3
        idx[eksen] = [0, 2]
        st[tuple(idx)] = False                     # o eksen boyunca komşuluk yok = kesit kesit doldur
        oy += ndi.binary_fill_holes(mask, st) & ~mask
    return mask | (oy >= 2)


def segment(hu, thr, closing=0, opening=0, fill=True, seal=0, erase=None, frac=0, topn=0,
            progress=lambda s: None, strong=True):
    """HU hacminden (kırpılmış, x-y-z) kemik maskesi üretir. Dönen maske PAD kadar doldurulmuştur."""
    mask = np.pad(hu >= thr, PAD)
    st = ndi.generate_binary_structure(3, 1)
    if closing:
        progress("Kapama...")
        mask = ndi.binary_closing(mask, st, iterations=int(closing))
    if opening:
        progress("Açma...")
        mask = ndi.binary_opening(mask, st, iterations=int(opening))
    if fill:
        progress("İç boşluklar dolduruluyor...")
        if seal:
            # korteksteki küçük delikleri geçici olarak kapatıp içi doldurur; dış yüzeyi değiştirmez
            # küp biçimli yapı elemanı: genişliği 2*seal+1 vokselden küçük delikler kapanır
            tmp = ndi.binary_closing(mask, ndi.generate_binary_structure(3, 3),
                                     iterations=min(int(seal), PAD - 1))
            mask |= ndi.binary_fill_holes(tmp) & ~tmp
            del tmp
        mask = ndi.binary_fill_holes(mask)
        if strong:
            progress("Güçlü doldurma (3 yönlü)...")
            mask = ndi.binary_fill_holes(fill_strong(mask))
    if erase is not None:
        mask &= ~np.pad(erase, PAD)
    progress("Parçalar ayrılıyor...")
    lab, n = ndi.label(mask)
    if n == 0:
        return mask
    sizes = np.bincount(lab.ravel())[1:]
    keep = np.where(sizes >= sizes.max() * frac / 100.0)[0]
    if topn:
        keep = keep[np.argsort(sizes[keep])[::-1][: int(topn)]]
    lut = np.zeros(n + 1, bool)
    lut[keep + 1] = True
    return lut[lab]


def tri_clean(mesh):
    """Çakışan noktaları birleştirir ve YALNIZCA üçgenleri bırakır. Gerçek BT'de alanı sıfır
    üçgenler temizlikte çizgiye/noktaya dönüşebiliyor; bunlar üçgen azaltmayı bozuyordu."""
    import vtk
    m = mesh.clean(lines_to_points=False, polys_to_lines=False, strips_to_polys=False)
    f = vtk.vtkTriangleFilter()
    f.SetInputData(m)
    f.PassVertsOff()
    f.PassLinesOff()
    f.Update()
    out = pv.wrap(f.GetOutput())
    if out.n_cells and not out.is_all_triangles:   # güvenlik: üçgen olmayan hücre kaldıysa at
        faces = out.faces.reshape(-1, 4) if (out.faces[::4] == 3).all() else None
        if faces is None:
            out = out.extract_surface().triangulate()
    return out


def edge_counts(mesh):
    """(açık kenar, çok-yüzlü kenar). Açık kenar = gerçek delik; baskı için 0 olmalı."""
    def n(**kw):
        k = dict(boundary_edges=False, non_manifold_edges=False, feature_edges=False,
                 manifold_edges=False)
        k.update(kw)
        return mesh.extract_feature_edges(**k).n_cells
    return n(boundary_edges=True), n(non_manifold_edges=True)


def safe_decimate(mesh, frac):
    """Üçgen azaltma; delik açarsa topolojiyi koruyan yönteme, o da olmazsa azaltmasız modele döner."""
    best = None
    for fn in (lambda: mesh.decimate(frac),
               lambda: mesh.decimate_pro(frac, preserve_topology=True)):
        try:
            m = tri_clean(fn())
        except Exception:
            continue
        holes, nonman = edge_counts(m)
        if holes == 0 and nonman == 0:
            return m
        puan = (holes, nonman)                     # önce gerçek delik sayısı, sonra çok-yüzlü kenar
        if best is None or puan < best[0]:
            best = (puan, m)
    # Kusursuz sonuç yoksa: deliksiz olanı kullan (çok-yüzlü kenarları slicer onarır);
    # hepsi delikliyse azaltılmamış modele dön (dosya büyür ama sağlam).
    if best is not None and best[0][0] == 0:
        return best[1]
    return mesh if edge_counts(mesh)[0] == 0 or best is None else best[1]


def mask_to_mesh(mask, spacing, origin_idx, sigma=0.0, smooth=0, decim=0, channels=()):
    """PAD'li maskeden kapalı yüzey (mm). origin_idx: kırpma kutusunun voksel başlangıcı.
    channels: [(p0, p1, yarıçap)] mm; yumuşatmadan SONRA oyulur, böylece ince kanal kapanmaz."""
    spacing = np.asarray(spacing, float)
    f = mask.astype(np.float32)
    if sigma > 0:
        f = ndi.gaussian_filter(f, [sigma / s for s in spacing])
    shift = (np.asarray(origin_idx) - PAD) * spacing
    for p0, p1, r in channels:
        sl, dist = voxel_cylinder(f.shape, spacing, np.asarray(p0) - shift, np.asarray(p1) - shift,
                                  r, return_distance=True)
        if sl is not None:  # kenarı alt-voksel hassasiyetinde (anti-alias) oy
            f[sl] = np.minimum(f[sl], np.clip(0.5 + (dist - r) / (2 * spacing.min()), 0, 1))
    if f.max() <= 0.5:
        return None
    verts, faces, _, _ = measure.marching_cubes(f, 0.5, spacing=tuple(spacing))
    verts += (np.asarray(origin_idx) - PAD) * spacing
    cells = np.hstack([np.full((len(faces), 1), 3), faces]).ravel()
    mesh = tri_clean(pv.PolyData(verts, cells))
    if smooth:
        mesh = mesh.smooth_taubin(n_iter=int(smooth), pass_band=0.1)
    if decim:
        mesh = safe_decimate(mesh, decim / 100.0)
    return mesh.compute_normals(auto_orient_normals=True, split_vertices=False)


def inner_distance(mask, spacing):
    """Maske içindeki her vokselin dış yüzeye uzaklığı (mm, float32)."""
    img = sitk.GetImageFromArray(mask.astype(np.uint8))  # dizi (x,y,z) -> sitk eksenleri ters
    img.SetSpacing(tuple(float(s) for s in spacing[::-1]))
    d = sitk.SignedMaurerDistanceMap(img, insideIsPositive=True, squaredDistance=False,
                                     useImageSpacing=True)
    return sitk.GetArrayFromImage(d)


def medulla_mask(mask, spacing, thickness, hu=None, cort_hu=None):
    """Korteks kalınlığına göre medulla (iç) maskesi.
    hu ve cort_hu verilirse: korteks = yüzeyden 'thickness' mm + HU >= cort_hu olan her yer."""
    d = inner_distance(mask, spacing)
    med = mask & (d > thickness)
    if hu is not None and cort_hu is not None:
        med &= np.pad(hu, PAD, constant_values=-1000) < cort_hu
        med = ndi.binary_opening(med, ndi.generate_binary_structure(3, 1), iterations=1)
    lab, n = ndi.label(med)
    if n > 1:  # kum tanesi gibi adacıkları at (5 mm³ altı)
        sizes = np.bincount(lab.ravel())
        vmin = 5.0 / float(np.prod(spacing))
        lut = sizes >= vmin
        lut[0] = False
        med = lut[lab]
    return med


AYIRMA = {1: 75, 2: 150, 3: 250, 4: 400, 5: 600}  # ayırma gücü: kemik eşiğinin kaç HU üstü


def split_bones(mask, hu, spacing, thr, level=2):
    """Birbirine yapışık görünen kemikleri (femur başı-asetabulum, sakrum-iliak) eklemden ayırır.
    1) Daha yüksek bir HU eşiğinde eklem aralığı açık kalır; orada her kemik ayrı bir 'çekirdek' olur.
    2) Çekirdekler asıl maskenin içinde dışa doğru büyütülür; iki çekirdek eklem aralığının
       ortasında karşılaşır (watershed).
    hu: kırpılmış HU hacmi (PAD'siz). Dönen: maskeyle aynı boyutta etiket dizisi, parça sayısı."""
    from skimage.segmentation import watershed
    core = np.pad(hu >= thr + AYIRMA[int(level)], PAD) & mask
    core = ndi.binary_fill_holes(core)
    markers, n = ndi.label(core)
    if n:
        sizes = np.bincount(markers.ravel())
        keep = sizes >= 300.0 / float(np.prod(spacing))      # 0,3 cm³ altı çekirdekleri sayma
        keep[0] = False
        if keep.sum() == 0:
            keep[1 + int(np.argmax(sizes[1:]))] = True
        remap = np.zeros(n + 1, np.int32)
        remap[keep] = np.arange(1, keep.sum() + 1)
        markers, n = remap[markers], int(keep.sum())
    if n == 0:
        markers, n = ndi.label(mask)
        return markers.astype(np.int32), n
    # her voksel, maske içinden en yakın çekirdeğe verilir
    dist = ndi.distance_transform_edt(markers == 0, sampling=spacing).astype(np.float32)
    lab = watershed(dist, markers, mask=mask).astype(np.int32)
    rest, m = ndi.label(mask & (lab == 0))        # hiçbir çekirdeğe bağlı olmayan parçalar
    if m:
        lab[rest > 0] = rest[rest > 0] + n
    return lab, n + m


def auto_pelvis(lab, n, spacing, alt_bas=True, femur_oran=0.70, min_parca_cm3=1.0):
    """'Parçalara ayır' sonrasında, referansa bakmadan pelvis parçalarını seçer (kural tabanlı).
    lab: split_bones etiketleri (PAD'li, x-y-z), alt_bas: z ekseninde ayak ucu dizinin başındaysa True.
    Kurallar:
      1) Tam boy ve ince parça (hacmin alt ve üst ucuna birden değen, içine 10 mm yarıçaplı küre
         sığmayan: BT masası, ray, kateter) atılır.
      2) Femur benzeri parça atılır: verinin alt ucuna değen ve en üst noktası, en yükseğe uzanan
         parçanın (omurga/iliak kanat) yüksekliğinin femur_oran katının altında kalan parça; bunlara
         komşu olup yine o seviyenin altında kalan parçalar (ör. ayrı çıkmış femur başı) da femur
         sayılır. Femurla yapışık kalça kemiği iliak kanada kadar uzandığı için atılmaz.
      3) Tohum: kalan en büyük parça. Tohuma (ve eklenenlere) temas eden parçalar eklenir.
      4) Temas etmeyen ama >= min_parca_cm3 olan ve merkezi seçilen kemiğin kutusu içinde kalan
         parçalar (kırık parçaları) eklenir.
    Dönen: tutulacak etiketler için bool dizi (uzunluk n+1)."""
    keep = np.zeros(n + 1, bool)
    if n == 0:
        return keep
    z_lo, z_hi = PAD, lab.shape[2] - PAD - 1        # işlenen hacmin (kutunun) alt ve üst kesiti
    H = max(z_hi - z_lo, 1)
    objs = ndi.find_objects(lab, max_label=n)
    size = np.bincount(lab.ravel(), minlength=n + 1)
    vox = float(np.prod(spacing)) / 1000.0
    tol = 2

    def yukseklik(z):          # ayak ucundan başa doğru 0..1
        return (z - z_lo) / H if alt_bas else (z_hi - z) / H

    info = {}
    for k in range(1, n + 1):
        bb = objs[k - 1]
        if bb is None or size[k] == 0:
            continue
        a, b = bb[2].start, bb[2].stop - 1
        alt = a <= z_lo + tol if alt_bas else b >= z_hi - tol
        ust = b >= z_hi - tol if alt_bas else a <= z_lo + tol
        tepe = max(yukseklik(a), yukseklik(b))
        info[k] = dict(bb=bb, alt=alt, ust=ust, tepe=tepe)

    def komsular(k):
        bb = info[k]["bb"]
        sl = tuple(slice(max(s.start - 1, 0), s.stop + 1) for s in bb)
        sub = lab[sl]
        d = ndi.binary_dilation(sub == k)
        v = np.unique(sub[d])
        return set(int(x) for x in v if x and x != k)

    def ince(k, r_mm=10.0):                        # masa/ray/kateter: içine 10 mm'lik küre sığmaz
        sub = lab[info[k]["bb"]] == k
        return ndi.distance_transform_edt(np.pad(sub, 1), sampling=spacing).max() < r_mm

    tamboy = {k for k, i in info.items() if i["alt"] and i["ust"] and ince(k)}
    tepeler = [i["tepe"] for k, i in info.items() if k not in tamboy and size[k] * vox >= min_parca_cm3]
    femur_sinir = femur_oran * (max(tepeler) if tepeler else 1.0)
    femur = {k for k, i in info.items() if i["alt"] and i["tepe"] < femur_sinir and k not in tamboy}
    yeni = set(femur)
    while yeni:                                   # femura komşu alçak parçalar (femur başı)
        ek = set()
        for k in yeni:
            for j in komsular(k):
                if j in info and j not in femur and j not in tamboy and info[j]["tepe"] < femur_sinir:
                    ek.add(j)
        femur |= ek
        yeni = ek
    aday = [k for k in info if k not in tamboy and k not in femur]
    if not aday:                                  # kural her şeyi attıysa en büyük parçayı tut
        aday = [k for k in info if k not in tamboy] or list(info)
    tohum = max(aday, key=lambda k: size[k])
    keep[tohum] = True
    sinir = [tohum]
    while sinir:                                  # temasla büyüt
        k = sinir.pop()
        for j in komsular(k):
            if j in info and not keep[j] and j not in tamboy and j not in femur:
                keep[j] = True
                sinir.append(j)
    idx = np.argwhere(keep[lab])
    lo, hi = idx.min(0), idx.max(0)
    for k in aday:                                # temas etmeyen kırık parçaları
        if keep[k] or size[k] * vox < min_parca_cm3:
            continue
        c = np.array([(s.start + s.stop - 1) / 2.0 for s in info[k]["bb"]])
        if np.all(c >= lo) and np.all(c <= hi):
            keep[k] = True
    return keep


def vertex_labels(mesh, lab, spacing, origin_idx):
    """Mesh noktalarının hangi parçaya ait olduğunu bulur (komşu 7 vokselin en büyüğü)."""
    idx = np.round(mesh.points / np.asarray(spacing)).astype(int) - np.asarray(origin_idx) + PAD
    out = np.zeros(len(idx), np.int32)
    hi = np.array(lab.shape) - 1
    for off in ((0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
        j = np.clip(idx + off, 0, hi)
        out = np.maximum(out, lab[j[:, 0], j[:, 1], j[:, 2]])
    return out


def rotate_about(v, axis, deg):
    """v vektörünü 'axis' çevresinde deg derece döndürür (Rodrigues)."""
    k = np.asarray(axis, float)
    k = k / np.linalg.norm(k)
    a = np.radians(deg)
    return v * np.cos(a) + np.cross(k, v) * np.sin(a) + k * (k @ v) * (1 - np.cos(a))


def flip(mesh):
    m = mesh.copy()
    if hasattr(m, "flip_faces"):
        return m.flip_faces()
    m.flip_normals()
    return m


def shell_mesh(outer, inner):
    """Dış yüzey + ters çevrilmiş iç yüzey = içi boş kabuk."""
    if inner is None or inner.n_points == 0:
        return outer.copy()
    import vtk
    app = vtk.vtkAppendPolyData()
    app.AddInputData(outer)
    app.AddInputData(flip(inner))
    app.Update()
    return pv.wrap(app.GetOutput()).triangulate()


def rot_matrix(a, b):
    """a vektörünü b vektörüne çeviren döndürme matrisi."""
    a = np.asarray(a, float) / np.linalg.norm(a)
    b = np.asarray(b, float) / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(a @ b)
    if np.linalg.norm(v) < 1e-9:
        if c > 0:
            return np.eye(3)
        p = np.cross(a, [1, 0, 0])
        if np.linalg.norm(p) < 1e-6:
            p = np.cross(a, [0, 1, 0])
        p /= np.linalg.norm(p)
        return 2 * np.outer(p, p) - np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


def keep_side(mesh, n, origin, sign):
    """Düzlemin sign*n tarafını tutar, kesit yüzeyini kapatır."""
    n = np.asarray(n, float) * sign
    origin = np.asarray(origin, float)
    import vtk

    def clip(normal):
        plane = vtk.vtkPlane()
        plane.SetOrigin(*origin)
        plane.SetNormal(*normal)          # normalin gösterdiği taraf kalır
        col = vtk.vtkPlaneCollection()
        col.AddItem(plane)
        f = vtk.vtkClipClosedSurface()
        f.SetInputData(mesh)
        f.SetClippingPlanes(col)
        f.Update()
        return pv.wrap(f.GetOutput())

    h = clip(n)
    if h.n_points and ((h.points - origin) @ n).mean() < 0:
        h = clip(-n)
    return tri_clean(h.triangulate())


def split_parts(meshes, ref, axis, positions):
    """meshes: {ad: mesh}. 'ref' anahtarlı mesh'e göre her parça kesit yüzeyi tablaya yatırılır;
    aynı dönüşüm diğer mesh'lere de uygulanır (korteks ve medulla üst üste kalır)."""
    n = np.zeros(3)
    n[axis] = 1.0
    parts = []
    for i in range(len(positions) + 1):
        down = None
        cur = dict(meshes)
        if i > 0:
            o = n * positions[i - 1]
            cur = {k: keep_side(m, n, o, +1) for k, m in cur.items()}
            down = -n
        if i < len(positions):
            o = n * positions[i]
            cur = {k: keep_side(m, n, o, -1) for k, m in cur.items()}
            if down is None:
                down = n
        R = rot_matrix(down, [0, 0, -1.0])
        r = cur[ref].copy()
        r.points = r.points @ R.T
        b = r.bounds
        t = np.array([-(b[0] + b[1]) / 2, -(b[2] + b[3]) / 2, -b[4]])
        out = {}
        for k, m in cur.items():
            if m.n_points == 0:
                continue
            m = m.copy()
            m.points = m.points @ R.T + t
            out[k] = m
        parts.append(out)
    return parts


_PROBE = [None, None]


def surface_probe(mesh):
    """Yüzeye işaretli mesafe ölçer. Model başına bir kez kurulur, sonraki vidalar anında hesaplanır."""
    if _PROBE[0] is not mesh:
        import vtk
        imp = vtk.vtkImplicitPolyDataDistance()
        imp.SetInput(mesh)
        _PROBE[:] = [mesh, imp]
    return _PROBE[1]


def analyze_screw(mesh, entry, direction, length, diameter, step=0.25):
    """Vida ekseni boyunca kemik yüzeyine işaretli mesafe hesaplar.
    Dönen: dict(durum, min_mesafe, ihlal_mm, ihlal_baslangic, t, d, ...). Mesafeler mm."""
    entry = np.asarray(entry, float)
    u = np.asarray(direction, float)
    u = u / np.linalg.norm(u)
    r = diameter / 2.0
    t = np.arange(0.0, length + 1e-6, step)
    pts = entry + t[:, None] * u
    imp = surface_probe(mesh)
    d = np.empty(len(pts))                              # içeride negatif
    cp = np.empty((len(pts), 3))
    tmp = [0.0, 0.0, 0.0]
    for i, q in enumerate(pts):
        d[i] = imp.EvaluateFunctionAndGetClosestPoint(q.tolist(), tmp)
        cp[i] = tmp
    inside = d <= -r                                    # vida gövdesi tamamen kemik içinde
    res = dict(t=t, d=d, yon=u, uzunluk=float(length), cap=float(diameter),
               aksiyel_aci=float(np.degrees(np.arctan2(abs(u[0]), abs(u[1])))),
               kraniokaudal_aci=float(np.degrees(np.arcsin(np.clip(u[2], -1, 1)))))
    if not inside.any():
        res.update(durum="KEMİĞE GİRMİYOR", min_mesafe=float("nan"), ihlal_mm=float(length),
                   ihlal_baslangic=0.0, giris_mm=float("nan"), disari=np.ones(len(t), bool))
        return res
    i0 = int(np.argmax(inside))                         # giriş bölgesinin sonu
    out = ~inside
    out[:i0] = False
    res["giris_mm"] = float(t[i0])
    res["disari"] = out
    # En ince kalan kemik: vida yüzeyi ile kemik dış yüzeyi arası. Giriş deliğinin kendi
    # çevresi (her vidada 0 olur) hesaba katılmaz.
    far = np.linalg.norm(cp - entry, axis=1) > (1.5 * diameter + 2.0)
    far[:i0] = False
    res["min_mesafe"] = float((-d[far] - r).min()) if far.any() else float("nan")
    res["ihlal_mm"] = float(out.sum() * step)
    res["ihlal_baslangic"] = float(t[np.argmax(out)]) if out.any() else float("nan")
    if not out.any():
        res["durum"] = "KEMİK İÇİNDE"
    elif (d[out] > 0).any():
        res["durum"] = "DIŞARI ÇIKIYOR"
    else:
        res["durum"] = "KORTEKSİ İNCELTİYOR"
    return res


def voxel_cylinder(shape, spacing, p0, p1, radius, return_distance=False):
    """p0-p1 (mm) doğru parçası çevresinde 'radius' mm'lik silindirin voksel maskesi."""
    sp = np.asarray(spacing, float)
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    m = radius + (2 * sp.max() if return_distance else 0)
    lo = np.maximum(np.floor((np.minimum(p0, p1) - m) / sp).astype(int), 0)
    hi = np.minimum(np.ceil((np.maximum(p0, p1) + m) / sp).astype(int) + 1, shape)
    if (hi <= lo).any():
        return None, None
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    g = np.stack(np.meshgrid(*[np.arange(a, b) * s for a, b, s in zip(lo, hi, sp)],
                             indexing="ij"), -1)
    ab = p1 - p0
    tt = np.clip(((g - p0) @ ab) / (ab @ ab), 0, 1)
    dist = np.linalg.norm(g - (p0 + tt[..., None] * ab), axis=-1)
    return sl, (dist.astype(np.float32) if return_distance else dist <= radius)


def mesh_stats(m):
    b = m.bounds
    holes, nonman = edge_counts(m)
    closed = holes == 0
    return dict(ucgen=int(m.n_cells), boyut_mm=[round(b[1] - b[0], 1), round(b[3] - b[2], 1),
                                                round(b[5] - b[4], 1)],
                hacim_cm3=round(m.volume / 1000, 2) if closed else None,
                yuzey_cm2=round(m.area / 100, 1), kapali=bool(closed),
                acik_kenar=int(holes), cok_yuzlu_kenar=int(nonman))


def _ascii(yol):
    try:
        str(yol).encode("ascii")
        return True
    except UnicodeEncodeError:
        return False


def ascii_yol(yol):
    """SimpleITK, Windows'ta Türkçe harf (ç, ı, ş, ğ, ü, ö) içeren yolları açamıyor.
    Yol ASCII değilse dosya ya da klasör geçici (ASCII) bir klasöre kopyalanır ve o yol döner.
    Aynı kaynak oturum boyunca bir kez kopyalanır."""
    import shutil
    import tempfile
    yol = os.path.abspath(yol)
    if _ascii(yol):
        return yol
    if yol in ascii_yol.onbellek and os.path.exists(ascii_yol.onbellek[yol]):
        return ascii_yol.onbellek[yol]
    hedef_kok = tempfile.gettempdir()
    if not _ascii(hedef_kok):                      # kullanıcı adı Türkçe harfli olabilir
        hedef_kok = os.path.join(os.environ.get("SystemDrive", "C:") + os.sep, "bt_kemik_gecici")
    os.makedirs(hedef_kok, exist_ok=True)
    gecici = tempfile.mkdtemp(prefix="btk_", dir=hedef_kok)
    if os.path.isdir(yol):
        hedef = os.path.join(gecici, "dicom")
        shutil.copytree(yol, hedef)
    else:
        ad = os.path.basename(yol)
        if not _ascii(ad):
            uz = ".nii.gz" if ad.lower().endswith(".nii.gz") else os.path.splitext(ad)[1]
            ad = "goruntu" + uz
        hedef = os.path.join(gecici, ad)
        shutil.copy2(yol, hedef)
        if hedef.lower().endswith(".mhd"):         # .mhd'nin veri dosyası da gerekir
            for e in (".raw", ".zraw"):
                kaynak = os.path.splitext(yol)[0] + e
                if os.path.isfile(kaynak):
                    shutil.copy2(kaynak, os.path.splitext(hedef)[0] + e)
    ascii_yol.onbellek[yol] = hedef
    return hedef


ascii_yol.onbellek = {}


def sitk_oku(yol):
    """sitk.ReadImage, Türkçe harfli yollarda da çalışır."""
    return sitk.ReadImage(ascii_yol(yol))


def read_dicom_series(folder):
    """Klasör ve alt klasörlerdeki serileri bulur: [(kesit sayısı, açıklama, dosyalar)]."""
    found = []
    folder = ascii_yol(folder)
    for root, _, _ in os.walk(folder):
        for sid in sitk.ImageSeriesReader.GetGDCMSeriesIDs(root) or []:
            files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(root, sid)
            desc = ""
            try:
                r = sitk.ImageFileReader()
                r.SetFileName(files[0])
                r.ReadImageInformation()
                tag = lambda k: r.GetMetaData(k).strip() if r.HasMetaDataKey(k) else ""
                desc = " | ".join(x for x in (tag("0008|103e"),
                                              ("kesit " + tag("0018|0050") + " mm") if tag("0018|0050") else "",
                                              ("kernel " + tag("0018|1210")) if tag("0018|1210") else "") if x)
            except Exception:
                pass
            found.append((len(files), desc, files))
    found.sort(key=lambda t: -t[0])
    return found


# =========================================================================== arayüz
ADIMLAR = [  # (başlık, renk, bilgi satırı metni)
    ("1   BT yükle", "#2f80ed",
     "Hastanın BT'sini yükle: CD veya PACS'tan aldığın DICOM klasörünü seç. Birden çok seri "
     "çıkarsa en çok kesitli, kemik (bone) kernelli olanı seç. Yüklenince gri hayalet görüntü gelir."),
    ("2   Bölge seç", "#0e9aa7",
     "Listeden bölgeyi seç (pelvis, omurga...). Sonra sürgülerle kırmızı kutuyu daralt: kutunun "
     "içinde kalan kısım işlenir. Pelvis için alt sınırı küçük trokanter hizasına getir."),
    ("3   Kemiği çıkar", "#f2994a",
     "'KEMİĞİ ÇIKAR' düğmesine bas ve bekle (10-40 sn). Fazlalık varsa silgiyi aç, fareyi o yerin "
     "üstüne getir ve klavyeden P tuşuna bas. Kemik inceyse veya delikliyse eşiği düşür."),
    ("A   Sanal vida", "#9b51e0",
     "'Giriş noktası' açıkken fareyi kemikte vidanın gireceği yere getir, tıkla. Sonra aynı "
     "şekilde vidanın gideceği yönü (hedef) seç. Yeşil = kemik içinde, kırmızı = dışarı çıkıyor."),
    ("B   Katı baskı", "#27ae60",
     "Anatomiyi göstermek için tamamı sert model. 'KATI MODELİ KAYDET'e bas, çıkan STL dosyasını "
     "slicer'da (Creality Print) aç. Slicer ayarları aşağıda ve kaydın yanındaki .txt dosyasında."),
    ("C   Vida testi baskısı", "#eb5757",
     "Korteksi sert, medullası yumuşak model. Yöntemi seç, korteks kalınlığını gir, 'Önizle' ile "
     "kırmızı medullayı gör, sonra kaydet. Emin değilsen ilk yöntemle (tek dosya) başla."),
]

VIDA_YONTEM = [  # (düğme metni, PROFILES anahtarı, açıklama)
    ("Tek dosya, yumuşaklığı slicer ayarlar (en kolay)", "Vida testi A: tek filament (slicer ile)",
     "Tek STL çıkar. Slicer'da 3 duvar + %5-10 dolgu verirsin: duvar korteks, seyrek dolgu medulla olur."),
    ("Korteks ve medulla ayrı dosya (en gerçekçi)", "Vida testi C: korteks + medulla ayrı (iki malzeme)",
     "İki STL çıkar. Slicer'da medulla dosyasına ayrı dolgu (%10) verirsin; korteks kalınlığı BT'deki gibi olur."),
    ("İçi boş korteks kabuğu (içine köpük dökmek için)", "Vida testi B: boş kabuk + PU köpük",
     "Yalnızca korteks kabuğu çıkar; baskıdan sonra içine sert poliüretan köpük dökersin."),
]

STIL = """
QWidget { font-size: 13px; }
QMainWindow, QWidget#orta { background: #f4f6fa; }
QWidget#yan { background: #1f2937; }
QLabel#baslik { color: white; font-size: 17px; font-weight: bold; padding: 10px 12px; border-radius: 8px; }
QLabel#bilgi { color: white; font-size: 14px; padding: 10px 14px; border-radius: 8px; }
QLabel#ara { color: #9ca3af; font-size: 11px; font-weight: bold; padding: 10px 6px 2px 6px; }
QLabel#kutu { background: #fffbe6; border: 1px solid #f0d98c; border-radius: 6px; padding: 8px;
              font-family: monospace; font-size: 11px; }
QLabel#sonuc { background: white; border: 1px solid #d5dbe5; border-radius: 6px; padding: 8px; }
QGroupBox { background: white; border: 1px solid #d5dbe5; border-radius: 8px; margin-top: 12px;
            padding: 12px 8px 8px 8px; font-weight: bold; }
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; color: #374151; }
QGroupBox QLabel, QGroupBox QCheckBox, QGroupBox QRadioButton { font-weight: normal; }
QPushButton { background: #e5e9f0; border: none; border-radius: 6px; padding: 7px 10px; }
QPushButton:hover { background: #d3dae6; }
QPushButton:checked { background: #111827; color: white; font-weight: bold; }
QScrollArea { border: none; background: transparent; }
QLineEdit { padding: 4px; background: white; border: 1px solid #c5cdda; border-radius: 5px; }
QSpinBox, QDoubleSpinBox, QComboBox { min-height: 24px; }
"""


LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bt_kemik_3d_hata.txt")


def log_error(text=None):
    """Son hatayı programın yanındaki bt_kemik_3d_hata.txt dosyasına yazar."""
    import traceback
    try:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(f"\n--- {datetime.datetime.now().isoformat(timespec='seconds')} (v{SURUM})\n")
            f.write(text or traceback.format_exc())
    except Exception:
        pass


def run_gui():
    from PyQt5 import QtWidgets as W, QtCore as C, QtGui as G
    from pyvistaqt import QtInteractor
    import faulthandler
    import traceback
    try:   # sert çökme olursa nedeni dosyaya yazılsın
        run_gui.crash_file = open(LOG, "a", encoding="utf-8")
        faulthandler.enable(run_gui.crash_file)
    except Exception:
        pass

    def spin(lo, hi, val, step=1, dec=0, suffix="", tip=""):
        s = W.QDoubleSpinBox() if dec else W.QSpinBox()
        s.setRange(lo, hi)
        s.setSingleStep(step)
        if dec:
            s.setDecimals(dec)
        s.setValue(val)
        if suffix:
            s.setSuffix(suffix)
        if tip:
            s.setToolTip(tip)
        return s

    def button(text, fn, color=None, checkable=False):
        b = W.QPushButton(text)
        b.setCheckable(checkable)
        b.clicked.connect(fn)
        if color:
            b.setStyleSheet(f"QPushButton {{ background:{color}; color:white; font-weight:bold; "
                            f"font-size:14px; padding:11px; border-radius:8px; }}"
                            f"QPushButton:hover {{ background:#111827; }}")
        return b

    def note(text):
        l = W.QLabel(text)
        l.setWordWrap(True)
        l.setStyleSheet("color:#4b5563; font-weight:normal;")
        return l

    def advanced(title):
        """Tıklayınca açılan 'gelişmiş ayarlar' kutusu. (kutu, form) döner."""
        g = W.QGroupBox(title)
        g.setCheckable(True)
        g.setChecked(False)
        outer = W.QVBoxLayout(g)
        inner = W.QWidget()
        form = W.QFormLayout(inner)
        form.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(inner)
        inner.setVisible(False)
        g.toggled.connect(inner.setVisible)
        return g, form

    class JoyStick(W.QWidget):
        """Basılı tutup sürüklenen yuvarlak kumanda. on_move(dx, dy): -1..1, basılıyken sürekli çağrılır."""
        def __init__(self, on_move, color="#2f80ed", size=130):
            super().__init__()
            self.setFixedSize(size, size)
            self.on_move, self.color = on_move, color
            self.vec = np.zeros(2)
            self.down = False
            self.tm = C.QTimer(self)
            self.tm.setInterval(30)
            self.tm.timeout.connect(lambda: self.on_move(float(self.vec[0]), float(self.vec[1])))
            self.setCursor(C.Qt.OpenHandCursor)

        def _set(self, pos):
            r = self.width() / 2 - 22
            v = np.array([pos.x() - self.width() / 2, pos.y() - self.height() / 2]) / r
            n = np.linalg.norm(v)
            self.vec = v / n if n > 1 else v
            self.update()

        def mousePressEvent(self, e):
            self.down = True
            self._set(e.pos())
            self.tm.start()

        def mouseMoveEvent(self, e):
            if self.down:
                self._set(e.pos())

        def mouseReleaseEvent(self, e):
            self.down = False
            self.tm.stop()
            self.vec = np.zeros(2)
            self.update()

        def paintEvent(self, e):
            from PyQt5 import QtGui as G
            q = G.QPainter(self)
            q.setRenderHint(G.QPainter.Antialiasing)
            w = self.width()
            q.setPen(G.QPen(G.QColor("#c5cdda"), 2))
            q.setBrush(G.QColor("#e5e9f0"))
            q.drawEllipse(3, 3, w - 6, w - 6)
            q.setPen(G.QColor("#6b7280"))
            for txt, x, y in (("▲", w / 2 - 6, 18), ("▼", w / 2 - 6, w - 8), ("◀", 8, w / 2 + 5),
                              ("▶", w - 20, w / 2 + 5)):
                q.drawText(int(x), int(y), txt)
            r = w / 2 - 22
            c = np.array([w / 2, w / 2]) + self.vec * r
            q.setPen(C.Qt.NoPen)
            q.setBrush(G.QColor(self.color))
            q.drawEllipse(C.QPointF(c[0], c[1]), 20, 20)
            q.end()

    class ExportOpts(W.QGroupBox):
        """Ölçek, bölme ve tabla ayarları (B ve C adımlarında ayrı ayrı)."""
        def __init__(self, on_change, on_fit):
            super().__init__("Boyut ve tabla")
            l = W.QFormLayout(self)
            self.scale = spin(10, 400, 100, 5, suffix=" %", tip="%100 = gerçek boyut")
            self.split = W.QCheckBox("Tablaya sığmıyorsa parçalara böl")
            self.axis = W.QComboBox()
            self.axis.addItems(["Sağ-sol (pelvisi ortadan)", "Ön-arka", "Alt-üst"])
            self.parts = spin(2, 4, 2)
            self.pos = W.QSlider(C.Qt.Horizontal)
            self.pos.setRange(5, 95)
            self.pos.setValue(50)
            self.bed = spin(100, 1000, 220, 10, suffix=" mm")
            self.bedz = spin(100, 1000, 250, 10, suffix=" mm")
            self.rows = []
            l.addRow("Ölçek:", self.scale)
            l.addRow(button("⤢  Tek parça sığdır (ölçeği otomatik ayarla)", lambda: on_fit(self)))
            l.addRow(self.split)
            for lab, wdg in (("Kesim yönü:", self.axis), ("Parça sayısı:", self.parts),
                             ("Kesim yeri:", self.pos)):
                lw = W.QLabel(lab)
                l.addRow(lw, wdg)
                self.rows += [lw, wdg]
            l.addRow("Tabla eni (X=Y):", self.bed)
            l.addRow("Tabla yüksekliği:", self.bedz)
            self.split.toggled.connect(self._show)
            self.split.toggled.connect(on_change)
            self.axis.currentIndexChanged.connect(on_change)
            self.parts.valueChanged.connect(on_change)
            self.pos.valueChanged.connect(on_change)
            self._show(False)

        def _show(self, on):
            for w in self.rows:
                w.setVisible(on)

    class App(W.QMainWindow):
        def __init__(self):
            super().__init__()
            self.setWindowTitle(f"BT -> 3D Kemik Modeli  (v{SURUM})")
            self.resize(1500, 900)
            self.setStyleSheet(STIL)
            self.vol = None            # (x, y, z) int16 HU
            self.spacing = (1.0, 1.0, 1.0)
            self.source = {}
            self.erase = None
            self.undo = []
            self.channels = []         # modele açılan kılavuz kanalları [(p0, p1, r)] mm
            self.n_manual = 0
            self.mesh = None           # dış yüzey (katı model)
            self.med_mesh = None       # medulla yüzeyi
            self.med_key = None
            self.cort_stats = {}
            self.last_mask = None
            self.crop_box = None
            self.entry = None
            self.target = None
            self.screw = None
            self.screws = []
            self.step = 0
            self.labels = None         # kemik parçaları (split_bones çıktısı)
            self.sundo = []            # vida işlemleri için geri alma yığını
            self.scur = None
            self.pick_mode = None
            self.click_pos = None
            self.hover_pos = None
            self.pick_cache = (None, None, None)
            self.working = False

            self.plotter = QtInteractor(self)
            self.plotter.set_background("#1b2130")
            self.timer = C.QTimer(self)
            self.timer.setSingleShot(True)
            self.timer.timeout.connect(self.update_context)
            self.hover_timer = C.QTimer(self)
            self.hover_timer.setSingleShot(True)
            self.hover_timer.timeout.connect(self.update_hover)

            # --- sol: adım düğmeleri (alt alta, kaydırma yok)
            yan = W.QWidget()
            yan.setObjectName("yan")
            yan.setFixedWidth(190)
            yl = W.QVBoxLayout(yan)
            self.nav = []
            for i, (title, color, _) in enumerate(ADIMLAR):
                if i in (0, 3):
                    a = W.QLabel("HAZIRLIK" if i == 0 else "NE YAPMAK İSTİYORSUN?")
                    a.setObjectName("ara")
                    yl.addWidget(a)
                b = W.QPushButton(title)
                b.setCheckable(True)
                b.setStyleSheet(
                    f"QPushButton {{ text-align:left; padding:12px; border-radius:8px; color:white;"
                    f" background:#374151; border-left:8px solid {color}; font-size:14px; }}"
                    f"QPushButton:hover {{ background:#4b5563; }}"
                    f"QPushButton:checked {{ background:{color}; font-weight:bold; }}")
                b.clicked.connect(lambda _, i=i: self.go(i))
                yl.addWidget(b)
                self.nav.append(b)
            yl.addStretch()
            self.stats = W.QLabel("")
            self.stats.setWordWrap(True)
            self.stats.setStyleSheet("color:#d1d5db; font-size:11px;")
            yl.addWidget(self.stats)

            # --- orta: seçili adımın sayfası
            orta = W.QWidget()
            orta.setObjectName("orta")
            orta.setFixedWidth(400)
            ol = W.QVBoxLayout(orta)
            self.title = W.QLabel()
            self.title.setObjectName("baslik")
            ol.addWidget(self.title)
            self.pages = W.QStackedWidget()
            for build in (self._p_load, self._p_region, self._p_bone, self._p_screw,
                          self._p_solid, self._p_soft):
                sc = W.QScrollArea()
                sc.setWidgetResizable(True)
                sc.setHorizontalScrollBarPolicy(C.Qt.ScrollBarAlwaysOff)
                page = build()
                page.layout().addStretch()
                sc.setWidget(page)
                self.pages.addWidget(sc)
            ol.addWidget(self.pages, 1)
            row = W.QHBoxLayout()
            self.back = button("◀  Geri", lambda: self.go(self.step - 1))
            self.next = button("İleri  ▶", lambda: self.go(self.step + 1))
            row.addWidget(self.back)
            row.addWidget(self.next)
            ol.addLayout(row)

            # --- sağ: bilgi satırı + 3B görünüm
            sag = W.QWidget()
            sl = W.QVBoxLayout(sag)
            self.banner = W.QLabel()
            self.banner.setObjectName("bilgi")
            self.banner.setWordWrap(True)
            self.banner.setMinimumHeight(62)
            sl.addWidget(self.banner)
            mid = W.QHBoxLayout()
            mid.addWidget(self.plotter.interactor, 1)
            mid.addWidget(self._controls())
            sl.addLayout(mid, 1)
            row = W.QHBoxLayout()
            row.addWidget(W.QLabel("Görünüm:"))
            for t, k in (("Önden", "front"), ("Yandan", "side"), ("Üstten", "top")):
                row.addWidget(button(t, lambda _, k=k: self.set_view(k)))
            self.ctx = W.QCheckBox("Ham BT'yi göster")
            self.ctx.setChecked(True)
            self.ctx.toggled.connect(self.toggle_context)
            self.ghost = W.QCheckBox("Kemik yarı saydam")
            self.ghost.toggled.connect(self.refresh_result)
            row.addWidget(self.ctx)
            row.addWidget(self.ghost)
            row.addStretch()
            ipucu = W.QLabel("Fareyle de olur: sol tuş döndür, tekerlek yaklaş, orta tuş kaydır")
            ipucu.setStyleSheet("color:#6b7280;")
            row.addWidget(ipucu)
            sl.addLayout(row)

            root = W.QWidget()
            rl = W.QHBoxLayout(root)
            rl.setContentsMargins(0, 0, 0, 0)
            rl.setSpacing(0)
            for w in (yan, orta, sag):
                rl.addWidget(w)
            rl.setStretchFactor(sag, 1)
            self.setCentralWidget(root)
            self.apply_preset("Pelvis")
            self.go(0)
            W.QApplication.instance().installEventFilter(self)

        # ------------------------------------------------------------ kumanda (sağ sütun)
        def _controls(self):
            box = W.QWidget()
            box.setFixedWidth(150)
            l = W.QVBoxLayout(box)
            l.setContentsMargins(8, 0, 0, 0)

            def head(t):
                h = W.QLabel(t)
                h.setAlignment(C.Qt.AlignCenter)
                h.setStyleSheet("font-weight:bold; color:#374151;")
                l.addWidget(h)

            def hold(text, fn):   # basılı tutunca sürekli çalışan düğme
                b = W.QPushButton(text)
                b.setAutoRepeat(True)
                b.setAutoRepeatDelay(150)
                b.setAutoRepeatInterval(30)
                b.setFixedHeight(34)
                b.clicked.connect(fn)
                return b

            head("DÖNDÜR")
            l.addWidget(JoyStick(lambda dx, dy: self.orbit(-dx * 4, dy * 4), "#2f80ed"), 0,
                        C.Qt.AlignHCenter)
            g = W.QGridLayout()
            g.addWidget(hold("▲", lambda: self.orbit(0, -3)), 0, 1)
            g.addWidget(hold("◀", lambda: self.orbit(3, 0)), 1, 0)
            g.addWidget(hold("▶", lambda: self.orbit(-3, 0)), 1, 2)
            g.addWidget(hold("▼", lambda: self.orbit(0, 3)), 2, 1)
            g.addWidget(hold("↺", lambda: self.roll(-3)), 0, 0)
            g.addWidget(hold("↻", lambda: self.roll(3)), 0, 2)
            l.addLayout(g)
            l.addSpacing(10)
            head("YAKLAŞ / UZAKLAŞ")
            row = W.QHBoxLayout()
            row.addWidget(hold("＋", lambda: self.zoom(1.04)))
            row.addWidget(hold("－", lambda: self.zoom(1 / 1.04)))
            l.addLayout(row)
            l.addSpacing(10)
            head("KAYDIR")
            l.addWidget(JoyStick(lambda dx, dy: self.pan(dx, dy), "#27ae60", 110), 0, C.Qt.AlignHCenter)
            l.addSpacing(10)
            l.addWidget(button("Ortala", lambda: self.set_view("front")))
            l.addWidget(note("Düğmeleri ve yuvarlak kumandaları basılı tutabilirsin."))
            l.addStretch()
            return box

        def _cam_done(self):
            self.plotter.renderer.ResetCameraClippingRange()
            self.plotter.render()

        def orbit(self, az, el):
            if self.vol is None:
                return
            cam = self.plotter.camera
            cam.Azimuth(az)
            cam.Elevation(el)
            cam.OrthogonalizeViewUp()
            self._cam_done()

        def roll(self, deg):
            if self.vol is not None:
                self.plotter.camera.Roll(deg)
                self._cam_done()

        def zoom(self, f):
            if self.vol is not None:
                self.plotter.camera.Dolly(f)
                self._cam_done()

        def pan(self, dx, dy):
            if self.vol is None:
                return
            cam = self.plotter.camera
            pos, foc, up = np.array(cam.GetPosition()), np.array(cam.GetFocalPoint()), np.array(cam.GetViewUp())
            fwd = foc - pos
            dist = np.linalg.norm(fwd)
            right = np.cross(fwd / dist, up)
            move = (-dx * right + dy * up) * dist * 0.012
            cam.SetPosition(*(pos + move))
            cam.SetFocalPoint(*(foc + move))
            self._cam_done()

        # ------------------------------------------------------------ adımlar arası geçiş
        def go(self, i):
            i = max(0, min(i, len(ADIMLAR) - 1))
            self.step = i
            title, color, _ = ADIMLAR[i]
            for k, b in enumerate(self.nav):
                b.setChecked(k == i)
            self.pages.setCurrentIndex(i)
            self.title.setText(title.replace("   ", ". "))
            self.title.setStyleSheet(f"background:{color};")
            self.banner.setStyleSheet(f"background:{color};")
            self.back.setEnabled(i > 0)
            self.next.setEnabled(i < 3)
            self.next.setText("İleri  ▶" if i < 3 else "A, B veya C'yi soldan seç")
            self.set_pick(None)
            warn = None
            if i >= 1 and self.vol is None:
                warn = "Henüz BT yüklenmedi. Önce 1. adımdan BT yükle."
            elif i >= 3 and self.mesh is None:
                warn = "Henüz kemik çıkarılmadı. Önce 3. adımda 'KEMİĞİ ÇIKAR'a bas."
            self.tell(warn, warn=bool(warn))
            if warn is None and i == 3:
                self.set_pick("giris" if self.entry is None else None)
            if i != 5:
                self.drop("medulla")
            kutu = self.plotter.renderer.actors.get("crop")
            if kutu is not None:   # kırmızı kutu yalnızca hazırlık adımlarında görünsün
                kutu.SetVisibility(i <= 2)
            self.ghost.setChecked(i == 3 and self.mesh is not None)
            self.refresh_result()
            self.update_cut_preview()

        def tell(self, text=None, warn=False):
            """Üstteki renkli bilgi satırı. text boşsa adımın genel açıklaması yazılır."""
            text = text or ADIMLAR[self.step][2]
            self.banner.setText(("⚠  " if warn else "ℹ  ") + text)
            if warn:
                self.banner.setStyleSheet("background:#b91c1c;")
            else:
                self.banner.setStyleSheet(f"background:{ADIMLAR[self.step][1]};")
            W.QApplication.processEvents()

        busy = tell

        def warn(self, msg):
            self.tell(msg.replace("\n", " "), warn=True)

        def drop(self, *names):
            for n in names:
                try:
                    self.plotter.remove_actor(n)
                except Exception:
                    pass

        # ------------------------------------------------------------ sayfalar
        def _p_load(self):
            box = W.QWidget()
            lay = W.QVBoxLayout(box)
            lay.addWidget(button("📁  DICOM klasörü seç", self.load_dicom, ADIMLAR[0][1]))
            lay.addWidget(button("NIfTI / NRRD / MHA dosyası seç", self.load_file))
            g = W.QGroupBox("Yüklenen BT")
            l = W.QVBoxLayout(g)
            self.info = W.QLabel("Henüz BT yüklenmedi.")
            self.info.setWordWrap(True)
            l.addWidget(self.info)
            lay.addWidget(g)
            lay.addWidget(note("İyi sonuç için: kesit kalınlığı 1 mm veya daha ince, mümkünse kemik "
                               "kernelli seri. PNG/JPG veya PDF rapor işe yaramaz, DICOM gerekir."))
            return box

        def _p_region(self):
            box = W.QWidget()
            lay = W.QVBoxLayout(box)
            g = W.QGroupBox("Hangi bölge?")
            l = W.QVBoxLayout(g)
            self.mode = W.QComboBox()
            self.mode.addItems(PRESETS.keys())
            self.mode.currentTextChanged.connect(self.apply_preset)
            self.hint = note("")
            l.addWidget(self.mode)
            l.addWidget(self.hint)
            lay.addWidget(g)
            g = W.QGroupBox("Kırmızı kutu (içinde kalan işlenir)")
            l = W.QFormLayout(g)
            self.rng = {}
            for ax, name in enumerate(("Sağ-sol", "Ön-arka", "Alt-üst")):
                lo, hi = W.QSlider(C.Qt.Horizontal), W.QSlider(C.Qt.Horizontal)
                lab = W.QLabel("-")
                lab.setStyleSheet("color:#6b7280;")
                for s in (lo, hi):
                    s.valueChanged.connect(self.update_box)
                self.rng[ax] = (lo, hi, lab)
                l.addRow(f"{name}  baş:", lo)
                l.addRow(f"{name}  son:", hi)
                l.addRow("", lab)
            lay.addWidget(g)
            return box

        def _p_bone(self):
            box = W.QWidget()
            lay = W.QVBoxLayout(box)
            g = W.QGroupBox("Kemik eşiği")
            l = W.QFormLayout(g)
            self.thr = spin(-500, 3000, 200, 10, suffix=" HU")
            self.thr.valueChanged.connect(lambda _: self.timer.start(400))
            l.addRow("Eşik:", self.thr)
            l.addRow(note("Kemik ince veya delikli çıkıyorsa düşür (150-180). Yumuşak doku da "
                          "geliyorsa yükselt (250-300)."))
            lay.addWidget(g)
            lay.addWidget(button("🦴  KEMİĞİ ÇIKAR", self.process, ADIMLAR[2][1]))

            g = W.QGroupBox("Fazlalıkları sil (silgi)")
            l = W.QFormLayout(g)
            self.b_sphere = button("Küre sil", lambda on: self.set_pick("kure" if on else None),
                                   checkable=True)
            self.b_comp = button("Parçayı komple sil", lambda on: self.set_pick("parca" if on else None),
                                 checkable=True)
            row = W.QHBoxLayout()
            row.addWidget(self.b_sphere)
            row.addWidget(self.b_comp)
            l.addRow(row)
            self.erad = spin(1, 100, 6, 1, suffix=" mm")
            self.erad.valueChanged.connect(lambda _: self.update_hover())
            l.addRow("Küre yarıçapı:", self.erad)
            row = W.QHBoxLayout()
            row.addWidget(button("↶ Geri al", self.undo_erase))
            row.addWidget(button("Hepsini sıfırla", self.reset_erase))
            l.addRow(row)
            l.addRow(note("Düğmeyi aç, fareyi silinecek yerin üstüne getir, tıkla. "
                          "Femur başını ayırmak için eklem aralığını küreyle aç, sonra femuru "
                          "'parçayı komple sil' ile at."))
            lay.addWidget(g)

            g = W.QGroupBox("Yapışık kemikleri ayır (femur, sakrum...)")
            l = W.QFormLayout(g)
            self.sstr = spin(1, 5, 3, tip="Büyük değer: daha yoğun kemiği esas alır, yapışıklığı daha "
                                          "kolay koparır; ama ince kemikler daha çok parçaya bölünür.")
            l.addRow("Ayırma gücü:", self.sstr)
            row = W.QHBoxLayout()
            row.addWidget(button("🎨 Parçalara ayır", self.split))
            row.addWidget(button("Renkleri kapat", self.unsplit))
            l.addRow(row)
            l.addRow(button("🤖 Pelvisi otomatik seç (femur ve masayı sil)", self.auto_select))
            l.addRow(note("Her kemik parçası ayrı renk olur. Sonra yukarıdaki 'Parçayı komple sil'i aç, "
                          "istemediğin renkli parçanın (femur, sakrum...) üstüne tıkla. Femur ile "
                          "pelvis aynı renkteyse gücü artır. Yine ayrılmazsa yapışık yeri 'Küre sil' ile "
                          "aç, sonra tekrar parçalara ayır. 'Pelvisi otomatik seç' femurları, masayı ve "
                          "kopuk parçaları tek tıkla siler."))
            lay.addWidget(g)

            g, l = advanced("Gelişmiş ayarlar (gerekmedikçe dokunma)")
            self.closing = spin(0, 4, 2, tip="Küçük çatlak ve delikleri kapatır (voksel).")
            self.opening = spin(0, 3, 0, tip="İnce köprüleri keser; ince kemiği de siler.")
            self.fill = W.QCheckBox("İç boşlukları doldur")
            self.fill.setChecked(True)
            self.seal = spin(0, 5, 3, tip="Doldururken korteksteki bu boyuta kadar delikleri yok sayar.")
            self.strong = W.QCheckBox("Güçlü doldurma (delikli / süngerimsi kemik için)")
            self.strong.setChecked(True)
            self.strong.setToolTip("Bir boşluk üç kesit düzleminden ikisinde kemikle çevriliyse doldurulur. "
                                   "Sakrum dantel gibi çıkıyorsa açık kalsın.")
            self.frac = spin(0, 100, 5, suffix=" %")
            self.topn = spin(0, 50, 0)
            self.sigma = spin(0.0, 3.0, 0.8, 0.1, 1, " mm")
            self.smooth = spin(0, 100, 20)
            self.decim = spin(0, 95, 50, suffix=" %")
            l.addRow("Kapama:", self.closing)
            l.addRow("Açma:", self.opening)
            l.addRow(self.fill)
            l.addRow(self.strong)
            l.addRow("Delik toleransı:", self.seal)
            l.addRow("Küçük parçaları at:", self.frac)
            l.addRow("En büyük N parça (0=hepsi):", self.topn)
            l.addRow("Yüzey yumuşatma:", self.sigma)
            l.addRow("Mesh yumuşatma:", self.smooth)
            l.addRow("Üçgen azaltma:", self.decim)
            lay.addWidget(g)
            return box

        def _p_screw(self):
            box = W.QWidget()
            lay = W.QVBoxLayout(box)
            g = W.QGroupBox("Vidayı yerleştir")
            l = W.QFormLayout(g)
            self.b_entry = button("① Giriş noktası", lambda on: self.set_pick("giris" if on else None),
                                  checkable=True)
            self.b_target = button("② Hedef (yön)", lambda on: self.set_pick("hedef" if on else None),
                                   checkable=True)
            row = W.QHBoxLayout()
            row.addWidget(self.b_entry)
            row.addWidget(self.b_target)
            l.addRow(row)
            self.sdia = spin(1.0, 12.0, 3.5, 0.5, 1, " mm")
            self.slen = spin(5.0, 250.0, 40.0, 1.0, 1, " mm")
            for s in (self.sdia, self.slen):
                s.valueChanged.connect(self.screw_changed)
            l.addRow("Vida çapı:", self.sdia)
            l.addRow("Vida boyu:", self.slen)
            self.sres = W.QLabel("Henüz vida yok.")
            self.sres.setObjectName("sonuc")
            self.sres.setWordWrap(True)
            l.addRow(self.sres)
            row = W.QHBoxLayout()
            row.addWidget(button("↶ Geri al", self.undo_screw))
            row.addWidget(button("⇄ Ters çevir", self.flip_screw))
            row.addWidget(button("✕ Sil", self.clear_screw))
            l.addRow(row)
            lay.addWidget(g)

            g = W.QGroupBox("Vidayı düzelt (basılı tutabilirsin)")
            l = W.QGridLayout(g)

            def hold(text, fn, tip=""):
                b = W.QPushButton(text)
                b.setAutoRepeat(True)
                b.setAutoRepeatDelay(250)
                b.setAutoRepeatInterval(60)
                b.setToolTip(tip)
                b.clicked.connect(fn)
                return b

            rows = (
                ("Boy", (("－ Kısalt", lambda: self.slen.setValue(self.slen.value() - 1)),
                         ("＋ Uzat", lambda: self.slen.setValue(self.slen.value() + 1)))),
                ("Derinlik", (("Geri çek", lambda: self.move_screw(along=-0.5)),
                              ("İleri it", lambda: self.move_screw(along=0.5)))),
                ("Sağ-sol", (("◀ Sağa", lambda: self.move_screw(d=(-0.5, 0, 0))),
                             ("Sola ▶", lambda: self.move_screw(d=(0.5, 0, 0))))),
                ("Ön-arka", (("Öne", lambda: self.move_screw(d=(0, -0.5, 0))),
                             ("Arkaya", lambda: self.move_screw(d=(0, 0.5, 0))))),
                ("Yukarı-aşağı", (("▲ Yukarı", lambda: self.move_screw(d=(0, 0, 0.5))),
                                  ("▼ Aşağı", lambda: self.move_screw(d=(0, 0, -0.5))))),
                ("Açı (yatay)", (("↶ 1°", lambda: self.turn_screw(axial=1)),
                                 ("1° ↷", lambda: self.turn_screw(axial=-1)))),
                ("Açı (dikey)", (("Ucu yukarı", lambda: self.turn_screw(cc=1)),
                                 ("Ucu aşağı", lambda: self.turn_screw(cc=-1)))),
            )
            for i, (lab, btns) in enumerate(rows):
                l.addWidget(W.QLabel(lab + ":"), i, 0)
                for j, (t, fn) in enumerate(btns):
                    l.addWidget(hold(t, fn), i, j + 1)
            l.addWidget(note("Yönler hastaya göredir (sağ = hastanın sağı). Kaydırma 0,5 mm, açı 1° adımla. "
                             "Yeri tamamen değiştirmek için ① veya ②'ye basıp noktayı yeniden seç."),
                        len(rows), 0, 1, 3)
            lay.addWidget(g)

            g = W.QGroupBox("Denediğim vidalar")
            l = W.QVBoxLayout(g)
            self.sname = W.QLineEdit("Vida 1")
            row = W.QHBoxLayout()
            row.addWidget(self.sname, 1)
            row.addWidget(button("＋ Listeye ekle", self.save_screw))
            l.addLayout(row)
            self.table = W.QTableWidget(0, 4)
            self.table.setHorizontalHeaderLabels(["Ad", "Çap x boy", "Sonuç", "Kalan kemik"])
            self.table.horizontalHeader().setSectionResizeMode(W.QHeaderView.Stretch)
            self.table.verticalHeader().setVisible(False)
            self.table.setHorizontalScrollBarPolicy(C.Qt.ScrollBarAlwaysOff)
            self.table.setMinimumHeight(130)
            l.addWidget(self.table)
            row = W.QHBoxLayout()
            row.addWidget(button("Seçileni düzenle", self.edit_screw))
            row.addWidget(button("Seçileni sil", self.delete_screw))
            l.addLayout(row)
            row = W.QHBoxLayout()
            row.addWidget(button("Excel için kaydet (CSV)", self.save_csv))
            l.addLayout(row)
            lay.addWidget(g)

            g, l = advanced("Bu vida yolunu baskıda delik olarak aç")
            self.pdia = spin(1.0, 12.0, 2.5, 0.5, 1, " mm",
                             tip="FDM'de delikler ~0,3 mm dar çıkar; 2 mm uç için 2,5 mm ver.")
            l.addRow("Delik çapı:", self.pdia)
            l.addRow(button("Kılavuz deliği modele aç", self.drill_channel))
            l.addRow(note("Geri almak için yukarıdaki '↶ Geri al'."))
            lay.addWidget(g)
            return box

        def _p_solid(self):
            box = W.QWidget()
            lay = W.QVBoxLayout(box)
            self.opt_solid = ExportOpts(self.update_cut_preview, self.fit_scale)
            lay.addWidget(self.opt_solid)
            lay.addWidget(button("💾  KATI MODELİ KAYDET (STL)",
                                 lambda: self.export("Sert katı model", self.opt_solid), ADIMLAR[4][1]))
            g = W.QGroupBox("Slicer'da vereceğin ayarlar")
            l = W.QVBoxLayout(g)
            t = W.QLabel(PROFILES["Sert katı model"]["text"])
            t.setObjectName("kutu")
            t.setWordWrap(True)
            l.addWidget(t)
            lay.addWidget(g)
            return box

        def _p_soft(self):
            box = W.QWidget()
            lay = W.QVBoxLayout(box)
            g = W.QGroupBox("Yöntem")
            l = W.QVBoxLayout(g)
            self.method = []
            for i, (text, _, _) in enumerate(VIDA_YONTEM):
                r = W.QRadioButton(text)
                r.setChecked(i == 0)
                r.toggled.connect(self.update_method)
                l.addWidget(r)
                self.method.append(r)
            self.mdesc = note("")
            l.addWidget(self.mdesc)
            lay.addWidget(g)

            self.gcort = W.QGroupBox("Korteks kalınlığı")
            l = W.QFormLayout(self.gcort)
            self.cth = spin(0.4, 10.0, 2.0, 0.1, 1, " mm",
                            tip="0,4 mm nozzle ile basılabilir en ince duvar ~0,8 mm.")
            self.cmode = W.QCheckBox("Kalınlığı BT'den hesapla (hastaya özgü)")
            self.chu = spin(200, 2500, 600, 25, suffix=" HU",
                            tip="Bu değerin üstü korteks sayılır.")
            self.chu_lab = W.QLabel("Kortikal HU eşiği:")
            self.cth_lab = W.QLabel("Kalınlık:")
            l.addRow(self.cth_lab, self.cth)
            l.addRow(self.cmode)
            l.addRow(self.chu_lab, self.chu)
            l.addRow(button("👁  Medullayı önizle", self.preview_medulla))
            self.cinfo = note("")
            l.addRow(self.cinfo)
            self.cmode.toggled.connect(self._cmode_changed)
            lay.addWidget(self.gcort)

            self.opt_soft = ExportOpts(self.update_cut_preview, self.fit_scale)
            lay.addWidget(self.opt_soft)
            lay.addWidget(button("💾  VİDA TESTİ MODELİNİ KAYDET (STL)",
                                 lambda: self.export(self.method_profile(), self.opt_soft), ADIMLAR[5][1]))
            g = W.QGroupBox("Slicer'da vereceğin ayarlar")
            l = W.QVBoxLayout(g)
            self.ptext = W.QLabel()
            self.ptext.setObjectName("kutu")
            self.ptext.setWordWrap(True)
            l.addWidget(self.ptext)
            lay.addWidget(g)
            self._cmode_changed(False)
            self.update_method()
            return box

        def _cmode_changed(self, on):
            self.chu.setVisible(on)
            self.chu_lab.setVisible(on)
            self.cth_lab.setText("En az kalınlık:" if on else "Kalınlık:")

        def method_index(self):
            return next(i for i, r in enumerate(self.method) if r.isChecked())

        def method_profile(self):
            return VIDA_YONTEM[self.method_index()][1]

        def update_method(self, *_):
            i = self.method_index()
            self.mdesc.setText(VIDA_YONTEM[i][2])
            self.ptext.setText(PROFILES[VIDA_YONTEM[i][1]]["text"])
            self.gcort.setVisible(i != 0)

        def apply_preset(self, name):
            p = PRESETS[name]
            for key in ("thr", "closing", "opening", "seal", "frac", "sigma", "smooth", "decim"):
                getattr(self, key).setValue(p[key])
            self.topn.setValue(0)
            self.cth.setValue(p["cort"])
            self.hint.setText(p["hint"])

        # ------------------------------------------------------------ yükleme
        def load_dicom(self):
            d = W.QFileDialog.getExistingDirectory(self, "DICOM klasörünü seç")
            if not d:
                return
            self.busy("DICOM serileri taranıyor, bekle..." if _ascii(d) else
                      "Klasör adında Türkçe harf var; geçici klasöre kopyalanıyor, bekle...")
            found = read_dicom_series(d)
            if not found:
                return self.warn("Bu klasörde DICOM serisi bulunamadı. CD'nin içindeki DICOM "
                                 "klasörünü (çoğu zaman 'DICOM' adında) seçtiğinden emin ol.")
            pick = found[0]
            if len(found) > 1:
                items = [f"{i + 1}) {n} kesit | {desc}" for i, (n, desc, _) in enumerate(found)]
                item, ok = W.QInputDialog.getItem(
                    self, "Seri seç", "En çok kesitli, kemik (bone) kernelli seriyi seç:",
                    items, 0, False)
                if not ok:
                    return self.tell()
                pick = found[items.index(item)]
            if pick[0] < 10:
                return self.warn("Seçilen seride 10'dan az kesit var; bu bir hacim serisi değil "
                                 "(skout veya rapor görüntüsü olabilir). Başka seri seç.")
            self.busy("BT okunuyor, bekle...")
            try:
                reader = sitk.ImageSeriesReader()
                reader.SetFileNames(pick[2])
                self.set_image(reader.Execute(), dict(tur="DICOM", seri=pick[1]))
            except Exception as e:
                self.warn(f"BT okunamadı: {e}")

        def load_file(self):
            p, _ = W.QFileDialog.getOpenFileName(
                self, "Dosya seç", "", "Görüntü (*.nii *.nii.gz *.nrrd *.mha *.mhd)")
            if p:
                try:
                    self.busy("Dosya okunuyor, bekle...")
                    self.set_image(sitk_oku(p), dict(tur=os.path.splitext(p)[1], seri=""))
                except Exception as e:
                    self.warn(f"Dosya okunamadı: {e}")

        def set_image(self, img, source=None):
            if img.GetDimension() == 4:
                img = img[:, :, :, 0]
            img = sitk.DICOMOrient(img, "LPS")  # x: hastanın solu, y: arka, z: baş
            arr = sitk.GetArrayFromImage(img)   # (z, y, x)
            self.vol = np.ascontiguousarray(arr.transpose(2, 1, 0)).astype(np.int16)
            self.spacing = tuple(float(s) for s in img.GetSpacing())
            self.source = dict(source or {}, boyut=list(self.vol.shape),
                               voksel_mm=[round(s, 4) for s in self.spacing])
            self.erase = np.zeros(self.vol.shape, bool)
            self.undo.clear()
            self.channels.clear()
            self.n_manual = 0
            self.mesh = self.med_mesh = self.med_key = self.last_mask = None
            self.entry = self.target = self.screw = None
            self.screws.clear()
            self.sundo.clear()
            self.scur = self.snapshot()
            self.labels = None
            self.table.setRowCount(0)
            self.stats.setText("")
            self.drop("result", "medulla", "screw", "screw_out", "entry", "saved")
            for ax, (lo, hi, _) in self.rng.items():
                n = self.vol.shape[ax]
                for s in (lo, hi):
                    s.blockSignals(True)
                    s.setRange(0, n - 1)
                lo.setValue(0)
                hi.setValue(n - 1)
                for s in (lo, hi):
                    s.blockSignals(False)
            sx, sy, sz = self.spacing
            txt = (f"{self.source.get('seri', '')}\n{self.vol.shape[2]} kesit, "
                   f"{self.vol.shape[0]} x {self.vol.shape[1]} piksel\n"
                   f"Voksel: {sx:.2f} x {sy:.2f} x {sz:.2f} mm").strip()
            problem = None
            if sz > 1.5:
                problem = (f"BT yüklendi ama kesit aralığı {sz:.1f} mm: ince yapılar (pedikül, iliak "
                           "kanat) basamaklı ve eksik çıkar. Varsa daha ince kesitli seriyi yükle.")
            if self.vol.max() < 300:
                problem = "Görüntüde kemik yoğunluğunda (300 HU üstü) değer yok; bu bir BT olmayabilir."
            self.info.setText(txt)
            self.ctx.setChecked(True)
            self.update_context(reset=True)
            self.update_box()
            if problem:
                self.warn(problem)
            else:
                self.tell("BT yüklendi. Gri görüntü kemiğin kaba halidir. Şimdi 'İleri'ye basıp "
                          "bölgeyi seç.")

        # ------------------------------------------------------------ önizleme
        def update_context(self, reset=False):
            if self.vol is None:
                return
            step = max(1, max(self.vol.shape) // 180)
            sub = self.vol[::step, ::step, ::step]
            grid = pv.ImageData(dimensions=sub.shape, spacing=tuple(np.array(self.spacing) * step))
            grid.point_data["hu"] = sub.flatten(order="F")
            m = grid.contour([float(self.thr.value())], scalars="hu")
            if m.n_points == 0:
                self.drop("context")
            else:
                a = self.plotter.add_mesh(m, color="lightgray", opacity=0.35, name="context",
                                          pickable=False, smooth_shading=True,
                                          reset_camera=False)
                a.SetVisibility(self.ctx.isChecked())
            if reset:
                self.set_view("front")

        def toggle_context(self, on):
            a = self.plotter.renderer.actors.get("context")
            if a is not None:
                a.SetVisibility(on)
            self.plotter.render()

        def crop(self):
            out = []
            for ax in range(3):
                lo, hi, _ = self.rng[ax]
                a, b = sorted((lo.value(), hi.value()))
                out += [a, b + 1]
            return out

        def update_box(self, *_):
            if self.vol is None:
                return
            c = self.crop()
            sp = self.spacing
            for ax in range(3):
                a, b = c[2 * ax], c[2 * ax + 1]
                self.rng[ax][2].setText(f"{(b - a) * sp[ax]:.0f} mm")
            bounds = (c[0] * sp[0], c[1] * sp[0], c[2] * sp[1], c[3] * sp[1],
                      c[4] * sp[2], c[5] * sp[2])
            self.plotter.add_mesh(pv.Box(bounds=bounds), style="wireframe", color="red",
                                  line_width=2, name="crop", pickable=False, reset_camera=False)
            self.plotter.renderer.actors["crop"].SetVisibility(self.step <= 2)

        def set_view(self, kind):
            if self.vol is None:
                return
            if self.mesh is not None:
                ctr = np.array(self.mesh.center)
                d = max(self.mesh.length, 1) * 2.2
            else:
                ext = np.array(self.vol.shape) * np.array(self.spacing)
                ctr, d = ext / 2, ext.max() * 2
            pos, up = {
                "front": ((ctr[0], ctr[1] - d, ctr[2]), (0, 0, 1)),
                "side": ((ctr[0] + d, ctr[1], ctr[2]), (0, 0, 1)),
                "top": ((ctr[0], ctr[1], ctr[2] + d), (0, -1, 0)),
            }[kind]
            self.plotter.camera_position = [pos, tuple(ctr), up]
            self.plotter.reset_camera_clipping_range()
            self.plotter.render()

        def refresh_result(self, *_):
            if self.mesh is None:
                return
            ghost = self.ghost.isChecked() or "medulla" in self.plotter.renderer.actors
            kw = dict(smooth_shading=True, name="result", specular=0.3,
                      opacity=0.45 if ghost else 1.0, reset_camera=False)
            if self.labels is not None and self.step == 2:
                o = [s.start for s in self.crop_box]
                m = self.mesh.copy()
                m["parca"] = vertex_labels(m, self.live_labels(), self.spacing, o) % 10
                self.plotter.add_mesh(m, scalars="parca", cmap="tab10", clim=(0, 9),
                                      show_scalar_bar=False, **kw)
            else:
                self.plotter.add_mesh(self.mesh, color="#efe6d0", **kw)

        # ------------------------------------------------------------ segmentasyon
        def process(self, *_, keep_view=False):
            if self.vol is None:
                return self.warn("Önce 1. adımdan BT yükle.")
            W.QApplication.setOverrideCursor(C.Qt.WaitCursor)
            try:
                x0, x1, y0, y1, z0, z1 = self.crop()
                box = (slice(x0, x1), slice(y0, y1), slice(z0, z1))
                self.busy("Kemik ayrılıyor, bekle...")
                mask = segment(self.vol[box], self.thr.value(), self.closing.value(),
                               self.opening.value(), self.fill.isChecked(), self.seal.value(),
                               self.erase[box], self.frac.value(), self.topn.value(), self.busy, self.strong.isChecked())
                if not mask.any():
                    return self.warn("Bu eşikte kutunun içinde kemik bulunamadı. Eşiği düşür veya "
                                     "2. adımda kırmızı kutuyu genişlet.")
                shift = (np.array([x0, y0, z0]) - PAD) * np.array(self.spacing)
                for p0, p1, r in self.channels:
                    sl, cyl = voxel_cylinder(mask.shape, self.spacing, p0 - shift, p1 - shift, r)
                    if sl is not None:
                        mask[sl] &= ~cyl
                if self.labels is not None:
                    if not (keep_view and self.labels.shape == mask.shape):
                        self.labels = None              # eşik/kutu değişti: parçalar geçersiz
                self.last_mask, self.crop_box = mask, box
                self.busy("Yüzey oluşturuluyor, bekle...")
                self.mesh = mask_to_mesh(mask, self.spacing, (x0, y0, z0), self.sigma.value(),
                                         self.smooth.value(), self.decim.value(), self.channels)
                if self.mesh is None:
                    return self.warn("Yüzey oluşturulamadı; gelişmiş ayarlardan yüzey yumuşatmayı azalt.")
                self.med_mesh = self.med_key = None
                self.drop("medulla")
                self.cinfo.setText("")
                self.refresh_result()
                self.ctx.setChecked(False)
                if not keep_view:
                    self.set_view("front")
                s = mesh_stats(self.mesh)
                b = s["boyut_mm"]
                self.stats.setText(f"MODEL\n{b[0]:.0f} x {b[1]:.0f} x {b[2]:.0f} mm\n" +
                                   (f"{s['hacim_cm3']} cm³\nBaskıya uygun ✔" if s["kapali"] else
                                    f"Açık kenar: {s['acik_kenar']} ✘"))
                self.update_cut_preview()
                self.update_screw()
                if not s["kapali"]:
                    self.warn("Model çıktı ama yüzeyde açıklık var; baskıda sorun olabilir. Gelişmiş "
                              "ayarlardan 'Kapama'yı 1 artırıp tekrar çıkar.")
                elif self.step == 2:
                    self.tell("Kemik hazır. Fazlalık varsa silgiyle temizle. Sonra soldan seç: "
                              "A sanal vida, B katı baskı, C vida testi baskısı.")
            except MemoryError:
                self.warn("Bilgisayarın belleği yetmedi. 2. adımda kırmızı kutuyu küçült.")
            except Exception as e:
                self.warn(f"İşlem hatası: {e}")
            finally:
                W.QApplication.restoreOverrideCursor()

        def params_key(self):
            return (self.cmode.isChecked(), self.cth.value(), self.chu.value())

        def build_medulla(self):
            """Medulla yüzeyini (gerekirse) hesaplar. Başarılıysa True."""
            if self.mesh is None:
                self.warn("Önce 3. adımda 'KEMİĞİ ÇIKAR'a bas.")
                return False
            if self.med_key == self.params_key() and self.med_mesh is not None:
                return True
            W.QApplication.setOverrideCursor(C.Qt.WaitCursor)
            try:
                self.busy("Korteks ve medulla ayrılıyor, bekle...")
                hu_mode = self.cmode.isChecked()
                med = medulla_mask(self.last_mask, self.spacing, self.cth.value(),
                                   self.vol[self.crop_box] if hu_mode else None,
                                   self.chu.value() if hu_mode else None)
                o = [s.start for s in self.crop_box]
                m = mask_to_mesh(med, self.spacing, o, min(self.sigma.value(), 0.5),
                                 self.smooth.value(), self.decim.value()) if med.any() else None
                if m is None or m.n_points == 0:
                    self.warn("Bu korteks kalınlığında içeride medulla kalmıyor. Kalınlığı azalt.")
                    return False
                self.med_mesh, self.med_key = m, self.params_key()
                vox = float(np.prod(self.spacing)) / 1000
                tot, mv = self.last_mask.sum() * vox, med.sum() * vox
                self.cort_stats = dict(toplam_cm3=round(tot, 2), medulla_cm3=round(mv, 2),
                                       korteks_cm3=round(tot - mv, 2),
                                       korteks_orani=round((tot - mv) / tot, 3))
                self.cinfo.setText(f"Korteks {tot - mv:.0f} cm³ (%{100 * (tot - mv) / tot:.0f}), "
                                   f"medulla {mv:.0f} cm³")
                return True
            except Exception as e:
                self.warn(f"Korteks / medulla hatası: {e}")
                return False
            finally:
                W.QApplication.restoreOverrideCursor()

        def preview_medulla(self):
            if self.build_medulla():
                self.plotter.add_mesh(self.med_mesh, color="#e5484d", smooth_shading=True,
                                      name="medulla", pickable=False, reset_camera=False)
                self.refresh_result()
                self.tell("Kırmızı kısım yumuşak basılacak medulla, saydam krem kısım sert korteks. "
                          "Korteks çok ince görünüyorsa kalınlığı artırıp tekrar önizle.")

        # ------------------------------------------------------------ P tuşu: silgi ve vida
        def set_pick(self, mode):
            self.pick_mode = mode
            for b, m in ((self.b_sphere, "kure"), (self.b_comp, "parca"),
                         (self.b_entry, "giris"), (self.b_target, "hedef")):
                b.setChecked(mode == m)
            if mode is None:
                self.show_cursor(None)
                return
            if self.mesh is None:
                self.pick_mode = None
                for b in (self.b_sphere, self.b_comp, self.b_entry, self.b_target):
                    b.setChecked(False)
                return self.warn("Önce 3. adımda 'KEMİĞİ ÇIKAR'a bas.")
            self.plotter.interactor.setFocus()
            self.tell({
                "kure": "SİLGİ AÇIK: fare kemiğin üstündeyken kırmızı küre görünür; tıklayınca kürenin içi "
                        "silinir. Modeli döndürmek için sol tuşu basılı tutup sürükle. Bitince düğmeyi kapat.",
                "parca": "PARÇA SİLME AÇIK: fareyi atmak istediğin kemiğin üstüne getir, tıkla. "
                         "Ona bağlı bütün parça silinir.",
                "giris": "① GİRİŞ: fareyi kemikte vidanın gireceği noktaya getir, tıkla.",
                "hedef": "② HEDEF: modeli çevir, fareyi vidanın ucunun gideceği yöndeki noktaya "
                         "getir, tıkla.",
            }[mode])

        # Nokta seçimi: fare kemiğin üstünde gezerken imleç (silgide kırmızı küre, vidada sarı nokta)
        # görünür; sürüklemeden SOL TIK (veya sağ tık, veya P tuşu) o noktayı seçer. Sol tuşla
        # sürüklemek her zamanki gibi modeli döndürür.
        def eventFilter(self, obj, ev):
            t = ev.type()
            view = self.plotter.interactor
            if t == C.QEvent.KeyPress and ev.key() == C.Qt.Key_P and not ev.isAutoRepeat():
                if self.pick_mode is not None and view.underMouse():
                    self.pick_at(view.mapFromGlobal(G.QCursor.pos()))
                    return True                      # tuşu tüket (kutucuğa 'p' yazılmasın)
            elif obj is view and self.pick_mode is not None:
                if t == C.QEvent.MouseButtonPress and ev.button() in (C.Qt.LeftButton, C.Qt.RightButton):
                    self.click_pos = ev.pos()
                elif t == C.QEvent.MouseButtonRelease and ev.button() in (C.Qt.LeftButton, C.Qt.RightButton):
                    if self.click_pos is not None and (ev.pos() - self.click_pos).manhattanLength() < 5:
                        self.pick_at(ev.pos())       # sürüklemeden tık = seç
                    self.click_pos = None
                elif t == C.QEvent.MouseMove:
                    self.hover_pos = ev.pos()
                    if ev.buttons() == C.Qt.NoButton and not self.hover_timer.isActive():
                        self.hover_timer.start(25)
                elif t == C.QEvent.Leave:
                    self.show_cursor(None)
            return False

        def surface_point(self, pos):
            """Pencere koordinatındaki (QPoint) noktanın altındaki kemik yüzeyi; yoksa None."""
            actor = self.plotter.renderer.actors.get("result")
            if self.mesh is None or actor is None:
                return None
            import vtk
            data = actor.GetMapper().GetInput()
            if self.pick_cache[0] is not data:       # hızlı arama yapısı, model değişince yenilenir
                loc = vtk.vtkStaticCellLocator()
                loc.SetDataSet(data)
                loc.BuildLocator()
                picker = vtk.vtkCellPicker()
                picker.SetTolerance(0.0005)
                picker.PickFromListOn()
                picker.AddPickList(actor)            # yalnızca kemik modeli seçilebilir
                picker.AddLocator(loc)
                self.pick_cache = (data, picker, loc)
            picker = self.pick_cache[1]
            view = self.plotter.interactor
            k = view.devicePixelRatioF()             # Windows ekran ölçeklemesi (%125, %150...)
            if not picker.Pick(pos.x() * k, (view.height() - 1 - pos.y()) * k, 0, self.plotter.renderer):
                return None
            return np.array(picker.GetPickPosition(), float)

        def update_hover(self):
            if self.pick_mode is None or self.working or self.hover_pos is None:
                return self.show_cursor(None)
            self.show_cursor(self.surface_point(self.hover_pos))

        def show_cursor(self, p):
            """Fare imleci: silgide silinecek hacmi gösteren kırmızı küre, diğerlerinde küçük nokta."""
            a = self.plotter.renderer.actors.get("cursor")
            if a is None:
                if p is None:
                    return
                a = self.plotter.add_mesh(pv.Sphere(radius=1.0, theta_resolution=24, phi_resolution=24),
                                          color="red", opacity=0.4, name="cursor", pickable=False,
                                          reset_camera=False, lighting=True)
            if p is None or self.pick_mode is None:
                if a.GetVisibility():
                    a.SetVisibility(False)
                    self.plotter.render()
                return
            kure = self.pick_mode == "kure"
            r = float(self.erad.value()) if kure else 1.5
            a.SetScale(r, r, r)
            a.SetPosition(*p)
            a.GetProperty().SetColor(*((1.0, 0.15, 0.15) if kure else (1.0, 0.9, 0.1)))
            a.GetProperty().SetOpacity(0.4 if kure else 1.0)
            a.SetVisibility(True)
            self.plotter.render()

        def pick_at(self, pos):
            if self.mesh is None or self.working or self.pick_mode is None:
                return
            p = self.surface_point(pos)
            if p is None:
                return self.warn("Fare kemiğin üstünde değildi. Fareyi kemiğin üstüne getirip tekrar tıkla.")
            C.QTimer.singleShot(0, lambda: self.handle_pick(p))

        def handle_pick(self, p):
            mode = self.pick_mode
            if mode is None or self.mesh is None or self.working:
                return
            self.working = True
            try:
                self._do_pick(mode, p)
            except Exception as e:
                log_error()
                self.warn(f"Bu nokta işlenemedi: {e}. Başka bir noktayı dene.")
            finally:
                self.working = False

        def _do_pick(self, mode, p):
            if mode == "giris":
                self.entry = p
                self.set_pick("hedef" if self.target is None else None)
                self.screw_changed()
            elif mode == "hedef":
                self.target = p
                if self.entry is not None:
                    self.slen.blockSignals(True)
                    self.slen.setValue(float(np.linalg.norm(self.target - self.entry)))
                    self.slen.blockSignals(False)
                self.set_pick(None)
                self.screw_changed()
            elif mode == "kure":
                self.erase_sphere(p)
            elif mode == "parca":
                self.erase_component(p)

        def push_erase(self, sl, add):
            self.undo.append(("sil", sl, self.erase[sl].copy()))
            self.undo = self.undo[-20:]
            self.erase[sl] |= add
            self.n_manual += 1
            mode = self.pick_mode
            self.process(keep_view=True)
            self.set_pick(mode)

        def erase_sphere(self, p):
            sl, cyl = voxel_cylinder(self.vol.shape, self.spacing, p, p + 1e-6, self.erad.value())
            if sl is not None:
                self.push_erase(sl, cyl)

        def erase_component(self, p):
            sp = np.array(self.spacing)
            o = np.array([s.start for s in self.crop_box])
            shape = np.array(self.vol.shape)
            lab = self.live_labels() if self.labels is not None else ndi.label(self.last_mask)[0]
            v = np.round(p / sp).astype(int) - o + PAD
            lo, hi = np.maximum(v - 3, 0), np.minimum(v + 4, lab.shape)
            vals = lab[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].ravel()
            vals = vals[vals > 0]
            if vals.size == 0:
                return
            k = np.bincount(vals).argmax()
            bb = ndi.find_objects(lab, max_label=k)[k - 1]
            comp = lab[bb] == k
            start = np.array([s.start for s in bb]) - PAD + o
            stop = np.array([s.stop for s in bb]) - PAD + o
            a, b = np.maximum(start, 0), np.minimum(stop, shape)
            comp = comp[tuple(slice(x - s, y - s) for x, y, s in zip(a, b, start))]
            self.push_erase(tuple(slice(x, y) for x, y in zip(a, b)), comp)

        def split(self):
            if self.mesh is None:
                return self.warn("Önce 'KEMİĞİ ÇIKAR'a bas.")
            W.QApplication.setOverrideCursor(C.Qt.WaitCursor)
            try:
                self.busy("Kemikler eklem aralıklarından ayrılıyor, bekle (büyük BT'de 1 dakikayı bulabilir)...")
                self.labels, n = split_bones(self.last_mask, self.vol[self.crop_box], self.spacing,
                                             self.thr.value(), self.sstr.value())
                self.ghost.setChecked(False)
                self.refresh_result()
                self.set_pick("parca")
                self.tell(f"{n} parça bulundu, her biri ayrı renkte. 'Parçayı komple sil' AÇIK: fareyi "
                          "istemediğin parçanın (ör. femur) üstüne getir, tıkla. Femur ile pelvis "
                          "aynı renkteyse 'Ayırma gücü'nü artırıp tekrar dene.")
            except MemoryError:
                self.warn("Bellek yetmedi. 2. adımda kırmızı kutuyu küçültüp tekrar dene.")
            finally:
                W.QApplication.restoreOverrideCursor()

        def auto_select(self):
            """Parçalara ayırma sonrası pelvisi otomatik seçer; femur, masa ve kopuk küçük parçaları siler."""
            if self.mesh is None:
                return self.warn("Önce 'KEMİĞİ ÇIKAR'a bas.")
            if self.labels is None:
                self.split()
                if self.labels is None:
                    return
            lab = self.live_labels()
            n = int(lab.max())
            keep = auto_pelvis(lab, n, self.spacing, alt_bas=True)   # hacim LPS'e çevrildi: z ayaktan başa
            sil = (~keep[lab]) & (lab > 0)
            if not sil.any():
                return self.tell("Silinecek parça bulunmadı.")
            o = np.array([s.start for s in self.crop_box])
            idx = np.argwhere(sil)
            a = np.maximum(idx.min(0) - PAD + o, 0)
            b = np.minimum(idx.max(0) + 1 - PAD + o, self.vol.shape)
            sub = sil[tuple(slice(x - oo + PAD, y - oo + PAD) for x, y, oo in zip(a, b, o))]
            self.push_erase(tuple(slice(x, y) for x, y in zip(a, b)), sub)
            mode = self.pick_mode
            self.process(keep_view=True)
            self.set_pick(mode)
            silinen = len(set(np.unique(lab[sil]).tolist()))
            self.tell(f"Otomatik seçim: {silinen} parça silindi "
                      "(femur, masa, kopuk parçalar). Yanlışsa 'Geri al'a bas.")

        def live_labels(self):
            """Parça etiketleri; silinmiş yerler 0."""
            return np.where(self.last_mask, self.labels, 0)

        def unsplit(self):
            self.labels = None
            self.refresh_result()
            self.tell()

        def undo_erase(self):
            if not self.undo:
                return self.tell("Geri alınacak bir silme yok.")
            item = self.undo.pop()
            if item[0] == "kanal":
                self.channels.pop()
            else:
                self.erase[item[1]] = item[2]
            self.n_manual = max(self.n_manual - 1, 0)
            self.process(keep_view=True)

        def reset_erase(self):
            if self.erase is not None:
                self.erase[:] = False
                self.channels.clear()
                self.undo.clear()
                self.n_manual = 0
                self.process(keep_view=True)

        # ------------------------------------------------------------ sanal vida
        def update_screw(self, *_):
            self.drop("screw", "screw_out", "entry")
            self.screw = None
            if self.mesh is None or self.entry is None:
                self.sres.setText("Henüz vida yok.")
                return
            self.plotter.add_mesh(pv.Sphere(radius=1.5, center=self.entry), color="yellow",
                                  name="entry", pickable=False, reset_camera=False)
            if self.target is None or np.linalg.norm(self.target - self.entry) < 1:
                self.sres.setText("Giriş seçildi (sarı nokta). Şimdi hedefi seç.")
                return
            L, dia = self.slen.value(), self.sdia.value()
            if _PROBE[0] is not self.mesh:
                self.busy("Vida hesabı için model hazırlanıyor (yalnızca ilk vidada), bekle...")
            r = analyze_screw(self.mesh, self.entry, self.target - self.entry, L, dia)
            r.update(giris=self.entry.copy())
            self.screw = r
            color = {"KEMİK İÇİNDE": "#27ae60", "KORTEKSİ İNCELTİYOR": "#f2994a"}.get(r["durum"], "#e5484d")
            cyl = pv.Cylinder(center=self.entry + r["yon"] * L / 2, direction=r["yon"],
                              radius=dia / 2, height=L, resolution=24)
            self.plotter.add_mesh(cyl, color=color, name="screw", pickable=False, reset_camera=False)
            out = r["disari"]
            if out.any():
                tt = r["t"][out]
                tt = tt[:: max(1, len(tt) // 40)]          # en çok ~40 işaret topu
                balls = pv.merge([pv.Sphere(radius=dia / 2 + 0.6, center=self.entry + t * r["yon"],
                                            theta_resolution=12, phi_resolution=12) for t in tt])
                self.plotter.add_mesh(balls, color="#e5484d", name="screw_out", pickable=False,
                                      reset_camera=False)
            txt = f"<span style='font-size:16px; font-weight:bold; color:{color}'>{r['durum']}</span><br>"
            if r["durum"] != "KEMİĞE GİRMİYOR":
                if not np.isnan(r["min_mesafe"]):
                    txt += f"En ince kalan kemik: <b>{r['min_mesafe']:.1f} mm</b><br>"
                if out.any():
                    txt += (f"Sorun girişten {r['ihlal_baslangic']:.0f} mm sonra başlıyor "
                            f"({r['ihlal_mm']:.0f} mm boyunca)<br>")
            txt += (f"Açı: sagitalden {r['aksiyel_aci']:.0f}°, kraniokaudal "
                    f"{r['kraniokaudal_aci']:+.0f}°")
            self.sres.setText(txt)
            self.ghost.setChecked(True)
            self.tell({
                "KEMİK İÇİNDE": "Vida tamamen kemik içinde. Boyu veya çapı değiştirip tekrar "
                                "bakabilir, 'Listeye ekle' ile kaydedebilirsin.",
                "KORTEKSİ İNCELTİYOR": "Vidanın dişi kortekse taşıyor (turuncu). Açıyı değiştirmek için "
                                       "hedefi yeniden seç veya çapı küçült.",
                "DIŞARI ÇIKIYOR": "Vida kemikten çıkıyor: kırmızı toplar çıktığı yeri gösterir. Hedefi "
                                  "karşı kortekse koyduysan boyu 2-3 mm kısalt; değilse hedefi yeniden seç.",
                "KEMİĞE GİRMİYOR": "Vida kemiğe girmiyor: yön ters olabilir. 'Ters çevir'e bas veya "
                                   "noktaları yeniden seç.",
            }[r["durum"]], warn=r["durum"] in ("DIŞARI ÇIKIYOR", "KEMİĞE GİRMİYOR"))

        # --- vida: geri alma. Her değişiklikten sonra commit() çağrılır.
        def snapshot(self):
            return (None if self.entry is None else self.entry.copy(),
                    None if self.target is None else self.target.copy(),
                    self.slen.value(), self.sdia.value(), list(self.screws), len(self.channels))

        def commit(self):
            new = self.snapshot()
            if self.scur is not None:
                self.sundo.append(self.scur)
                self.sundo = self.sundo[-200:]
            self.scur = new

        def undo_screw(self):
            if not self.sundo:
                return self.tell("Geri alınacak bir vida işlemi yok.")
            e, t, L, dia, screws, nch = self.sundo.pop()
            self.entry, self.target, self.screws = e, t, list(screws)
            for sp_, v in ((self.slen, L), (self.sdia, dia)):
                sp_.blockSignals(True)
                sp_.setValue(v)
                sp_.blockSignals(False)
            self.fill_table()
            self.scur = self.snapshot()
            if nch < len(self.channels):          # açılmış kılavuz deliği geri al
                del self.channels[nch:]
                self.undo = [u for u in self.undo if u[0] != "kanal"] + [("kanal",)] * nch
                self.scur = (e, t, L, dia, list(screws), nch)
                self.process(keep_view=True)      # içinde update_screw çağrılır
            else:
                self.update_screw()
            self.draw_saved()

        def screw_changed(self, *_):
            self.update_screw()
            self.commit()

        def need_screw(self):
            if self.entry is None or self.target is None:
                self.warn("Önce ① giriş ve ② hedef noktasını seçip bir vida oluştur.")
                return False
            return True

        def move_screw(self, d=None, along=None):
            """Vidayı yönünü bozmadan kaydırır. d: mm (hasta eksenleri), along: ekseni boyunca mm."""
            if not self.need_screw():
                return
            u = self.target - self.entry
            shift = np.asarray(d, float) if d is not None else u / np.linalg.norm(u) * along
            self.entry = self.entry + shift
            self.target = self.target + shift
            self.screw_changed()

        def turn_screw(self, axial=0, cc=0):
            """Vidayı giriş noktası sabit kalacak şekilde döndürür (derece)."""
            if not self.need_screw():
                return
            u = self.target - self.entry
            if axial:
                u = rotate_about(u, [0, 0, 1], axial)
            if cc:
                ax = np.cross(u, [0, 0, 1.0])
                if np.linalg.norm(ax) < 1e-6:
                    ax = np.array([1.0, 0, 0])
                u = rotate_about(u, ax, cc)
            self.target = self.entry + u
            self.screw_changed()

        def flip_screw(self):
            if self.need_screw():
                self.entry, self.target = self.target, self.entry
                self.screw_changed()

        def clear_screw(self):
            self.entry = self.target = None
            self.screw_changed()
            if self.mesh is not None:
                self.set_pick("giris")

        def fill_table(self):
            self.table.setRowCount(0)
            for r in self.screws:
                row = self.table.rowCount()
                self.table.insertRow(row)
                mm = "-" if np.isnan(r["min_mesafe"]) else f"{r['min_mesafe']:.1f} mm"
                for c, v in enumerate((r["ad"], f"{r['cap']:.1f} x {r['uzunluk']:.0f}", r["durum"], mm)):
                    self.table.setItem(row, c, W.QTableWidgetItem(v))

        def draw_saved(self):
            """Listedeki vidaları mavi gösterir."""
            self.drop("saved")
            if not self.screws:
                return
            cyl = pv.merge([pv.Cylinder(center=r["giris"] + r["yon"] * r["uzunluk"] / 2,
                                        direction=r["yon"], radius=r["cap"] / 2, height=r["uzunluk"],
                                        resolution=16).triangulate() for r in self.screws])
            self.plotter.add_mesh(cyl, color="#4f9cf9", name="saved", pickable=False,
                                  reset_camera=False)

        def edit_screw(self):
            row = self.table.currentRow()
            if row < 0:
                return self.warn("Önce listeden düzenlemek istediğin vidaya tıkla.")
            r = self.screws.pop(row)
            self.entry = r["giris"].copy()
            self.target = self.entry + r["yon"] * r["uzunluk"]
            for sp_, v in ((self.slen, r["uzunluk"]), (self.sdia, r["cap"])):
                sp_.blockSignals(True)
                sp_.setValue(v)
                sp_.blockSignals(False)
            self.sname.setText(r["ad"])
            self.fill_table()
            self.draw_saved()
            self.screw_changed()
            self.tell(f"'{r['ad']}' düzenleme için açıldı. Değiştir, sonra tekrar '＋ Listeye ekle'ye bas.")

        def save_screw(self):
            if self.screw is None:
                return self.warn("Önce giriş ve hedef noktasını seçip bir vida oluştur.")
            r = dict(self.screw, ad=self.sname.text())
            self.screws.append(r)
            self.fill_table()
            self.sname.setText(f"Vida {len(self.screws) + 1}")
            self.entry = self.target = None       # kayıtlı vida mavi kalır, yenisine yer açılır
            self.update_screw()
            self.draw_saved()
            self.commit()
            self.set_pick("giris")
            self.tell("Vida listeye eklendi (mavi). Yeni vida için giriş noktasını seç; eklediğini "
                      "değiştirmek için listede tıkla ve 'Seçileni düzenle'ye bas.")

        def delete_screw(self):
            row = self.table.currentRow()
            if row >= 0:
                self.screws.pop(row)
                self.fill_table()
                self.draw_saved()
                self.commit()

        def screw_rows(self):
            rows = []
            for r in self.screws:
                g, u = r["giris"], r["yon"]
                rows.append(dict(
                    ad=r["ad"], cap_mm=r["cap"], boy_mm=round(r["uzunluk"], 1), sonuc=r["durum"],
                    min_kalan_kemik_mm=None if np.isnan(r["min_mesafe"]) else round(r["min_mesafe"], 2),
                    ihlal_uzunlugu_mm=round(r["ihlal_mm"], 2),
                    ihlal_baslangic_mm=None if np.isnan(r["ihlal_baslangic"]) else round(r["ihlal_baslangic"], 1),
                    aksiyel_aci_derece=round(r["aksiyel_aci"], 1),
                    kraniokaudal_aci_derece=round(r["kraniokaudal_aci"], 1),
                    giris_x=round(g[0], 2), giris_y=round(g[1], 2), giris_z=round(g[2], 2),
                    yon_x=round(u[0], 4), yon_y=round(u[1], 4), yon_z=round(u[2], 4)))
            return rows

        def save_csv(self):
            if not self.screws:
                return self.warn("Listede vida yok. Önce '＋ Listeye ekle'ye bas.")
            path, _ = W.QFileDialog.getSaveFileName(self, "CSV kaydet", "vidalar.csv", "CSV (*.csv)")
            if not path:
                return
            rows = self.screw_rows()
            with open(path, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter=";")
                w.writeheader()
                w.writerows(rows)
            self.tell(f"Vida listesi kaydedildi: {path}")

        def drill_channel(self):
            if self.screw is None:
                return self.warn("Önce giriş ve hedef noktasını seçip bir vida oluştur.")
            u = self.screw["yon"]
            p0 = self.entry - u * 4.0   # yüzeyden dışarı taşsın ki delik açık çıksın
            p1 = self.entry + u * self.screw["uzunluk"]
            self.channels.append((p0, p1, self.pdia.value() / 2))
            self.undo.append(("kanal",))
            self.entry = self.target = None   # yol artık delik; vida analizi anlamsız olur
            self.process(keep_view=True)
            self.commit()
            self.tell("Kılavuz delik modele açıldı; B veya C'den kaydedince baskıda delik çıkar.")

        # ------------------------------------------------------------ dışa aktarım
        def active_opts(self):
            return {4: self.opt_solid, 5: self.opt_soft}.get(self.step)

        def fit_scale(self, opt):
            """Modeli bölmeden tablaya sığdıran en büyük ölçeği bulur ve ölçek kutusuna yazar."""
            if self.mesh is None:
                return self.warn("Önce 3. adımda 'KEMİĞİ ÇIKAR'a bas.")
            b = self.mesh.bounds
            dx, dy, dz = b[1] - b[0], b[3] - b[2], b[5] - b[4]
            pay = 5.0                                   # kenarlarda brim için boşluk (mm)
            k = min((opt.bed.value() - 2 * pay) / max(dx, dy), (opt.bedz.value() - pay) / dz)
            pct = int(np.floor(min(k, 4.0) * 100))
            opt.split.setChecked(False)
            opt.scale.setValue(pct)
            self.tell(f"Ölçek %{pct} yapıldı: model {dx * pct / 100:.0f} x {dy * pct / 100:.0f} x "
                      f"{dz * pct / 100:.0f} mm olacak ve tek parça sığar (gerçek boyutu {dx:.0f} x {dy:.0f} "
                      f"x {dz:.0f} mm). Şimdi kaydet. Vida denemesi için gerçek boyut gerekir; bu ölçek "
                      "anatomi gösterimi içindir.")

        def cut_positions(self, opt):
            ax = opt.axis.currentIndex()
            b = self.mesh.bounds
            lo, hi = b[2 * ax], b[2 * ax + 1]
            k = opt.parts.value()
            if k == 2:
                return ax, [lo + (hi - lo) * opt.pos.value() / 100]
            return ax, [lo + (hi - lo) * i / k for i in range(1, k)]

        def update_cut_preview(self, *_):
            self.drop(*[f"cut{i}" for i in range(4)])
            opt = self.active_opts()
            if self.mesh is None or opt is None or not opt.split.isChecked():
                return
            ax, pos = self.cut_positions(opt)
            n = np.zeros(3)
            n[ax] = 1
            c = np.array(self.mesh.center)
            size = self.mesh.length * 1.1
            for i, p in enumerate(pos):
                ctr = c.copy()
                ctr[ax] = p
                self.plotter.add_mesh(pv.Plane(center=ctr, direction=n, i_size=size, j_size=size),
                                      color="cyan", opacity=0.3, name=f"cut{i}", pickable=False,
                                      reset_camera=False)
            self.tell("Mavi düzlem kesim yeridir. Her parça kesit yüzeyi tablaya gelecek şekilde "
                      "ayrı dosya olarak kaydedilir.")

        def export(self, pname, opt):
            if self.mesh is None:
                return self.warn("Önce 3. adımda 'KEMİĞİ ÇIKAR'a bas.")
            wanted = PROFILES[pname]["outputs"]
            if ("korteks" in wanted or "medulla" in wanted) and not self.build_medulla():
                return
            path, _ = W.QFileDialog.getSaveFileName(
                self, "Nereye kaydedeyim? (dosya adına ekler otomatik gelir)", "pelvis.stl",
                "STL (*.stl);;OBJ (*.obj);;PLY (*.ply)")
            if not path:
                return
            base, ext = os.path.splitext(path)
            ext = ext.lower().lstrip(".") if ext.lower() in (".stl", ".obj", ".ply") else "stl"
            W.QApplication.setOverrideCursor(C.Qt.WaitCursor)
            try:
                self.busy("Kaydediliyor, bekle...")
                sc = opt.scale.value() / 100.0
                meshes = {"kati": self.mesh}
                if "korteks" in wanted:
                    meshes["korteks"] = shell_mesh(self.mesh, self.med_mesh)
                if "medulla" in wanted:
                    meshes["medulla"] = self.med_mesh
                meshes = {k: m.copy() for k, m in meshes.items()}
                for m in meshes.values():
                    m.points = m.points * sc
                if opt.split.isChecked():
                    ax, pos = self.cut_positions(opt)
                    parts = split_parts(meshes, "kati", ax, [p * sc for p in pos])
                else:
                    b = meshes["kati"].bounds
                    t = np.array([-(b[0] + b[1]) / 2, -(b[2] + b[3]) / 2, -b[4]])
                    for m in meshes.values():
                        m.points = m.points + t
                    parts = [meshes]
                lines, files, all_fit, all_closed = [], [], True, True
                for i, part in enumerate(parts):
                    b = part["kati"].bounds
                    dx, dy, dz = b[1] - b[0], b[3] - b[2], b[5] - b[4]
                    fits = max(dx, dy) <= opt.bed.value() and dz <= opt.bedz.value()
                    all_fit &= fits
                    tag = f"_parca{i + 1}" if len(parts) > 1 else ""
                    lines.append(f"{'Parça ' + str(i + 1) if tag else 'Model'}: {dx:.0f} x {dy:.0f} x "
                                 f"{dz:.0f} mm, " + ("TABLAYA SIĞAR" if fits else "TABLAYA SIĞMAZ"))
                    for k in wanted:
                        if k not in part:
                            continue
                        out = f"{base}{tag}_{k}.{ext}"
                        part[k].save(out)
                        s = mesh_stats(part[k])
                        all_closed &= s["kapali"]
                        files.append(dict(dosya=os.path.basename(out), **s))
                        lines.append(f"   {os.path.basename(out)}: " +
                                     ("kapalı mesh" if s["kapali"] else f"{s['acik_kenar']} AÇIK KENAR"))
                with open(base + "_baski_ayarlari.txt", "w", encoding="utf-8") as f:
                    f.write(PROFILES[pname]["text"] + "\n")
                    if "korteks" in wanted:
                        f.write(f"\nKorteks kalınlığı (model, ölçek sonrası): "
                                f"{self.cth.value() * sc:.2f} mm\n")
                    f.write(GENEL_NOT + "\n" + "\n".join(lines) + "\n")
                with open(base + "_parametreler.json", "w", encoding="utf-8") as f:
                    json.dump(self.method_record(pname, sc, files), f, ensure_ascii=False, indent=2)
                self.last_export = lines
                names = ", ".join(d["dosya"] for d in files)
                if not all_fit:
                    self.warn(f"Kaydedildi ({names}) ama tablaya SIĞMIYOR. " +
                              ("Parça sayısını artır, kesim yönünü değiştir veya ölçeği küçült, "
                               if opt.split.isChecked() else
                               "'Tablaya sığmıyorsa parçalara böl'ü işaretle veya ölçeği küçült, ") +
                              "sonra tekrar kaydet.")
                elif not all_closed:
                    self.warn(f"Kaydedildi ({names}) ama yüzeyde açıklık var; slicer hata verebilir. "
                              "3. adımda 'Kapama'yı artırıp tekrar dene.")
                else:
                    self.tell(f"Kaydedildi: {names}. Tablaya sığıyor. Yanına slicer ayarları (.txt) ve "
                              "parametre kaydı (.json) da yazıldı. Şimdi STL'yi slicer'da aç.")
            except Exception as e:
                self.warn(f"Kaydetme hatası: {e}")
            finally:
                W.QApplication.restoreOverrideCursor()

        def method_record(self, pname, sc, files):
            """Yöntem bölümü için tekrarlanabilirlik kaydı (hasta kimliği içermez)."""
            box = self.crop_box
            sp = self.spacing
            rec = dict(
                yazilim=f"bt_kemik_3d.py v{SURUM}",
                tarih=datetime.datetime.now().isoformat(timespec="seconds"),
                kutuphaneler=dict(python=sys.version.split()[0], numpy=np.__version__,
                                  pyvista=pv.__version__, SimpleITK=sitk.Version_VersionString()),
                goruntu=self.source, bolge=self.mode.currentText(),
                kesim_kutusu_voksel=[[s.start, s.stop] for s in box],
                kesim_kutusu_mm=[round((s.stop - s.start) * p, 1) for s, p in zip(box, sp)],
                segmentasyon=dict(
                    esik_HU=self.thr.value(), kapama_voksel=self.closing.value(),
                    acma_voksel=self.opening.value(), ic_bosluk_doldurma=self.fill.isChecked(),
                    guclu_doldurma=self.strong.isChecked(),
                    delik_toleransi_voksel=self.seal.value(),
                    kucuk_parca_esigi_yuzde=self.frac.value(), en_buyuk_n_parca=self.topn.value(),
                    elle_silme_sayisi=self.n_manual,
                    kilavuz_kanallari=[dict(cap_mm=round(2 * r, 2),
                                            boy_mm=round(float(np.linalg.norm(p1 - p0)), 1))
                                       for p0, p1, r in self.channels]),
                yuzey=dict(gauss_sigma_mm=self.sigma.value(), taubin_iterasyon=self.smooth.value(),
                           ucgen_azaltma_yuzde=self.decim.value(),
                           yontem="marching cubes (scikit-image), izodeğer 0,5"),
                model=mesh_stats(self.mesh), baski_profili=pname, olcek=sc, dosyalar=files,
                vidalar=self.screw_rows())
            if "korteks" in PROFILES[pname]["outputs"] or "medulla" in PROFILES[pname]["outputs"]:
                rec["korteks_medulla"] = dict(
                    yontem="HU eşiği + en az kalınlık" if self.cmode.isChecked() else "sabit kalınlık",
                    kalinlik_mm=self.cth.value(),
                    kortikal_HU=self.chu.value() if self.cmode.isChecked() else None,
                    **self.cort_stats)
            return rec

    app = W.QApplication.instance() or W.QApplication(sys.argv)
    app.setStyle("Fusion")
    win = App()

    def hook(etype, value, tb):   # PyQt beklenmeyen hatada programı kapatır; bunun yerine göster
        log_error("".join(traceback.format_exception(etype, value, tb)))
        try:
            W.QApplication.restoreOverrideCursor()
            win.working = False
            win.warn(f"Beklenmeyen hata: {value}. Program açık kaldı; ayrıntı bt_kemik_3d_hata.txt "
                     "dosyasında.")
        except Exception:
            pass
    sys.excepthook = hook
    win.show()
    return app, win


if __name__ == "__main__":
    _app, _win = run_gui()
    sys.exit(_app.exec_())
