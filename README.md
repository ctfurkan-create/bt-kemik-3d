# bt-kemik-3d

[![DOI](https://zenodo.org/badge/github/1495329281.svg)](https://doi.org/10.5281/zenodo.25178034)

A small desktop program that turns a pelvic CT scan (DICOM or NIfTI) into a
print-ready 3D bone model (STL), and the scripts used to validate it on an
open dataset.

> **Research and education use only.** This software is not a medical device,
> has no regulatory clearance, and must not be used on its own for diagnosis
> or for clinical decisions. Every model must be checked visually against the
> CT before use.

## Associated paper

Akbaş F. Classical image processing versus deep learning for pelvic bone
segmentation from computed tomography before 3D printing: a comparative
validation study on an open dataset. Manuscript submitted for publication, 2026.

The paper compares this program with two simple threshold methods and
TotalSegmentator on 83 test scans of the CTPelvic1K CLINIC subset. All numbers
in the paper can be reproduced with the scripts and per-case results in this
repository.

## How to cite

If you use this software, please cite the paper above and the archived
version of the software:

Akbaş F. bt-kemik-3d, version 4.0 [software]. Zenodo, 2026. https://doi.org/10.5281/zenodo.25178035

The DOI above points to version 4.0, which was used in the paper. The badge at the top
points to the latest version.

## What is in this repository

| File | Purpose |
|---|---|
| `bt_kemik_3d.py` | The program (graphical interface). Classical image-processing pipeline: threshold, filling, bone separation, automatic pelvis selection, surface mesh, STL export. |
| `dogrulama.py` | Batch validation of the classical pipeline against reference masks. |
| `karsilastirma.py` | Comparison methods: threshold only, threshold + largest component, TotalSegmentator. |
| `kemik_analiz.py` | Error broken down by bone (sacrum, hip bones, lumbar spine). |
| `sakrum_kontrol.py` | Why bone is missed: share of bone below the threshold and how much of it the filling step recovers. |
| `analiz/` | Per-case results (CSV) reported in the paper, and the scripts that produce the statistics and figures from them. |

The interface and the script messages are in Turkish.

## Installation

Python 3.11 is recommended.

```
pip install -r requirements.txt
python bt_kemik_3d.py
```

TotalSegmentator is needed only for the comparison script.

## Reproducing the validation

1. Download the CLINIC subset (dataset6, 103 CT scans with masks) of
   CTPelvic1K from Zenodo: https://doi.org/10.5281/zenodo.4588403
   The CT data are **not** included in this repository.
2. Run (the first 20 cases were used for tuning; the remaining 83 are the test set):

```
python dogrulama.py     --klasor <data folder> --atla 20 --cikti test_sonuc.csv
python karsilastirma.py --klasor <data folder> --atla 20 --yontem esik,esik_buyuk --cikti karsi_esik.csv
python karsilastirma.py --klasor <data folder> --atla 20 --yontem ts --cikti karsi_ts.csv
python kemik_analiz.py  --klasor <data folder> --atla 20 --cikti kemik_test.csv
python sakrum_kontrol.py --klasor <data folder> --atla 20 --cikti sakrum_kontrol.csv
```

`sakrum_kontrol.py` uses the masks saved by `kemik_analiz.py`, so run it last.

3. Statistics and figures. The per-case CSV files used in the paper are already in `analiz/`:

```
cd analiz
python 1_dogruluk_ve_sekiller.py    # accuracy, volume agreement, Figures 2 and 3
python 2_karsilastirma_sekli.py     # Figure 4
python 3_guven_araliklari.py        # confidence intervals, effect sizes, Holm adjustment
python 4_kemige_gore.py             # analysis by bone
python 5_sakrum.py                  # sacrum analysis
```

Results in the paper were produced with program version 4.0 and
TotalSegmentator 2.18.0 on a laptop without a GPU.

## Dataset

Liu P, Han H, Du Y, et al. Deep learning to segment pelvic bones: large-scale
CT datasets and baseline models. Int J Comput Assist Radiol Surg.
2021;16(5):749-756.

## Use of AI tools

The software and the analysis scripts were developed with the assistance of a
generative AI tool (Claude, Anthropic). The author tested the code and is
responsible for it.

## Licence

GNU General Public License v3.0 (see `LICENSE`).

## Contact

Furkan Akbaş, MD - ORCID 0000-0002-9631-7875
