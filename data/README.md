# Data

This directory contains dataset descriptions, fixed split metadata, and data
preparation tools. Image and mask archives are distributed separately.

## IRSTD_Combined_512

The unified single-frame dataset combines IRDST, IRSTD-1K, NUDT-SIRST, and
SIRST-v2. It contains 4,652 images: 3,271 for training and 1,381 for evaluation.
All images and binary masks are 512 × 512.

- Download: [Baidu Netdisk — coming soon](https://pan.baidu.com/s/PLACEHOLDER_IRSTD)
- Extraction code: `XXXX`
- Fixed split and annotations: [`metadata/irstd_combined_512`](metadata/irstd_combined_512)

Expected location after extraction:

```text
data/IRSTD_Combined_512/
├── images/{train,val}/
├── masks/{train,val}/
├── splits/{train,val}.txt
├── manifest.csv
├── validation_report.json
└── checksums.sha256
```

To rebuild it from locally obtained source datasets:

```bash
python data/tools/prepare_irstd_combined.py
python data/tools/resize_irstd_combined.py
```

## Cleaned FLIR ADAS v2

- Download: [Baidu Netdisk — coming soon](https://pan.baidu.com/s/PLACEHOLDER_FLIR)
- Extraction code: `XXXX`
- Validation metadata: [`metadata/flir_adas`](metadata/flir_adas)

Expected location after extraction:

```text
data/FLIR_ADAS/
├── raw/
│   ├── images_thermal_train/{analyticsData,data}/
│   ├── images_thermal_val/{analyticsData,data}/
│   └── annotations/
├── processed/
├── derived/
└── matched/
```

Prepare the common three-class layout with:

```bash
python data/tools/prepare_flir.py --classes person bike car
```

Set `IRSTD_DATA_ROOT` or `FLIR_DATA_ROOT` when the extracted datasets are stored
elsewhere.
