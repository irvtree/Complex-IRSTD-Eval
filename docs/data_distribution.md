# Dataset distribution

Dataset images are intentionally excluded from Git history.

## IRSTD_Combined_512

The fixed benchmark combines IRDST, IRSTD-1K, NUDT-SIRST, and SIRST-v2. It
contains 4,652 images: 3,271 training images and 1,381 evaluation images. All
images and binary masks are 512 x 512. Exact sample identities, source mapping,
fixed splits, annotations, and checksums are in
`dataset_metadata/irstd_combined_512`.

The dataset archive will be released through Baidu Netdisk:

- Download: [coming soon](https://pan.baidu.com/s/PLACEHOLDER_IRSTD)
- Extraction code: `XXXX`

The link and extraction code are placeholders and will be replaced after the
archive is finalized. Until then, users can rebuild the dataset from locally
obtained source datasets with
`tools/prepare_irstd_combined.py` and `tools/resize_irstd_combined.py`.

## FLIR ADAS

The cleaned FLIR ADAS v2 dataset used by the high-dynamic-range preprocessing
experiments will also be released through Baidu Netdisk:

- Download: [coming soon](https://pan.baidu.com/s/PLACEHOLDER_FLIR)
- Extraction code: `XXXX`

The link and extraction code are placeholders. Generated preprocessing domains
are not stored in the repository and can be reproduced with
`tools/prepare_flir_raw_variant.py` and
`tools/prepare_flir_matched_variant.py`. Validation and category-mapping
summaries are retained under `dataset_metadata/flir_adas`.
