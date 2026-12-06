# Dataset distribution

Dataset images are intentionally excluded from Git history.

## IRSTD_Combined_512

The fixed benchmark combines IRDST, IRSTD-1K, NUDT-SIRST, and SIRST-v2. It
contains 4,652 images: 3,271 training images and 1,381 evaluation images. All
images and binary masks are 512 x 512. Exact sample identities, source mapping,
fixed splits, annotations, and checksums are in
`dataset_metadata/irstd_combined_512`.

The dataset archive will be released through Baidu Netdisk:

- Download: [https://pan.baidu.com/s/PLACEHOLDER](https://pan.baidu.com/s/PLACEHOLDER)
- Extraction code: `XXXX`

The link and extraction code are placeholders and will be replaced after the
archive is finalized. Until then, users can rebuild the dataset from locally
obtained source datasets with
`tools/prepare_irstd_combined.py` and `tools/resize_irstd_combined.py`.

## FLIR ADAS

FLIR images and generated preprocessing domains are not stored in the
repository. Users obtain the source dataset through its official channel and
run `tools/prepare_flir.py`, followed by the raw or matched-domain preparation
script. Small validation and category-mapping summaries are retained under
`dataset_metadata/flir_adas`.
