# IRSTD_Combined_512 metadata

This directory publishes the fixed split, source provenance, annotations, and
validation reports used by the single-frame comparison. Image and mask pixels
are intentionally excluded from Git.

Paths in `manifest.csv` and the JSON/YAML reports are dataset-relative and do
not expose paths from the machine on which the dataset was assembled.

The complete dataset archive, including its own full-file SHA-256 manifest,
will be distributed separately through the Baidu Netdisk link documented in
`docs/data_distribution.md`. The local `checksums.sha256` generated for the
unpublished archive is intentionally ignored by Git because it enumerates
files that are not part of this repository.
