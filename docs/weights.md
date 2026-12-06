# External weights

No model binary is committed to this repository.

## Single-frame benchmark

Only SAM-SPL requires generic pretraining. Download the official SAM2.1
Hiera-Tiny checkpoint as `sam2.1_hiera_tiny.pt` and verify:

```text
SHA-256: 7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69
```

Place it at:

```text
models/sam_spl/sam_spl/sam2_ckpt/sam2.1_hiera_tiny.pt
```

The SAM trunk is frozen. All self-prompt, interaction, fusion, and decoder
modules are newly initialized. IRSTD-trained checkpoints are forbidden.

## FLIR preprocessing study

The FLIR detector scripts expect generic or source-task initialization under
`weights/`. Filenames are referenced by the scripts, but binaries must be
obtained from the corresponding official detector projects. A future release
manifest will add download URLs and SHA-256 values after redistribution and
version checks are complete.
