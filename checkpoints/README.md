# SAM-CAP checkpoints

Place the released trainable-weight checkpoints in this directory:

| Dataset | Expected filename |
|---|---|
| DViSal | `samcap_dvisal.pt` |
| RDVS | `samcap_rdvs.pt` |
| ViDSOD-100 | `samcap_vidsod100.pt` |

Each checkpoint contains 18.542M trainable parameters (699 tensors). The official
SAM2.1 Hiera Large base checkpoint is loaded separately by `inference.py`.

Example RDVS inference:

```bash
python inference.py \
    --data_prefix /path/to/datasets \
    --sam2_ckpt ./sam2.1_hiera_large.pt \
    --load_path checkpoints/samcap_rdvs.pt \
    --output_root outputs/RDVS
```

Checkpoint files are intentionally excluded from Git. Public download links will
be added to the main README. `SHA256SUMS` records the hashes of the local release
copies.
