# SAM-CAP checkpoints

The pruned trainable-weight checkpoints are:

| Dataset | Pruned filename | Tensors | Trainable parameters |
|---|---|---:|---:|
| DViSal | `samcap_dvisal_pruned.pt` | 687 | 18,098,910 |
| RDVS | `samcap_rdvs_pruned.pt` | 687 | 18,098,910 |
| ViDSOD-100 | `samcap_vidsod100_pruned.pt` | 687 | 18,098,910 |

The original checkpoints contain 699 tensors and 18,541,665 trainable parameters
(18.542M rounded). Pruning removes exactly 12 `aux_mixers.*` tensors containing
442,755 parameters from the unused auxiliary multi-scale prediction heads. Every
other key, shape, and tensor value is unchanged. The resulting 18,098,910
parameters retain the CMH/MF/PQP/FPN and native-memory inference path.

The official SAM2.1 Hiera Large base checkpoint is loaded separately by
`inference.py`.

Example RDVS inference:

```bash
python inference.py \
    --data_prefix /path/to/datasets \
    --sam2_ckpt ./sam2.1_hiera_large.pt \
    --load_path checkpoints/samcap_rdvs_pruned.pt \
    --output_root outputs/RDVS
```

Checkpoint files are intentionally excluded from Git. `PRUNED_SHA256SUMS` records
hashes for the pruned checkpoints. The original `SHA256SUMS` file and original
checkpoints are retained unchanged.

## Reproduction verification

The original and pruned checkpoints were evaluated independently on the full test
sets. They produced byte-identical prediction PNGs for every frame and the same
metrics (rounding shown here):

| Dataset | Frames | E-measure | S-measure | F-measure | MAE |
|---|---:|---:|---:|---:|---:|
| DViSal | 3,557 | 0.9472 | 0.8911 | 0.8852 | 0.0282 |
| RDVS | 1,879 | 0.9534 | 0.9115 | 0.8844 | 0.0230 |
| ViDSOD-100 | 3,766 | 0.9537 | 0.9299 | 0.9043 | 0.0162 |

These values reproduce the rounded results in the paper. A one-epoch training
smoke test also produced 687 finite trainable tensors without `aux_mixers.*`.
