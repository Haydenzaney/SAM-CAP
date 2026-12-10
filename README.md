# SAM-CAP

> **SAM-CAP: Segment Anything Model with Cross-Modal Adapter and Pattern Query Prompter for RGB-D Video Salient Object Detection**
>
> by *Xiaofei Zhou, Zhongyang Hu, Liuxin Bao, Jiyang Yao, Qiang Huang, Zhi Liu*
>
> Accepted at **AAAI 2027 Main Technical Track**

📑 **Paper:** Coming soon | 🌐 [Project Page](https://github.com/Haydenzaney/SAM-CAP) | 💻 [Code](https://github.com/Haydenzaney/SAM-CAP)

## 🔥 News

- **[Dec. 2026]** SAM-CAP was accepted by the AAAI 2027 Main Technical Track.
- **[Dec. 2026]** Training, streaming inference, and evaluation code was released.
- Camera-ready paper links and public checkpoint downloads will be added soon.

## 🧠 Overview

SAM-CAP adapts SAM2 to fully automatic RGB-D video salient object detection. It
introduces depth-aware cross-modal adaptation and content-conditioned sparse
prompting while retaining SAM2's native memory attention, memory bank, and
streaming temporal propagation.

<p align="center">
  <img src="assets/samcap_framework.jpg" alt="Overall architecture of SAM-CAP" width="90%">
</p>

**Key Highlights:**

- 💡 **Cross-Modal Hiera Adaptation:** shared frozen Hiera transformations with
  block-wise RGB-D residual interaction through the cross-modal adapter (CMA).
- 🧩 **Modality-Guided Fusion:** auxiliary stage-end recalibration complements
  the cross-modal Hiera blocks without replacing the pretrained encoder.
- 🎯 **Pattern Query Prompter:** memory-augmented frame features dynamically
  compose pattern prototypes and refine them into automatic sparse prompts.
- 🎞️ **Native Temporal Memory:** SAM2 memory attention, memory encoding, memory
  bank, and streaming propagation are retained for video prediction.

## 📦 Model Zoo and Results

Public download links will be added soon. After release, place the checkpoints
under `checkpoints/` using the filenames below.

| Dataset | Checkpoint | E-measure ↑ | S-measure ↑ | F-measure ↑ | MAE ↓ |
|---|---|---:|---:|---:|---:|
| DViSal | `samcap_dvisal.pt` | **0.947** | **0.891** | **0.885** | **0.028** |
| RDVS | `samcap_rdvs.pt` | **0.953** | **0.912** | **0.884** | **0.023** |
| ViDSOD-100 | `samcap_vidsod100.pt` | **0.954** | **0.930** | **0.904** | 0.016 |

See [checkpoints/README.md](checkpoints/README.md) for loading instructions and
checkpoint checksums.

## ⚡ Getting Started

### Installation

Use Python 3.9 or newer. Install a PyTorch/torchvision pair compatible with your
CUDA driver by following <https://pytorch.org/get-started/locally/>, then install
the remaining dependencies:

```bash
python -m pip install -r requirements.txt
```

The training and inference entry points expect a CUDA GPU. No `peft` installation
or SAM2 package installation is needed; the required SAM2 modules and Hydra
configuration are included under `models/sam2`.

## Pretrained checkpoint

Download the official **SAM2.1 Hiera Large** checkpoint:

```bash
wget https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt
```

Run the command from the `SAM-CAP` directory to download the checkpoint into the
release root, where both `train.py` and the launcher find it by default. You can
override this location with `SAM2_CKPT` when using the launcher. The corresponding
included configuration is `models/sam2/configs/sam2.1/sam2.1_hiera_l.yaml`.

## Training dataset layouts

Download the benchmarks from their official sources:

- [RDVS](https://github.com/kerenfu/RDVS)
- [ViDSOD-100](https://github.com/jhl-Det/RGBD_Video_SOD)
- [DViSal](https://github.com/DVSOD/DVSOD-DViSal)

Set `DATA_PREFIX` to the directory containing the dataset directories below.
Each video must have aligned frames with the same basename. RGB frames may be
JPG or PNG; depth maps and ground-truth masks must be PNG. Images are resized to
512 x 512 during training, RGB is ImageNet-normalized, and depth/masks are loaded
as single-channel tensors.

### RDVS

```text
${DATA_PREFIX}/RDVS/train/
├── <video_name>/
│   ├── rgb/<frame>.jpg              # .png also accepted
│   ├── Depth/<frame>.png
│   └── ground-truth/<frame>.png
└── ...
```

### VidSOD

```text
${DATA_PREFIX}/vidsod_100/train/
├── <video_name>/
│   ├── rgb/<frame>.jpg              # .png also accepted
│   ├── depth/<frame>.png
│   └── gt/<frame>.png
└── ...
```

### DViSal

The split file is at the dataset root, while videos are under `data`. `train.txt`
contains one video directory name per line.

```text
${DATA_PREFIX}/DViSal_dataset/
├── train.txt
└── data/
    ├── <video_name>/
    │   ├── RGB/<frame>.jpg          # .png also accepted
    │   ├── Depth/<frame>.png
    │   └── GT/<frame>.png
    └── ...
```

Select the task with `--task RDVS`, `--task VidSOD`, or `--task DViSal` when using
`train.py` directly. Videos missing any required directory or aligned frame are
reported and skipped.

## Test dataset layouts

Inference uses the same RGB/depth/GT subdirectory names and frame alignment. The
test roots and split files are:

### RDVS

```text
${DATA_PREFIX}/RDVS/test/
└── <video_name>/
    ├── rgb/<frame>.jpg              # .png also accepted
    ├── Depth/<frame>.png
    └── ground-truth/<frame>.png
```

### VidSOD

```text
${DATA_PREFIX}/vidsod_100/test/
└── <video_name>/
    ├── rgb/<frame>.jpg              # .png also accepted
    ├── depth/<frame>.png
    └── gt/<frame>.png
```

### DViSal

```text
${DATA_PREFIX}/DViSal_dataset/
├── test_all.txt                     # one video directory name per line
└── data/
    └── <video_name>/
        ├── RGB/<frame>.jpg          # .png also accepted
        ├── Depth/<frame>.png
        └── GT/<frame>.png
```

## Training

Run commands from the `SAM-CAP` directory. The generic RDVS launcher reproduces
the main full configuration: 512 x 512 inputs, 16-frame clips, batch size 1,
120 epochs, 64 patterns, 8 video queries, LoRA rank 8, dilation rates 1/2/3,
`pattern` prompting, native memory enabled, and `none` auxiliary supervision.

```bash
DATA_PREFIX=/path/to/datasets \
SAM2_CKPT=/path/to/sam2.1_hiera_large.pt \
CUDA_VISIBLE_DEVICES=0 \
LOGPATH=exps/RDVS/full \
PYTHON=python \
bash scripts/train_rdvs.sh
```

With the default checkpoint location, only the data path is required:

```bash
DATA_PREFIX=/path/to/datasets bash scripts/train_rdvs.sh
```

Additional arguments are appended to `train.py`, so standard argparse options
can be overridden. For example, this runs a different encoder ablation:

```bash
DATA_PREFIX=/path/to/datasets bash scripts/train_rdvs.sh \
    --encoder_mode gpm_only --logpath exps/RDVS/gpm_only
```

Direct invocation supports all three datasets:

```bash
python train.py \
    --data_prefix /path/to/datasets --task RDVS \
    --sam2_ckpt ./sam2.1_hiera_large.pt \
    --frame_length 16 --epoch 120 --batch_size 1 \
    --num_patterns 64 --num_video_queries 8 --lora_rank 8 \
    --dilation_rates 1 2 3 --encoder_mode full --prompt_mode pattern \
    --enable_memory --supervision none --logpath exps/RDVS/full
```

Available internal ablations are `full`, `no_loragpm`, `gpm_only`, and
`lora_only` for `--encoder_mode`, and `pattern`, `learned_refine`,
`learned_queries`, and `sparse` for `--prompt_mode`.

## Streaming inference

`inference.py` processes one frame at a time, resets memory at each sequence
boundary, and preserves memory between frames. `--load_path` is required and
points to trained SAM-CAP weights; `--sam2_ckpt` separately supplies the official
pretrained SAM2 base. Full or trainable-only checkpoints are accepted, but every
checkpoint tensor must match a model key and shape.

```bash
python inference.py \
    --data_prefix /path/to/datasets --task RDVS \
    --sam2_ckpt ./sam2.1_hiera_large.pt \
    --load_path /path/to/trained_checkpoint.pt \
    --output_root outputs/RDVS \
    --num_patterns 64 --num_video_queries 8 --lora_rank 8 \
    --dilation_rates 1 2 3 --encoder_mode full --prompt_mode pattern \
    --enable_memory --mem_stride 1
```

Use `--max_videos N` for a small run. Depth robustness options are `clean`,
`zero`, `shuffle`, `noise`, `downsample`, and `quantize`; their parameters are
available through `python inference.py --help`.

Each prediction is resized to the original image dimensions and saved as a
single-channel PNG under `OUTPUT_ROOT/<video_name>/`. Pixel values are the
sigmoid probabilities multiplied by 255 and converted directly to uint8.

## Metric evaluation

Evaluate a prediction root against the corresponding dataset test root:

```bash
python evaluate.py \
    --gt_root /path/to/datasets/RDVS/test \
    --pred_root outputs/RDVS \
    --save_path outputs/RDVS/metrics.csv
```

`--gt_root` and `--pred_root` are required. The default `--gt_dir ground-truth`
is for RDVS; use `--gt_dir gt` for VidSOD or `--gt_dir GT` for DViSal.
`--frame_group` can be `all`, `first`, or `rest`. The CSV contains S-measure,
MAE, maximum/mean/adaptive F-measure, and maximum/adaptive E-measure. Missing
sequences or frames are reported as errors.

The generic RDVS test launcher runs inference followed by evaluation:

```bash
DATA_PREFIX=/path/to/datasets \
CHECKPOINT=/path/to/trained_checkpoint.pt \
SAM2_CKPT=./sam2.1_hiera_large.pt \
OUTPUT_ROOT=outputs/RDVS \
GT_ROOT=/path/to/datasets/RDVS/test \
METRICS_PATH=outputs/RDVS/metrics.csv \
CUDA_VISIBLE_DEVICES=0 \
PYTHON=python \
bash scripts/test_rdvs.sh
```

Only `DATA_PREFIX` and `CHECKPOINT` are needed when using the other defaults.
Set `MAX_VIDEOS=1` for a smoke test.

## Training outputs and checkpoints

`--logpath` defaults to a timestamp under `exps/<task>/` and contains `log.txt`,
TensorBoard events under `tbd/runs/`, and checkpoints. After each epoch:

- `latest.pt` is overwritten with the current trainable model parameters.
- `epoch_N.pt` stores the same trainable parameter dictionary for epoch `N`.

These files contain model tensors only, keyed by the model's normal `state_dict`
names (without a DDP `module.` prefix). Frozen SAM2 parameters, optimizer state,
and scheduler state are not included; they are training/fine-tuning weights, not
complete resume snapshots. Checkpoint files, experiment outputs, prediction PNGs,
and metric outputs are excluded by `.gitignore`.

## Acknowledgement

This work builds upon [SAM2](https://github.com/facebookresearch/sam2) and
[SAM-DAQ](https://github.com/LinJ0866/SAM-DAQ). We thank the authors for making
their code available to the community.

## Citation

If you find this work useful, please consider citing:

```bibtex
@inproceedings{Zhou2027samcap,
  title={SAM-CAP: Segment Anything Model with Cross-Modal Adapter and Pattern Query Prompter for RGB-D Video Salient Object Detection},
  author={Zhou, Xiaofei and Hu, Zhongyang and Bao, Liuxin and Yao, Jiyang and Huang, Qiang and Liu, Zhi},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2027}
}
```

The citation will be updated when the camera-ready publication details become
available.

## License and attribution

SAM-CAP is distributed under the MIT License; see `LICENSE`. Original SAM-DAQ
and upstream Meta SAM2 notices are preserved under `licenses/`; see `NOTICE`.
