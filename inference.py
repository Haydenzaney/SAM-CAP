import argparse
import os
from collections.abc import Mapping

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.samcap import rdvsod
from utils.data import RGBDTestVideoDataset


def perturb_depth(depth, mode, generator=None, noise_std=0.1,
                  downsample_size=64, quantize_levels=8):
    if mode in ('clean', 'shuffle'):
        return depth
    if mode == 'zero':
        return torch.zeros_like(depth)
    if mode == 'noise':
        noise = torch.randn(
            depth.shape, generator=generator, dtype=depth.dtype, device='cpu'
        ).to(depth.device)
        return (depth + noise_std * noise).clamp(0, 1)
    if mode == 'downsample':
        original_shape = depth.shape
        depth_4d = depth.reshape(-1, original_shape[-3], *original_shape[-2:])
        downsampled = F.interpolate(
            depth_4d, size=(downsample_size, downsample_size),
            mode='bilinear', align_corners=False
        )
        depth_4d = F.interpolate(
            downsampled, size=original_shape[-2:], mode='bilinear', align_corners=False
        )
        return depth_4d.reshape(original_shape)
    if mode == 'quantize':
        return torch.round(depth * (quantize_levels - 1)) / (quantize_levels - 1)
    raise ValueError(f'Unknown depth_mode: {mode}')


def save(mask_logits, save_path, shape):
    """Resize logits, convert probabilities to uint8, and save a grayscale PNG."""
    mask_logits = F.interpolate(mask_logits, size=shape, mode='bilinear', align_corners=False)
    mask_prob = torch.sigmoid(mask_logits)
    mask_uint8 = (mask_prob * 255).byte().cpu().numpy().squeeze()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    Image.fromarray(mask_uint8).save(save_path)


def _torch_load(path):
    try:
        return torch.load(path, map_location='cpu', weights_only=True)
    except TypeError:
        return torch.load(path, map_location='cpu')


def load_trained_weights(model, checkpoint_path):
    """Load a full or trainable-only checkpoint with strict key/shape checks."""
    checkpoint = _torch_load(checkpoint_path)
    weights = checkpoint.get('state_dict', checkpoint) if isinstance(checkpoint, Mapping) else checkpoint
    if not isinstance(weights, Mapping) or not weights:
        raise ValueError(f'Checkpoint contains no state dictionary: {checkpoint_path}')

    model_state = model.state_dict()
    normalized = {}
    errors = []
    for original_name, value in weights.items():
        if not isinstance(original_name, str) or not isinstance(value, torch.Tensor):
            errors.append(f'{original_name!r}: expected a tensor parameter/buffer')
            continue
        name = original_name[len('module.'):] if original_name.startswith('module.') else original_name
        if name not in model_state and f'sam2.{name}' in model_state:
            name = f'sam2.{name}'
        if name not in model_state:
            errors.append(f'{original_name}: no matching model key')
            continue
        if name in normalized:
            errors.append(f'{original_name}: duplicate normalized key {name}')
            continue
        if tuple(value.shape) != tuple(model_state[name].shape):
            errors.append(
                f'{original_name}: shape {tuple(value.shape)} does not match '
                f'{name} {tuple(model_state[name].shape)}'
            )
            continue
        normalized[name] = value

    if errors:
        details = '\n  - '.join(errors)
        raise RuntimeError(f'Invalid trained checkpoint {checkpoint_path}:\n  - {details}')
    incompatible = model.load_state_dict(normalized, strict=False)
    if incompatible.unexpected_keys:
        raise RuntimeError(f'Unexpected trained checkpoint keys: {incompatible.unexpected_keys}')
    print(f'Loaded {len(normalized)} validated trained tensors from {checkpoint_path}')
    print(f'Retained {len(incompatible.missing_keys)} pretrained/non-checkpoint model tensors')


def main():
    parser = argparse.ArgumentParser(description='SAM-CAP streaming inference')
    parser.add_argument('--data_prefix', default='./data', type=str)
    parser.add_argument('--task', default='RDVS', choices=['RDVS', 'VidSOD', 'DViSal'])
    parser.add_argument('--sam2_config', default='configs/sam2.1/sam2.1_hiera_l.yaml')
    parser.add_argument('--sam2_ckpt', default='./sam2.1_hiera_large.pt')
    parser.add_argument('--load_path', required=True, help='Trained SAM-CAP checkpoint')
    parser.add_argument('--local-rank', default=0, type=int)
    parser.add_argument('--num_video_queries', type=int, default=8)
    parser.add_argument('--num_patterns', type=int, default=64)
    parser.add_argument('--lora_rank', type=int, default=8,
                        help='LoRA rank in DilatedInteractionAdapter')
    parser.add_argument('--dilation_rates', type=int, nargs=3, default=[1, 2, 3])
    parser.add_argument('--prompt_mode', default='pattern',
                        choices=['pattern', 'learned_refine', 'learned_queries', 'sparse'])
    parser.add_argument('--encoder_mode', default='full',
                        choices=['full', 'no_loragpm', 'gpm_only', 'lora_only'])
    parser.add_argument('--enable_memory', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--mem_stride', type=int, default=1,
                        help='Memory storage stride (1=every frame)')
    parser.add_argument('--output_root', default='outputs/RDVS')
    parser.add_argument('--depth_mode', default='clean',
                        choices=['clean', 'zero', 'shuffle', 'noise', 'downsample', 'quantize'])
    parser.add_argument('--depth_seed', type=int, default=42)
    parser.add_argument('--noise_std', type=float, default=0.1)
    parser.add_argument('--downsample_size', type=int, default=64)
    parser.add_argument('--quantize_levels', type=int, default=8)
    parser.add_argument('--max_videos', type=int, default=None)
    args = parser.parse_args()

    if args.mem_stride < 1:
        parser.error('--mem_stride must be >= 1')
    if args.downsample_size < 1 or args.quantize_levels < 2:
        parser.error('--downsample_size must be positive and --quantize_levels must be >= 2')
    if args.max_videos is not None and args.max_videos < 1:
        parser.error('--max_videos must be >= 1')
    if not torch.cuda.is_available():
        parser.error('Streaming inference requires a CUDA GPU')

    torch.cuda.set_device(args.local_rank)
    device = torch.device('cuda', args.local_rank)
    model = rdvsod(args, device=device).to(device)
    model.set_mem_stride(args.mem_stride)
    load_trained_weights(model, args.load_path)
    model.eval()

    save_root = args.output_root
    os.makedirs(save_root, exist_ok=True)
    print(f'Results will be saved to: {save_root}')

    net = model.module if hasattr(model, 'module') else model
    meta_dataset = RGBDTestVideoDataset(args.data_prefix, args.task, img_size=512)
    if meta_dataset.frame_size == 0:
        raise RuntimeError(f'No {args.task} test sequences found under {meta_dataset.data_root}')
    meta_loader = meta_dataset.get_datasets()
    vid_length = meta_dataset.frame_size
    if args.max_videos is not None:
        vid_length = min(vid_length, args.max_videos)
    print(
        'Depth perturbation: '
        f'mode={args.depth_mode}, seed={args.depth_seed}, noise_std={args.noise_std}, '
        f'downsample_size={args.downsample_size}, quantize_levels={args.quantize_levels}, '
        f'max_videos={args.max_videos}'
    )

    for video_idx in tqdm(range(vid_length), desc='Total videos'):
        vid_reader = next(meta_loader)
        shuffled_depths = None
        if args.depth_mode == 'shuffle':
            rng = np.random.default_rng(args.depth_seed + video_idx)
            permutation = rng.permutation(len(vid_reader))
            shuffled_depths = [
                vid_reader[int(permutation[i])]['depth'] for i in range(len(vid_reader))
            ]
        depth_generator = torch.Generator(device='cpu')
        depth_generator.manual_seed(args.depth_seed + video_idx)
        loader = DataLoader(
            vid_reader, batch_size=1, shuffle=False, num_workers=2, pin_memory=True
        )

        this_out_path = os.path.join(save_root, vid_reader.vid_name)
        os.makedirs(this_out_path, exist_ok=True)
        net.reset_memory()

        with torch.no_grad():
            for frame_idx, data in enumerate(loader):
                img = data['image'].to(device)
                if shuffled_depths is not None:
                    depth = shuffled_depths[frame_idx].unsqueeze(0).to(device)
                else:
                    depth = data['depth'].to(device)
                depth = perturb_depth(
                    depth, args.depth_mode, generator=depth_generator,
                    noise_std=args.noise_std, downsample_size=args.downsample_size,
                    quantize_levels=args.quantize_levels
                )
                filename = data['frame'][0]
                shape = data['shape']

                out_logits, _ = net(
                    img, depth, is_training=False, epoch=5, reset_at_start=False
                )
                save_path = os.path.join(
                    this_out_path, os.path.splitext(filename)[0] + '.png'
                )
                if out_logits.ndim == 3:
                    out_logits = out_logits.unsqueeze(1)
                elif out_logits.ndim == 5:
                    out_logits = out_logits.view(1, 1, *out_logits.shape[-2:])
                save(out_logits, save_path, shape)


if __name__ == '__main__':
    main()
