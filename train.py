import os
import math
import argparse
import datetime
import torch
import torch.optim as optim

from tqdm import tqdm
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler as Sampler

from models.samcap import rdvsod
from utils.data import RGBDTrnVideoDataset
from utils.loss import get_criterion
from utils.tools import to_cuda, fix_randseed
from utils.logger import Logger
def get_pattern_regularization(pattern_bank, pattern_weights, ortho_weight=1.0, sparse_weight=1.0):
    """Combine pattern-bank orthogonality and per-query entropy regularization.

    pattern_bank: [num_patterns, embed_dim]
    pattern_weights: independent softmax distributions [B, num_queries, num_patterns]
    """

    # Orthogonality loss
    K = pattern_bank.shape[0]
    p_norm = F.normalize(pattern_bank, p=2, dim=1)
    correlation_matrix = torch.matmul(p_norm, p_norm.t()) # [K, K]
    identity = torch.eye(K, device=pattern_bank.device)
    ortho_loss = F.mse_loss(correlation_matrix, identity)

    # Normalize entropy by log(K) to keep regularization scale stable across pattern counts.
    eps = 1e-8
    entropy = -torch.sum(pattern_weights * torch.log(pattern_weights + eps), dim=-1) / math.log(K)
    sparse_loss = entropy.mean()

    total_reg = (ortho_weight * ortho_loss) + (sparse_weight * sparse_loss)
    
    return total_reg, ortho_loss, sparse_loss
def train(epoch, model, dataloader, optimizer, training, criterion, args):
    model = model.module if hasattr(model, "module") else model
    model.train() if training else model.eval()
    
    running_all = 0.0
    running_mask = 0.0
    running_reg = 0.0
    count = 0

    loop = tqdm(dataloader) if args.local_rank == 0 else dataloader

    for datapack in loop:
        datapack = to_cuda(datapack)
        masks_flat = datapack['label'].float()

        optimizer.zero_grad()
        depth = datapack['depth']
        if args.depth_mode == 'zero':
            depth = torch.zeros_like(depth)
        pred, pattern_weights = model(datapack['image'], depth, is_training=True)
        loss_mask = criterion(pred, masks_flat)
        loss_reg = torch.tensor(0.0, device=masks_flat.device)
        if pattern_weights is not None:
            m = model.module if hasattr(model, "module") else model
            loss_reg, _, _ = get_pattern_regularization(
                m.prompt_generator.pattern_bank, pattern_weights,
                ortho_weight=1.0, sparse_weight=0.05
            )

        train_loss = loss_mask + 1.0 * loss_reg
        train_loss.backward()
        optimizer.step()

        batch_size = masks_flat.size(0)
        running_all += train_loss.item() * batch_size
        running_mask += loss_mask.item() * batch_size
        running_reg += loss_reg.item() * batch_size
        count += batch_size

        if args.local_rank == 0:
            avg_all = running_all / count
            avg_mask = running_mask / count
            avg_reg = running_reg / count
            loop.set_description(f"Epoch [{epoch+1}]")
            loop.set_postfix({
                'all': f"{avg_all:.4f}",
                'mask': f"{avg_mask:.4f}",
                'reg': f"{avg_reg:.4f}",
                'lr': f"{optimizer.param_groups[0]['lr']:.6f}"
            })

    avg_all = running_all / count
    avg_mask = running_mask / count
    return avg_all, avg_mask
def main():
    parser = argparse.ArgumentParser(description='SAM-CAP Training')
    parser.add_argument('--data_prefix', default='./data', type=str, help='dataset path prefix')
    parser.add_argument('--task', default='RDVS', help='name of dataset: RDVS, VidSOD or DViSal')
    parser.add_argument('--epoch', type=int, default=120, help='number of epochs')
    parser.add_argument('--sam2_config', type=str, default='configs/sam2.1/sam2.1_hiera_l.yaml', help='Pretrained checkpoint of SAM2')
    parser.add_argument('--sam2_ckpt', type=str, default='./sam2.1_hiera_large.pt', help='Pretrained checkpoint of SAM2')
    parser.add_argument('--batch_size', type=int, default=1, help='batch_size per gpu')
    parser.add_argument('--n_gpu', type=int, default=1, help='total gpu')
    parser.add_argument('--local-rank', default=0, type=int, help='node rank for distributed training')
    parser.add_argument('--num_patterns', type=int, default=64,
                    help='Number of patterns in PaQ prompter')
    parser.add_argument('--prompt_mode', type=str, default='pattern',
                    choices=['pattern', 'learned_refine', 'learned_queries', 'sparse'],
                    help='Prompt ablation: pattern, learned_refine, learned_queries, sparse')
    parser.add_argument('--encoder_mode', type=str, default='full',
                    choices=['full', 'no_loragpm', 'gpm_only', 'lora_only'],
                    help='Encoder ablation: full, no_loragpm, gpm_only, lora_only')
    parser.add_argument('--depth_mode', type=str, default='clean', choices=['clean', 'zero'],
                    help='Depth input during training; zero keeps the full architecture unchanged')
    parser.add_argument('--base_lr', type=float, default=1e-5, help='Base learning rate for pretrained SAM2 modules')
    parser.add_argument('--warmup', action="store_true", help='If activated, warp up the learning from a lower lr to the base_lr') 
    parser.add_argument('--warmup_period', type=int, default=10, help='Warp up iterations')
    parser.add_argument('--logpath', type=str, default=None)
    parser.add_argument('--frame_length', type=int, default=16)
    parser.add_argument('--lora_rank', type=int, default=8,
                    help='LoRA rank in DilatedInteractionAdapter (4/8/16/32)')
    parser.add_argument('--dilation_rates', type=int, nargs=3, default=[1, 2, 3],
                    help='Dilation rates for the three depthwise branches')
    parser.add_argument('--num_video_queries', type=int, default=8)
    parser.add_argument('--enable_memory', action="store_true")
    args = parser.parse_args()

    if args.logpath is None:
        args.logpath = "./exps/%s/%s"%(args.task, datetime.datetime.now().strftime("%m%d_%H%M%S"))
    data_prefix = args.data_prefix

    # Set the random seed and distributed environment
    fix_randseed(42)
    if args.n_gpu > 1 and not torch.distributed.is_initialized():
        torch.distributed.init_process_group(backend='nccl')
    torch.cuda.set_device(args.local_rank)
    device = torch.device("cuda", args.local_rank)

    # Initialize the model and freeze the pretrained Hiera trunk
    model = rdvsod(args, device=device).to(device)
    model.requires_grad_(True) 
    for name, param in model.named_parameters():
        if "image_encoder.trunk" in name:
            if not any(key in name for key in ['lora', 'mcp', 'adapter', 'fusion', 'gate']):
                param.requires_grad = False
    # Collect trainable parameters
    trainable_params_dict = {n: p for n, p in model.named_parameters() if p.requires_grad}

    # New adapters and prompt modules use the higher learning rate
    high_lr_keys = ['lora', 'mcp', 'adapter', 'fusion', 'gate', 'prompt_generator', 'encoder_adapter0']

    # Separate new modules from pretrained modules
    params_high_lr = []
    params_base_lr = []

    for name, param in trainable_params_dict.items():
        if any(key in name for key in high_lr_keys):
            params_high_lr.append(param)
        else:
            # Pretrained decoder, memory, and neck parameters use the base rate
            params_base_lr.append(param)

    # Configure the two learning-rate groups
    base_lr = args.base_lr
    high_lr = base_lr * 10

    optimizer = optim.AdamW([
        {"params": params_high_lr, "lr": high_lr},
        {"params": params_base_lr, "lr": base_lr},
    ], weight_decay=1e-4)

    # Report optimizer parameter groups
    print(f"\n" + "="*20 + " Optimizer parameter groups " + "="*20)
    print(f"High learning rate ({high_lr:.1e}): {len(params_high_lr)} tensors")
    print(f"Base learning rate ({base_lr:.1e}): {len(params_base_lr)} tensors")
    print(f"Total trainable tensors: {len(trainable_params_dict)}")
    assert len(params_high_lr) + len(params_base_lr) == len(trainable_params_dict), "Optimizer parameter group counts do not match"
    print("="*60 + "\n")

    # Initialize DDP only for multi-GPU training
    if args.n_gpu > 1:
        model = nn.parallel.DistributedDataParallel(
            model,
            device_ids=[args.local_rank],
            output_device=args.local_rank,
            find_unused_parameters=True
        )

    # Initialize logging
    if args.local_rank == 0:
        os.makedirs(args.logpath, exist_ok=True)
        Logger.initialize(args, training=True)


    # Data loading
    train_dataset = RGBDTrnVideoDataset(data_prefix, args.task, img_size=512, frame_num=args.frame_length)
    trainloader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        sampler=Sampler(train_dataset) if args.n_gpu > 1 else None,
        num_workers=2,
        pin_memory=False,
    )
    criterion = get_criterion(dice_weight=0)

    # Training loop
    for epoch in range(args.epoch):
        if args.n_gpu > 1:
            trainloader.sampler.set_epoch(epoch)
        train_dataset.set_epoch(epoch)
        
        # Compute each epoch's factor from the initial learning rate
        if args.warmup and epoch < args.warmup_period:
            lr_factor = (epoch + 1) / args.warmup_period
        else:
            # Power-law decay
            lr_factor = (1 - epoch / args.epoch) ** 0.9

        optimizer.param_groups[0]['lr'] = high_lr * lr_factor
        optimizer.param_groups[1]['lr'] = high_lr * lr_factor

        # Run one epoch
        trn_all_loss, trn_mask_loss = train(
            epoch, model, trainloader, optimizer, True, criterion, args
        )
        # Save checkpoints and logs on the main process
        if args.local_rank == 0:
            # Normalize DDP prefixes when collecting trainable keys
            trainable_keys = set()
            for name, param in model.named_parameters():
                if param.requires_grad:
                    clean_name = name.replace('module.', '')
                    trainable_keys.add(clean_name)

            # Read the full state dictionary and normalize key names
            full_sd = model.module.state_dict() if hasattr(model, 'module') else model.state_dict()
            clean_sd = {k.replace('module.', ''): v for k, v in full_sd.items()}

            # Save only parameters that were trainable
            save_dict = {}
            for k in trainable_keys:
                if k in clean_sd:
                    save_dict[k] = clean_sd[k]
                # Also accept keys with an explicit SAM2 prefix
                elif f"sam2.{k}" in clean_sd:
                    save_dict[f"sam2.{k}"] = clean_sd[f"sam2.{k}"]

            print(f"Checking save_dict: total {len(save_dict)} keys to save. (Should NOT be 0!)")
            
            # Write checkpoints
            if len(save_dict) > 0:
                torch.save(save_dict, os.path.join(args.logpath, 'latest.pt'))
                torch.save(save_dict, os.path.join(args.logpath, f'epoch_{epoch+1}.pt'))
            else:
                print("!!! ERROR: save_dict is still empty. Saving FULL state_dict as fallback !!!")
                torch.save(clean_sd, os.path.join(args.logpath, 'latest_FULL_FALLBACK.pt'))
            if hasattr(Logger, 'tbd_writer') and Logger.tbd_writer is not None:
                Logger.tbd_writer.add_scalars('loss', {
                    'all': trn_all_loss, 'mask': trn_mask_loss
                }, epoch)
                Logger.tbd_writer.flush()

    if args.local_rank == 0:
        if hasattr(Logger, 'tbd_writer') and Logger.tbd_writer is not None:
            Logger.tbd_writer.close()
        print('Training complete!')
    if args.n_gpu > 1 and torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()

if __name__ == '__main__':
    main()