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
    """
    pattern_bank: [num_patterns, embed_dim] - 模式仓库
    pattern_weights: [B, num_queries, num_patterns] - 每 query 独立的 softmax 分布
    """

    # --- 1. 正交性损失 (Orthogonality Loss) ---
    K = pattern_bank.shape[0]
    p_norm = F.normalize(pattern_bank, p=2, dim=1)
    correlation_matrix = torch.matmul(p_norm, p_norm.t()) # [K, K]
    identity = torch.eye(K, device=pattern_bank.device)
    ortho_loss = F.mse_loss(correlation_matrix, identity)

    # --- 2. 每 query 熵损失，log(K) 归一化到 [0,1] ---
    # 不同 K 的 reg 初始值一致，避免大 pattern 库的 reg 主导早期训练
    eps = 1e-8
    entropy = -torch.sum(pattern_weights * torch.log(pattern_weights + eps), dim=-1) / math.log(K)
    sparse_loss = entropy.mean()

    # 总正则化项
    total_reg = (ortho_weight * ortho_loss) + (sparse_weight * sparse_loss)
    
    return total_reg, ortho_loss, sparse_loss
def train(epoch, model, dataloader, optimizer, training, criterion, args):
    model = model.module if hasattr(model, "module") else model
    model.train() if training else model.eval()
    
    running_all = 0.0
    running_mask = 0.0
    running_aux = 0.0
    running_reg = 0.0
    running_stage = [0.0, 0.0, 0.0]  # e1, e2, e3 各层原始 loss
    count = 0

    total_aux_weight = 0.05   # 保持不变

    if args.supervision == 'none':
        stage_weights = [0.0, 0.0, 0.0]
    elif args.supervision == 'e1':
        stage_weights = [1.0, 0.0, 0.0]
    elif args.supervision == 'e2':
        stage_weights = [0.0, 1.0, 0.0]
    elif args.supervision == 'e3':
        stage_weights = [0.0, 0.0, 1.0]
    elif args.supervision == 'e2_e3':
        stage_weights = [0.0, 1/2.0, 1/2.0]
    elif args.supervision == 'all_equal':
        stage_weights = [1/3.0, 1/3.0, 1/3.0]

    loop = tqdm(dataloader) if args.local_rank == 0 else dataloader

    for datapack in loop:
        datapack = to_cuda(datapack)
        masks_flat = datapack['label'].float()

        optimizer.zero_grad()
        depth = datapack['depth']
        if args.depth_mode == 'zero':
            depth = torch.zeros_like(depth)
        aux_masks, pred, _, pattern_weights = model(datapack['image'], depth, is_training=True)
        loss_mask = criterion(pred, masks_flat)
        loss_aux = torch.tensor(0.0, device=masks_flat.device)
        for j, stage_mask in enumerate(aux_masks):
            if stage_weights[j] > 0:
                loss_aux += stage_weights[j] * criterion(stage_mask, masks_flat)

        loss_reg = torch.tensor(0.0, device=masks_flat.device)
        if pattern_weights is not None:
            m = model.module if hasattr(model, "module") else model
            loss_reg, _, _ = get_pattern_regularization(
                m.prompt_generator.pattern_bank, pattern_weights,
                ortho_weight=1.0, sparse_weight=0.05
            )

        train_loss = loss_mask + total_aux_weight * loss_aux + 1.0 * loss_reg
        train_loss.backward()
        optimizer.step()

        batch_size = masks_flat.size(0)
        running_all += train_loss.item() * batch_size
        running_mask += loss_mask.item() * batch_size
        running_aux += loss_aux.item() * batch_size
        running_reg += loss_reg.item() * batch_size
        with torch.no_grad():
            for j in range(3):
                running_stage[j] += criterion(aux_masks[j].detach(), masks_flat).item() * batch_size
        count += batch_size

        if args.local_rank == 0:
            avg_all = running_all / count
            avg_mask = running_mask / count
            avg_aux = running_aux / count
            avg_reg = running_reg / count
            avg_s = [running_stage[j] / count for j in range(3)]
            loop.set_description(f"Epoch [{epoch+1}]")
            loop.set_postfix({
                'all': f"{avg_all:.4f}",
                'mask': f"{avg_mask:.4f}",
                'reg': f"{avg_reg:.4f}",
                's1/2/3': f"{avg_s[0]:.3f}/{avg_s[1]:.3f}/{avg_s[2]:.3f}",
                'lr': f"{optimizer.param_groups[0]['lr']:.6f}"
            })

    avg_all = running_all / count
    avg_mask = running_mask / count
    avg_aux = running_aux / count
    avg_stage = [running_stage[j] / count for j in range(3)]
    if args.local_rank == 0:
        print(f"  Per-stage raw loss: e1={avg_stage[0]:.4f} e2={avg_stage[1]:.4f} e3={avg_stage[2]:.4f}")
    return avg_all, avg_mask, avg_aux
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
    parser.add_argument('--supervision', type=str, default='none',
                    choices=['none', 'e1', 'e2', 'e3', 'e2_e3', 'all_equal'],
                    help='Which auxiliary heads to supervise')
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
    # 🔥 修复1：学习率改为 SAM2 微调标准值
    parser.add_argument('--base_lr', type=float, default=1e-5, help='SAM2主干学习率 1e-5')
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

    # 1. 修复随机种子和分布式环境
    fix_randseed(42)
    if args.n_gpu > 1 and not torch.distributed.is_initialized():
        torch.distributed.init_process_group(backend='nccl')
    torch.cuda.set_device(args.local_rank)
    device = torch.device("cuda", args.local_rank)

    # 2. 模型初始化与解冻
    model = rdvsod(args, device=device).to(device)
    model.requires_grad_(True) 
    for name, param in model.named_parameters():
        if "image_encoder.trunk" in name:
            if not any(key in name for key in ['lora', 'mcp', 'adapter', 'fusion', 'gate']):
                param.requires_grad = False
    # 1. 提取所有需要梯度的参数
    trainable_params_dict = {n: p for n, p in model.named_parameters() if p.requires_grad}

    # 2. 定义高性能（High LR）模块的关键字
    # 包含你提到的 LoRA、MCP、Adapter 以及 Prompt 相关的生成器
    high_lr_keys = ['lora', 'mcp', 'adapter', 'fusion', 'gate', 'prompt_generator', 'aux_mixers', 'encoder_adapter0']

    # 3. 参数分组
    params_high_lr = []
    params_base_lr = []

    for name, param in trainable_params_dict.items():
        if any(key in name for key in high_lr_keys):
            params_high_lr.append(param)
        else:
            # 这里主要包含 mask_decoder, memory 以及 neck 等解冻的预训练部分
            params_base_lr.append(param)

    # 4. 配置学习率
    # 按照你的思路：Base 为 1e-5，新模块为 1e-4
    base_lr = args.base_lr
    high_lr = base_lr * 10

    optimizer = optim.AdamW([
        {"params": params_high_lr, "lr": high_lr},
        {"params": params_base_lr, "lr": base_lr},
    ], weight_decay=1e-4)

    # 5. 打印校验 (非常重要，防止漏掉参数)
    print(f"\n" + "="*20 + " 优化器参数分组校验 " + "="*20)
    print(f"🔥 高学习率组 ({high_lr:.1e}): {len(params_high_lr)} 个参数")
    print(f"❄️ 基础学习率组 ({base_lr:.1e}): {len(params_base_lr)} 个参数")
    print(f"✅ 总计可训练参数: {len(trainable_params_dict)}")
    assert len(params_high_lr) + len(params_base_lr) == len(trainable_params_dict), "警告：参数分组数量不匹配！"
    print("="*60 + "\n")

    # 4. DDP 初始化 (单卡跳过，避免 NCCL 扫故障 GPU)
    if args.n_gpu > 1:
        model = nn.parallel.DistributedDataParallel(
            model,
            device_ids=[args.local_rank],
            output_device=args.local_rank,
            find_unused_parameters=True
        )

    # 5. Logger 初始化
    if args.local_rank == 0:
        os.makedirs(args.logpath, exist_ok=True)
        # 假设 Logger.initialize 会设置类属性 Logger.tbd_writer
        Logger.initialize(args, training=True)


    # ================================================== 数据加载 ==================================================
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

    # ================================================== 训练循环 ==================================================
    for epoch in range(args.epoch):
        if args.n_gpu > 1:
            trainloader.sampler.set_epoch(epoch)
        train_dataset.set_epoch(epoch)
        
        # 🔥 核心修复：学习率调度逻辑 (基于初始值计算，而非累乘)
        if args.warmup and epoch < args.warmup_period:
            lr_factor = (epoch + 1) / args.warmup_period
        else:
            # 余弦退火或幂次衰减
            lr_factor = (1 - epoch / args.epoch) ** 0.9

        optimizer.param_groups[0]['lr'] = high_lr * lr_factor
        optimizer.param_groups[1]['lr'] = high_lr * lr_factor

        # 训练过程
        trn_all_loss, trn_mask_loss, trn_aux_loss = train(
            epoch, model, trainloader, optimizer, True, criterion, args
        )
        # 保存与日志 (仅主进程)
        if args.local_rank == 0:
            # 注意：这里要处理 DDP 带来的 'module.' 前缀对齐
            trainable_keys = set()
            for name, param in model.named_parameters():
                if param.requires_grad:
                    # 统一去掉 'module.' 前缀进行比对
                    clean_name = name.replace('module.', '')
                    trainable_keys.add(clean_name)

            # 2. 获取完整的 state_dict
            # 同样去掉 'module.' 前缀，保持存入文件的 Key 是干净的
            full_sd = model.module.state_dict() if hasattr(model, 'module') else model.state_dict()
            clean_sd = {k.replace('module.', ''): v for k, v in full_sd.items()}

            # 3. 根据名字提取权重
            save_dict = {}
            for k in trainable_keys:
                if k in clean_sd:
                    save_dict[k] = clean_sd[k]
                # 如果模型里带 sam2. 前缀，这里也要兼容
                elif f"sam2.{k}" in clean_sd:
                    save_dict[f"sam2.{k}"] = clean_sd[f"sam2.{k}"]

            print(f"Checking save_dict: total {len(save_dict)} keys to save. (Should NOT be 0!)")
            
            # 4. 保存
            if len(save_dict) > 0:
                torch.save(save_dict, os.path.join(args.logpath, 'latest.pt'))
                torch.save(save_dict, os.path.join(args.logpath, f'epoch_{epoch+1}.pt'))
            else:
                print("!!! ERROR: save_dict is still empty. Saving FULL state_dict as fallback !!!")
                torch.save(clean_sd, os.path.join(args.logpath, 'latest_FULL_FALLBACK.pt'))
            # 🔥 修复 Logger 调用：增加 hasattr 检查或确保 Logger 类结构正确
            if hasattr(Logger, 'tbd_writer') and Logger.tbd_writer is not None:
                Logger.tbd_writer.add_scalars('loss', {
                    'all': trn_all_loss, 'mask': trn_mask_loss, 'aux': trn_aux_loss
                }, epoch)
                Logger.tbd_writer.flush()

    if args.local_rank == 0:
        if hasattr(Logger, 'tbd_writer') and Logger.tbd_writer is not None:
            Logger.tbd_writer.close()
        print('训练完成！')
    if args.n_gpu > 1 and torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()

if __name__ == '__main__':
    main()