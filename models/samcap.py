import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from models.sam2.build_sam import build_sam2_video_predictor
from models.sam2.modeling.backbones.hieradet import window_partition, window_unpartition, do_pool
def get_1d_sine_pe(pos_inds, dim, temperature=10000):
    """
    Get 1D sine positional embedding as in the original Transformer paper.
    """
    pe_dim = dim // 2
    dim_t = torch.arange(pe_dim, dtype=torch.float32, device=pos_inds.device)
    dim_t = temperature ** (2 * (dim_t // 2) / pe_dim)

    pos_embed = pos_inds.unsqueeze(-1) / dim_t
    pos_embed = torch.cat([pos_embed.sin(), pos_embed.cos()], dim=-1)
    return pos_embed

class EfficientGPM(nn.Module):
    def __init__(self, dim): # dim = 1152
        super().__init__()
        self.dw_conv = nn.Conv2d(dim, dim, 7, padding=3, groups=dim) # 深度卷积获取局部上下文
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        
        # 极简的通道交互
        self.channel_interact = nn.Sequential(
            nn.Linear(dim * 2, dim // 8), # 甚至可以更小
            nn.GELU(),
            nn.Linear(dim // 8, dim),
            nn.Sigmoid()
        )
        self.proj = nn.Linear(dim, dim)
        self.gamma = nn.Parameter(torch.zeros(1)) # 初始为0，保证初始稳定性

    def forward(self, T_v, T_a):
        # T_v, T_a: [B, H, W, C]
        identity = T_v
        
        # 1. 空间增强
        v_feat = self.dw_conv(T_v.permute(0,3,1,2)).permute(0,2,3,1)
        # 2. 通道门控 (用辅助模态 A 的全局信息去指导 V)
        combined_gap = torch.cat([self.avg_pool(T_v.permute(0,3,1,2)), 
                                  self.avg_pool(T_a.permute(0,3,1,2))], dim=1).flatten(1)
        gate = self.channel_interact(combined_gap).unsqueeze(1).unsqueeze(1)
        
        # 3. 融合
        out = identity + self.gamma * self.proj(v_feat * gate)
        return out.permute(0,3,1,2)

class AuxMixer(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_dim, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, 1)
        )
    def forward(self, x):
        return self.conv(x)


class DilatedInteractionAdapter(nn.Module):
    def __init__(self, dim, dim_out, rank=64, dilation_rates=(1, 2, 3)):
        super().__init__()
        if len(dilation_rates) != 3 or any(d < 1 for d in dilation_rates):
            raise ValueError('dilation_rates must contain three positive integers')
        d1, d2, d3 = dilation_rates
        # 1. 投影层：将双模态 2*dim 压缩到 rank
        self.down_proj = nn.Conv2d(dim * 2, rank, 1, bias=False)
        
        # 2. 多尺度深度可分离空洞卷积 (极为省参数)
        # Groups=rank 确保它是深度卷积
        self.conv_d1 = nn.Conv2d(rank, rank, 3, padding=d1, dilation=d1, groups=rank, bias=False)
        self.conv_d2 = nn.Conv2d(rank, rank, 3, padding=d2, dilation=d2, groups=rank, bias=False)
        self.conv_d3 = nn.Conv2d(rank, rank, 3, padding=d3, dilation=d3, groups=rank, bias=False)
        
        # 3. 融合与升维
        self.fuse = nn.Conv2d(rank * 3, rank, 1, bias=False)
        self.up_proj = nn.Conv2d(rank, dim_out * 2, 1, bias=False)
        self.act = nn.GELU()
        
    def forward(self, v, d):
        # v, d: [B, C, H, W]
        v = v.permute(0,3,1,2).contiguous()
        d = d.permute(0,3,1,2).contiguous()
        x = torch.cat([v, d], dim=1)
        x = self.down_proj(x)
        
        # 并行空洞卷积
        x1 = self.conv_d1(x)
        x2 = self.conv_d2(x)
        x3 = self.conv_d3(x)
        
        # 融合多尺度特征
        out = self.act(self.fuse(torch.cat([x1, x2, x3], dim=1)))
        out = self.up_proj(out)
        out = out.permute(0, 2, 3, 1).contiguous()
        v_out, d_out = torch.chunk(out, 2, dim=-1)
        return v_out, d_out
class FinalDualStreamLoRABlock(nn.Module):
    def __init__(self, original_block, rank=8, dilation_rates=(1, 2, 3)):
        super().__init__()
        self.orig = original_block 
        # 1. 模态专属适配器
        self.parallel_lora = DilatedInteractionAdapter(
            dim=self.orig.dim, dim_out=self.orig.dim_out, rank=rank,
            dilation_rates=dilation_rates
        )

    def _original_run_block_part(self, x, part_type="attn"):
        """完全保留原生 SAM2 运行逻辑"""
        if part_type == "attn":
            shortcut = x
            x = self.orig.norm1(x)
            if self.orig.dim != self.orig.dim_out: 
                # 复用原生的投影和池化
                shortcut = do_pool(self.orig.proj(x), self.orig.pool)

            window_size = self.orig.window_size
            H, W = x.shape[1], x.shape[2]
            pad_hw = (H, W)
            if window_size > 0:
                x, pad_hw = window_partition(x, window_size)

            x = self.orig.attn(x)

            if self.orig.q_stride:
                ws_out = self.orig.window_size // self.orig.q_stride[0]
                H_out, W_out = shortcut.shape[1:3]
                pad_h = (ws_out - H_out % ws_out) % ws_out
                pad_w = (ws_out - W_out % ws_out) % ws_out
                pad_hw_out = (H_out + pad_h, W_out + pad_w)
                x = window_unpartition(x, ws_out, pad_hw_out, (H_out, W_out))
            elif window_size > 0:
                x = window_unpartition(x, window_size, pad_hw, (H, W))

            return shortcut + self.orig.drop_path(x)
        else:
            return x + self.orig.drop_path(self.orig.mlp(self.orig.norm2(x)))

    def forward(self, v, d):
        def _inner_forward(v_in, d_in):
            # A. 统一进行 Norm
            v_norm = self.orig.norm1(v_in)
            d_norm = self.orig.norm1(d_in)

            # B. 运行原生路径
            v_attn = self._original_run_block_part(v_in, part_type="attn")
            d_attn = self._original_run_block_part(d_in, part_type="attn")
            if self.orig.dim != self.orig.dim_out: 
                v_norm = do_pool(v_norm, self.orig.pool)
                d_norm = do_pool(d_norm, self.orig.pool)
            # C. 运行 Adapter 路径
            v_feat, d_feat = self.parallel_lora(v_norm, d_norm)
            # E. 特征融合
            v_mid = v_attn + v_feat
            d_mid = d_attn + d_feat

            # F. 原生 MLP 路径
            v_out = self._original_run_block_part(v_mid, part_type="mlp")
            d_out = self._original_run_block_part(d_mid, part_type="mlp")

            return v_out, d_out

        return checkpoint(_inner_forward, v, d, use_reentrant=False)
        # v_norm = self.orig.norm1(v)
        # d_norm = self.orig.norm1(d)

        # # B. 运行原生路径
        # v_attn = self._original_run_block_part(v, part_type="attn")
        # d_attn = self._original_run_block_part(d, part_type="attn")
        # if self.orig.dim != self.orig.dim_out: 
        #     v_norm = do_pool(v_norm, self.orig.pool)
        #     d_norm = do_pool(d_norm, self.orig.pool)
        # # C. 运行 Adapter 路径
        # v_feat, d_feat = self.parallel_lora(v_norm, d_norm)
        # # E. 特征融合
        # v_mid = v_attn + v_feat
        # d_mid = d_attn + d_feat

        # # F. 原生 MLP 路径
        # v_out = self._original_run_block_part(v_mid, part_type="mlp")
        # d_out = self._original_run_block_part(d_mid, part_type="mlp")

        # return v_out, d_out
class PaQDynamicPrompter(nn.Module):
    def __init__(self, embed_dim=256, num_patterns=16, num_queries=8, nhead=8, prompt_mode="pattern"):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_patterns = num_patterns
        self.num_queries = num_queries
        self.prompt_mode = prompt_mode

        # ========== 1. 潜在模式仓库 & 全局编码器 ==========
        if prompt_mode == "pattern":
            self.pattern_bank = nn.Parameter(torch.randn(num_patterns, embed_dim))
            # cur_feat[2] 256dim 直接全局编码 → 每 query 独立 pattern 权重
            self.global_encoder = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(embed_dim, embed_dim),
                nn.ReLU(inplace=True),
                nn.Linear(embed_dim, num_queries * num_patterns)
            )

        # ========== 2. Refiner ==========
        if prompt_mode in ("pattern", "learned_refine"):
            decoder_layer = nn.TransformerDecoderLayer(
                embed_dim, nhead, dim_feedforward=1024, batch_first=True
            )
            self.refiner = nn.TransformerDecoder(decoder_layer, num_layers=2)

        # ========== 3. 可学习 queries ==========
        if prompt_mode == "learned_queries":
            self.learned_queries = nn.Parameter(torch.randn(1, num_queries, embed_dim))
        elif prompt_mode == "learned_refine":
            self.learned_queries = nn.Parameter(torch.randn(1, num_queries, embed_dim))

        # ========== 4. 输出投影 ==========
        self.output_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, condition_feat):
        """
        condition_feat: [B, 256, H, W]  cur_feat[2] 或 feat_conditioned
        returns:
            prompts: [B, num_queries, embed_dim]
            pattern_weights: [B, num_queries, num_patterns] or None
        """
        B = condition_feat.shape[0]

        # ---------- pattern 模式 ----------
        if self.prompt_mode == "pattern":
            # Step A: 全局编码 → 每 query 独立 pattern 权重
            w_flat = self.global_encoder(condition_feat)                    # [B, n*m]
            pattern_weights = w_flat.view(B, self.num_queries, self.num_patterns)
            pattern_weights = torch.softmax(pattern_weights, dim=-1)        # [B, n, m]
            # 每个 query 独立匹配 pattern_bank
            init_queries = torch.matmul(pattern_weights, F.normalize(self.pattern_bank, p=2, dim=-1))  # [B, n, d]

            # Step B: 局部特征精炼
            feat_flatten = condition_feat.flatten(2).permute(0, 2, 1)       # [B, H*W, d]
            refined_hs = self.refiner(init_queries, feat_flatten)           # [B, n, d]
            prompts = self.output_proj(refined_hs)
            return prompts, pattern_weights

        # ---------- learned_refine 模式 ----------
        elif self.prompt_mode == "learned_refine":
            init_queries = self.learned_queries.expand(B, -1, -1)   # [B, n, d]
            feat_flatten = condition_feat.flatten(2).permute(0, 2, 1)
            refined = self.refiner(init_queries, feat_flatten)
            prompts = self.output_proj(refined)
            return prompts, None

        # ---------- learned_queries 模式（无提炼） ----------
        elif self.prompt_mode == "learned_queries":
            queries = self.learned_queries.expand(B, -1, -1)
            prompts = self.output_proj(queries)
            return prompts, None

        # ---------- sparse 模式（全零 prompt，无参数无提炼） ----------
        elif self.prompt_mode == "sparse":
            prompts = torch.zeros(B, self.num_queries, self.embed_dim, device=condition_feat.device)
            return prompts, None

        else:
            raise ValueError(f"Unknown prompt_mode: {self.prompt_mode}")

class rdvsod(nn.Module):
    def __init__(self, args, device):
        super().__init__()
        self.device = device
        self.args = args
        self.enable_memory = getattr(args, 'enable_memory', True)
        self.prompt_mode = getattr(args, 'prompt_mode', 'pattern')
        self.sam2 = build_sam2_video_predictor(
            config_file=args.sam2_config, 
            ckpt_path=args.sam2_ckpt,
            device=device, 
            mode='train'
        )
        self.encoder_adapter0 = nn.Sequential(nn.Conv2d(1, 3, (3, 3), padding=(1, 1), bias=True),
                                      nn.ReLU(), nn.Conv2d(3, 3, 1))

        # --- 2. Encoder Trunk 配置 ---
        self.encoder_mode = getattr(args, 'encoder_mode', 'full')
        trunk = self.sam2.image_encoder.trunk
        self.orig_blocks = trunk.blocks  # 保留原始 SAM2 blocks
        self.stage_ends = [1, 7, 43, 47]

        self.use_lora = self.encoder_mode in ('full', 'lora_only')
        self.use_gpm  = self.encoder_mode in ('full', 'gpm_only')

        if self.use_lora:
            self.mcp_blocks = nn.ModuleList([
                FinalDualStreamLoRABlock(
                    b, rank=getattr(args, 'lora_rank', 8),
                    dilation_rates=getattr(args, 'dilation_rates', (1, 2, 3))
                ) for b in trunk.blocks
            ])
        else:
            self.mcp_blocks = None

        # 决定使用哪种 blocks (LoRA 或原始)
        trunk.blocks = self.mcp_blocks if self.use_lora else self.orig_blocks

        if self.use_gpm:
            ref_blocks = self.mcp_blocks if self.use_lora else self.orig_blocks
            if self.use_lora:
                dims = [ref_blocks[i].orig.dim_out for i in self.stage_ends]
            else:
                dims = [ref_blocks[i].dim_out for i in self.stage_ends]
            self.gpms = nn.ModuleList([EfficientGPM(d) for d in dims])
        else:
            self.gpms = None
        # print(f"Detected stage dimensions: {dims}") # 建议打印一下，通常应该是 [144, 288, 576, 1152] 这种倍数
        FPNdimouts = [256, 256, 256] # 需要根据实际输出调整，通常是 [C//8, C//4, C//2, C] 这种关系
        # --- 4. 辅助预测头与 Prompt 生成 ---
        self.aux_mixers = nn.ModuleList([
            AuxMixer(d) for d in FPNdimouts # dims 分别对应 [1, 7, 43, 47] 层结束后的维度
        ])
        self.C = self.sam2.hidden_dim
        self.mem_dim = self.sam2.mem_dim
        self.num_video_queries = args.num_video_queries
        num_patterns = getattr(args, 'num_patterns', 16)
        self.prompt_generator = PaQDynamicPrompter(
            embed_dim=256,
            num_patterns=num_patterns,
            num_queries=self.num_video_queries,
            prompt_mode=self.prompt_mode
        )
        # --- 5. 内存管理 ---
        self.max_vis_frames = 6   # 对应 SAM2 的 num_maskmem - 1
        self.max_ptr_frames = 6   # 视觉/指针统一为 6 帧滑窗
        self.mem_stride = 1      # 1=每帧存，>1=隔N帧存（第0帧必存）
    def set_mem_stride(self, stride):
        self.mem_stride = stride
    def reset_memory(self):
        """
        回归原生 SAM2 逻辑，清空记忆池
        """
        
        self.frame_counter = 0
        self.memory_bank = {
            "vision_features": [],    # 存放特征 [C, H, W]
            "vision_pos_enc": [],     # 存放空间位置编码 [C, H, W]
            "vis_frame_indices": [],  # 专门存放视觉对应的真实帧号

            "obj_ptr": [],            # 存放对象指针 [C_ptr]
            "ptr_frame_indices": []   # 专门存放指针对应的真实帧号
        }

    def sam2_image_encoder(self, rgb, d):
        d_reshape = self.encoder_adapter0(d)
        v = self.sam2.image_encoder.trunk.patch_embed(rgb)
        d = self.sam2.image_encoder.trunk.patch_embed(d_reshape)

        v = v + self.sam2.image_encoder.trunk._get_pos_embed(v.shape[1:3])
        d = d + self.sam2.image_encoder.trunk._get_pos_embed(d.shape[1:3])

        blocks = self.sam2.image_encoder.trunk.blocks

        if self.use_lora:
            stage_outputs = []
            for i, block in enumerate(blocks):
                v, d = block(v, d)
                if i in self.stage_ends:
                    stage_outputs.append((v, d))
        elif self.use_gpm:
            # gpm_only: v,d 各自过原始 blocks
            stage_outputs = []
            for i, block in enumerate(blocks):
                v = checkpoint(block, v, use_reentrant=False)
                d = checkpoint(block, d, use_reentrant=False)
                if i in self.stage_ends:
                    stage_outputs.append((v, d))
        else:
            # no_loragpm: 只用 v
            stage_outputs = []
            for i, block in enumerate(blocks):
                v = checkpoint(block, v, use_reentrant=False)
                if i in self.stage_ends:
                    stage_outputs.append(v)

        if self.use_gpm:
            fused_feats_for_neck = []
            for i, (vf, df) in enumerate(stage_outputs):
                fused_feats_for_neck.append(self.gpms[i](vf, df))  # GPM outputs NCHW
        else:
            # 无 GPM：原始 block 输出是 NHWC，需转 NCHW
            fused_feats_for_neck = []
            for item in stage_outputs:
                f = item[0] if isinstance(item, tuple) else item
                fused_feats_for_neck.append(f.permute(0, 3, 1, 2).contiguous())

        final_feats, aux_masks, pos_enc = self.prepare_backbone_features([f.clone() for f in fused_feats_for_neck])
        return final_feats, aux_masks, pos_enc

    def prepare_backbone_features(self, multiscale_feats):
        # 调用 SAM2 Neck 和投影层，同时获取 features 和 pos
        features, pos = self.sam2.image_encoder.neck(multiscale_feats)
        # 如果设置了 scalp，必须同时切片 features 和 pos 保持对齐
        if self.sam2.image_encoder.scalp > 0:
            features = features[: -self.sam2.image_encoder.scalp]
            pos = pos[: -self.sam2.image_encoder.scalp]  # 新增：对齐位置编码
        aux_masks = []
        for i, feat in enumerate(features):
            mask = self.aux_mixers[i](feat)
            aux_masks.append(mask)    
        if len(features) > 1:
            features[0] = self.sam2.sam_mask_decoder.conv_s0(features[0])
            features[1] = self.sam2.sam_mask_decoder.conv_s1(features[1])
            
        return features, aux_masks, pos  
    
    def forward(self, imgs, depths, is_training=True, epoch=0, reset_at_start=True):
        if reset_at_start:
            self.reset_memory()
        
        bsz, T, _, h, w = imgs.shape
        imgs_flat = imgs.view(-1, 3, h, w).contiguous()
        depths_flat = depths.view(-1, 1, h, w).contiguous()
        
        # 1. Encoder 阶段
        # ✨ 修改 1：同时接收返回的 pos_enc_list
        feats_list, aux_raw_masks, pos_enc = self.sam2_image_encoder(imgs_flat, depths_flat)
        for i in range(len(feats_list)):
            c, hf, wf = feats_list[i].shape[1:]
            feats_list[i] = feats_list[i].view(bsz, T, c, hf, wf)
            c, hp, wp = pos_enc[i].shape[1:]
            pos_enc[i] = pos_enc[i].view(bsz, T, c, hp, wp) 
        frames_pred = []
        intermediate_mask_list = []
        
        if is_training:
            # 这里的辅助掩码处理保持不变，用于监督训练
            for stage_mask in aux_raw_masks:
                stage_mask = F.interpolate(stage_mask, size=(h, w), mode="bilinear", align_corners=False)
                stage_mask = stage_mask.reshape(bsz, T, h, w) 
                intermediate_mask_list.append(stage_mask)
        
        # 2. 逐帧循环 (Temporal Loop)
        for ti in range(T):
            # 获取当前帧特征 (Level 2 是主特征, Level 0-1 是高分辨率补偿)
            curr_feats = [feats_list[i][:, ti] for i in range(3)]      # 每个 [B, C_i, H_i, W_i]
            curr_pos_enc = [pos_enc[i][:, ti] for i in range(3)]       # 每个 [B, C_i, H_i, W_i]
            # --- A. 记忆读取 (Memory Reading) ---
            feat_conditioned = curr_feats[2]  # Level 2 主特征
            high_res_feats = curr_feats[:2]   # Level 0-1 高分辨率特征
            image_pe = self.sam2.sam_prompt_encoder.get_dense_pe().expand(bsz, -1, -1, -1)

            # 尺寸对齐 (防止特征图分辨率改变)
            hf, wf = feat_conditioned.shape[-2:]
            if image_pe.shape[-2:] != (hf, wf):
                image_pe = F.interpolate(image_pe, size=(hf, wf), mode="bilinear", align_corners=False)
            if self.enable_memory and len(self.memory_bank["vision_features"]) > 0:
                # 1. 分别打包（N_vis 此时为 6，N_ptr 此时可能长达 16）
                mem_v = torch.stack(self.memory_bank["vision_features"], dim=0)   # [N_vis, B, C, H, W]
                mem_p = torch.stack(self.memory_bank["vision_pos_enc"], dim=0)    # [N_vis, B, C, H, W]
                mem_ptr = torch.stack(self.memory_bank["obj_ptr"], dim=0)         # [N_ptr, B, C_ptr]

                device = imgs.device
                B = mem_v.shape[1]

                # ==========================================================
                # 🎯 视觉轨道处理：滑动窗口相对倒序（符合SAM2只看最近局部视觉的设定）
                # ==========================================================
                N_vis = mem_v.shape[0]
                # 为这 N_vis 帧生成平滑、绝对不越界的离散倒序索引 [N_vis, N_vis-1, ..., 1]
                aligned_vis_time = torch.arange(N_vis, 0, -1, device=device, dtype=torch.long)
                
                # 查表拿到官方预训练的视觉时序编码
                time_pe = self.sam2.maskmem_tpos_enc[aligned_vis_time]
                time_pe_expanded = time_pe.view(time_pe.shape[0], 1, -1, 1, 1)
                mem_p = mem_p + time_pe_expanded

                # 展平视觉特征以符合 memory_attention 的输入要求
                _, _, C, Hf, Wf = mem_v.shape
                memory_tokens = mem_v.view(N_vis, B, C, Hf * Wf).permute(0, 3, 1, 2).reshape(-1, B, C)
                memory_pos = mem_p.view(N_vis, B, C, Hf * Wf).permute(0, 3, 1, 2).reshape(-1, B, C)
                
                # ==========================================================
                # 🎯 指针轨道处理：跨越时空的 16 帧长序列（符合SAM2长效绝对时空锚点设定）
                # ==========================================================
                N_ptr = mem_ptr.shape[0]  
                C_ptr = mem_ptr.shape[-1]
                mem_dim = memory_tokens.shape[2] # 通常是 64

                # 按照 SAM 2 语义，将 1 个高维 C_ptr 指针切分为多个低维 token
                if mem_dim < C_ptr:
                    num_split = C_ptr // mem_dim
                    ptr_tokens = mem_ptr.view(N_ptr, B, num_split, mem_dim)
                    ptr_tokens = ptr_tokens.permute(0, 2, 1, 3).flatten(0, 1) # 形状变为 [N_ptr * num_split, B, mem_dim]
                else:
                    ptr_tokens = mem_ptr 
                    num_split = 1

                if getattr(self.sam2, 'use_obj_ptrs_in_encoder', True):
                    ptr_indices = torch.tensor(self.memory_bank["ptr_frame_indices"], device=device)
                    rel_time = ti - ptr_indices
                    
                    # 归一化基数（根据指针的最大容量设定，通常训练为 16）
                    t_diff_max = max(self.max_ptr_frames, 1)
                    tpos_dim = C_ptr if getattr(self.sam2, 'proj_tpos_enc_in_obj_ptrs', False) else mem_dim
                    
                    # 核心：使用真实的跨度输入 get_1d_sine_pe 正弦编码函数（完美外推，绝不越界）
                    obj_pos_indices = rel_time.float()
                    ptr_time_pe = get_1d_sine_pe(obj_pos_indices / t_diff_max, dim=tpos_dim)
                    
                    # 如果模型有指针位置投影层，进行映射
                    if hasattr(self.sam2, 'obj_ptr_tpos_proj'):
                        ptr_time_pe = self.sam2.obj_ptr_tpos_proj(ptr_time_pe) 

                    if mem_dim < C_ptr:
                        ptr_time_pe = ptr_time_pe.repeat_interleave(num_split, dim=0)

                    ptr_pos = ptr_time_pe.unsqueeze(1).expand(-1, B, mem_dim)
                else:
                    ptr_pos = torch.zeros_like(ptr_tokens)

                # ==========================================================
                # 3. 完美拼装：局部视觉信息（长时滑窗） + 全局指针信息（16帧长序列码）
                # ==========================================================
                final_memory_tokens = torch.cat([memory_tokens, ptr_tokens], dim=0)
                final_memory_pos = torch.cat([memory_pos, ptr_pos], dim=0)
                
                # 准备 Query
                q = feat_conditioned.flatten(2).permute(2, 0, 1)
                q_pe = image_pe.flatten(2).permute(2, 0, 1)

                # 执行 Cross-Attention
                f_attended = self.sam2.memory_attention(
                    curr=q,
                    curr_pos=q_pe,
                    memory=final_memory_tokens,
                    memory_pos=final_memory_pos,
                    num_obj_ptr_tokens=ptr_tokens.shape[0]
                )
                feat_conditioned = f_attended.permute(1, 2, 0).view_as(feat_conditioned)
            prompts, pattern_weights = self.prompt_generator(feat_conditioned)
            dense_embeddings = self.sam2.sam_prompt_encoder.no_mask_embed.weight.reshape(1, -1, 1, 1).expand(bsz, -1, hf, wf).contiguous()
            
            low_res_masks, ious, sam_output_tokens, object_score_logits = self.sam2.sam_mask_decoder(
                image_embeddings=feat_conditioned,
                image_pe=image_pe,
                sparse_prompt_embeddings=prompts,
                dense_prompt_embeddings=dense_embeddings,
                multimask_output=True,
                repeat_image=False,
                high_res_features=high_res_feats
            )

            # 选择最优 Mask 并生成对象指针
            best_idx = torch.argmax(ious, dim=-1)
            batch_inds = torch.arange(bsz, device=self.device)
            selected_token = sam_output_tokens[batch_inds, best_idx]
            obj_ptr = self.sam2.obj_ptr_proj(selected_token)

            # Mask 后处理
            best_masks = low_res_masks[batch_inds, best_idx].unsqueeze(1)
            
            
            # --- C. 记忆编码与更新 (Memory Encoding & Bank Update) ---
            current_mask_probs = F.interpolate(best_masks, size=(h, w), mode='bilinear', align_corners=False)
            frames_pred.append(current_mask_probs)
            current_mask_probs = torch.sigmoid(current_mask_probs)
                # 关键修复：SAM2 memory_encoder 预期输入是原图尺寸 (h, w) 的 mask
                # 它内部自带 16 倍下采样，如果在这里手动缩小会报 size mismatch (32/16=2)
            mask_for_mem = current_mask_probs
            mem_out = None
            if self.enable_memory:
                mem_out = self.sam2.memory_encoder(
                    pix_feat=curr_feats[2],  # Level 2 主特征
                    masks=mask_for_mem,
                    skip_mask_sigmoid=True # 因为已经手动做了 sigmoid 和加权
                )
            # -----------------------------------------
            # 1. 更新视觉记忆 + 指针记忆 (mem_stride 控制存储频率)
            # -----------------------------------------
            if self.enable_memory and (
                self.frame_counter == 0 or (self.frame_counter % self.mem_stride) == 0
            ):
                # 使用 clip 内相对位置 ti，配合随机帧采样更稳定
                self.memory_bank["vision_features"].append(mem_out["vision_features"])
                self.memory_bank["vision_pos_enc"].append(mem_out["vision_pos_enc"][-1])
                self.memory_bank["vis_frame_indices"].append(ti)
                self.memory_bank["obj_ptr"].append(obj_ptr)
                self.memory_bank["ptr_frame_indices"].append(ti)
            self.frame_counter += 1

            if self.enable_memory:
                # 视觉队列溢出检测（保持最近 max_mem_frames 帧）
                if len(self.memory_bank["vision_features"]) > self.max_vis_frames:
                    self.memory_bank["vision_features"].pop(0)
                    self.memory_bank["vision_pos_enc"].pop(0)
                    self.memory_bank["vis_frame_indices"].pop(0)
                # 指针队列溢出检测（保持最近 max_ptr_frames 帧）
                if len(self.memory_bank["obj_ptr"]) > self.max_ptr_frames:
                    self.memory_bank["obj_ptr"].pop(0)
                    self.memory_bank["ptr_frame_indices"].pop(0)

        # 3. 结果汇总
        final_masks = torch.stack(frames_pred, dim=1).squeeze(2) 
        return (intermediate_mask_list, final_masks, prompts, pattern_weights) if is_training else final_masks