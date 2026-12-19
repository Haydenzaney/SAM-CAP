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
        self.dw_conv = nn.Conv2d(dim, dim, 7, padding=3, groups=dim) # Local spatial context
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        
        # Lightweight channel interaction
        self.channel_interact = nn.Sequential(
            nn.Linear(dim * 2, dim // 8), # Bottleneck channel gate
            nn.GELU(),
            nn.Linear(dim // 8, dim),
            nn.Sigmoid()
        )
        self.proj = nn.Linear(dim, dim)
        self.gamma = nn.Parameter(torch.zeros(1)) # Preserve pretrained features at startup

    def forward(self, T_v, T_a):
        # T_v, T_a: [B, H, W, C]
        identity = T_v
        
        # Spatial enhancement
        v_feat = self.dw_conv(T_v.permute(0,3,1,2)).permute(0,2,3,1)
        # Use global auxiliary-modality context to gate the visual features
        combined_gap = torch.cat([self.avg_pool(T_v.permute(0,3,1,2)), 
                                  self.avg_pool(T_a.permute(0,3,1,2))], dim=1).flatten(1)
        gate = self.channel_interact(combined_gap).unsqueeze(1).unsqueeze(1)
        
        # Residual modality-guided fusion
        out = identity + self.gamma * self.proj(v_feat * gate)
        return out.permute(0,3,1,2)

class DilatedInteractionAdapter(nn.Module):
    def __init__(self, dim, dim_out, rank=64, dilation_rates=(1, 2, 3)):
        super().__init__()
        if len(dilation_rates) != 3 or any(d < 1 for d in dilation_rates):
            raise ValueError('dilation_rates must contain three positive integers')
        d1, d2, d3 = dilation_rates
        # Project the two modalities into a shared low-rank space
        self.down_proj = nn.Conv2d(dim * 2, rank, 1, bias=False)
        
        # Multi-scale depthwise dilated convolutions
        self.conv_d1 = nn.Conv2d(rank, rank, 3, padding=d1, dilation=d1, groups=rank, bias=False)
        self.conv_d2 = nn.Conv2d(rank, rank, 3, padding=d2, dilation=d2, groups=rank, bias=False)
        self.conv_d3 = nn.Conv2d(rank, rank, 3, padding=d3, dilation=d3, groups=rank, bias=False)
        
        # Fuse the scales and restore both modality dimensions
        self.fuse = nn.Conv2d(rank * 3, rank, 1, bias=False)
        self.up_proj = nn.Conv2d(rank, dim_out * 2, 1, bias=False)
        self.act = nn.GELU()
        
    def forward(self, v, d):
        # v, d: [B, C, H, W]
        v = v.permute(0,3,1,2).contiguous()
        d = d.permute(0,3,1,2).contiguous()
        x = torch.cat([v, d], dim=1)
        x = self.down_proj(x)
        
        # Parallel dilated branches
        x1 = self.conv_d1(x)
        x2 = self.conv_d2(x)
        x3 = self.conv_d3(x)
        
        # Multi-scale feature fusion
        out = self.act(self.fuse(torch.cat([x1, x2, x3], dim=1)))
        out = self.up_proj(out)
        out = out.permute(0, 2, 3, 1).contiguous()
        v_out, d_out = torch.chunk(out, 2, dim=-1)
        return v_out, d_out
class FinalDualStreamLoRABlock(nn.Module):
    def __init__(self, original_block, rank=8, dilation_rates=(1, 2, 3)):
        super().__init__()
        self.orig = original_block 
        # Cross-modal residual adapter
        self.parallel_lora = DilatedInteractionAdapter(
            dim=self.orig.dim, dim_out=self.orig.dim_out, rank=rank,
            dilation_rates=dilation_rates
        )

    def _original_run_block_part(self, x, part_type="attn"):
        """Run the original SAM2 attention or MLP sub-block."""
        if part_type == "attn":
            shortcut = x
            x = self.orig.norm1(x)
            if self.orig.dim != self.orig.dim_out: 
                # Reuse SAM2's projection and pooling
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
            # Normalize both modalities with the shared pretrained norm
            v_norm = self.orig.norm1(v_in)
            d_norm = self.orig.norm1(d_in)

            # Shared pretrained attention path
            v_attn = self._original_run_block_part(v_in, part_type="attn")
            d_attn = self._original_run_block_part(d_in, part_type="attn")
            if self.orig.dim != self.orig.dim_out: 
                v_norm = do_pool(v_norm, self.orig.pool)
                d_norm = do_pool(d_norm, self.orig.pool)
            # Cross-modal adapter path
            v_feat, d_feat = self.parallel_lora(v_norm, d_norm)
            # Residual cross-modal interaction
            v_mid = v_attn + v_feat
            d_mid = d_attn + d_feat

            # Shared pretrained MLP path
            v_out = self._original_run_block_part(v_mid, part_type="mlp")
            d_out = self._original_run_block_part(d_mid, part_type="mlp")

            return v_out, d_out

        return checkpoint(_inner_forward, v, d, use_reentrant=False)

class PaQDynamicPrompter(nn.Module):
    def __init__(self, embed_dim=256, num_patterns=16, num_queries=8, nhead=8, prompt_mode="pattern"):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_patterns = num_patterns
        self.num_queries = num_queries
        self.prompt_mode = prompt_mode

        # Learnable pattern bank and global feature encoder
        if prompt_mode == "pattern":
            self.pattern_bank = nn.Parameter(torch.randn(num_patterns, embed_dim))
            # Predict independent pattern weights for every query
            self.global_encoder = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(embed_dim, embed_dim),
                nn.ReLU(inplace=True),
                nn.Linear(embed_dim, num_queries * num_patterns)
            )

        # Transformer refinement for pattern-composed or learned queries
        if prompt_mode in ("pattern", "learned_refine"):
            decoder_layer = nn.TransformerDecoderLayer(
                embed_dim, nhead, dim_feedforward=1024, batch_first=True
            )
            self.refiner = nn.TransformerDecoder(decoder_layer, num_layers=2)

        # Learned-query ablations
        if prompt_mode == "learned_queries":
            self.learned_queries = nn.Parameter(torch.randn(1, num_queries, embed_dim))
        elif prompt_mode == "learned_refine":
            self.learned_queries = nn.Parameter(torch.randn(1, num_queries, embed_dim))

        # Output projection
        self.output_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, condition_feat):
        """
        condition_feat: [B, 256, H, W] main or memory-conditioned FPN features
        returns:
            prompts: [B, num_queries, embed_dim]
            pattern_weights: [B, num_queries, num_patterns] or None
        """
        B = condition_feat.shape[0]

        # Pattern-query prompting
        if self.prompt_mode == "pattern":
            # Global encoding produces per-query pattern weights
            w_flat = self.global_encoder(condition_feat)                    # [B, n*m]
            pattern_weights = w_flat.view(B, self.num_queries, self.num_patterns)
            pattern_weights = torch.softmax(pattern_weights, dim=-1)        # [B, n, m]
            # Compose initial queries from normalized pattern prototypes
            init_queries = torch.matmul(pattern_weights, F.normalize(self.pattern_bank, p=2, dim=-1))  # [B, n, d]

            # Refine composed queries with local feature tokens
            feat_flatten = condition_feat.flatten(2).permute(0, 2, 1)       # [B, H*W, d]
            refined_hs = self.refiner(init_queries, feat_flatten)           # [B, n, d]
            prompts = self.output_proj(refined_hs)
            return prompts, pattern_weights

        # Learned queries with feature refinement
        elif self.prompt_mode == "learned_refine":
            init_queries = self.learned_queries.expand(B, -1, -1)   # [B, n, d]
            feat_flatten = condition_feat.flatten(2).permute(0, 2, 1)
            refined = self.refiner(init_queries, feat_flatten)
            prompts = self.output_proj(refined)
            return prompts, None

        # Learned queries without refinement
        elif self.prompt_mode == "learned_queries":
            queries = self.learned_queries.expand(B, -1, -1)
            prompts = self.output_proj(queries)
            return prompts, None

        # Zero sparse-prompt ablation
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

        # Configure the encoder trunk
        self.encoder_mode = getattr(args, 'encoder_mode', 'full')
        trunk = self.sam2.image_encoder.trunk
        self.orig_blocks = trunk.blocks  # Original SAM2 blocks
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

        # Select wrapped or original blocks for the encoder ablation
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
        # Prompt generation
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
        # Native SAM2 memory settings
        self.max_vis_frames = 6   # SAM2 num_maskmem - 1
        self.max_ptr_frames = 6   # Sliding window for object pointers
        self.mem_stride = 1      # Store every frame by default; frame zero is always stored
    def set_mem_stride(self, stride):
        self.mem_stride = stride
    def reset_memory(self):
        """Clear native SAM2 visual and object-pointer memory."""
        
        self.frame_counter = 0
        self.memory_bank = {
            "vision_features": [],    # Features [C, H, W]
            "vision_pos_enc": [],     # Spatial position encodings [C, H, W]
            "vis_frame_indices": [],  # Original indices for visual memory frames

            "obj_ptr": [],            # Object pointers [C_ptr]
            "ptr_frame_indices": []   # Original indices for object-pointer frames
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
            # gpm_only: run both modalities through the original blocks
            stage_outputs = []
            for i, block in enumerate(blocks):
                v = checkpoint(block, v, use_reentrant=False)
                d = checkpoint(block, d, use_reentrant=False)
                if i in self.stage_ends:
                    stage_outputs.append((v, d))
        else:
            # no_loragpm: run only the visual branch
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
            # Convert NHWC block outputs to NCHW when GPM is disabled
            fused_feats_for_neck = []
            for item in stage_outputs:
                f = item[0] if isinstance(item, tuple) else item
                fused_feats_for_neck.append(f.permute(0, 3, 1, 2).contiguous())

        final_feats, pos_enc = self.prepare_backbone_features([f.clone() for f in fused_feats_for_neck])
        return final_feats, pos_enc

    def prepare_backbone_features(self, multiscale_feats):
        # Apply the SAM2 FPN neck and retain aligned position encodings
        features, pos = self.sam2.image_encoder.neck(multiscale_feats)
        # Slice features and position encodings together when scalp is enabled
        if self.sam2.image_encoder.scalp > 0:
            features = features[: -self.sam2.image_encoder.scalp]
            pos = pos[: -self.sam2.image_encoder.scalp]  # Keep positional features aligned
        if len(features) > 1:
            features[0] = self.sam2.sam_mask_decoder.conv_s0(features[0])
            features[1] = self.sam2.sam_mask_decoder.conv_s1(features[1])
            
        return features, pos
    
    def forward(self, imgs, depths, is_training=True, epoch=0, reset_at_start=True):
        if reset_at_start:
            self.reset_memory()
        
        bsz, T, _, h, w = imgs.shape
        imgs_flat = imgs.view(-1, 3, h, w).contiguous()
        depths_flat = depths.view(-1, 1, h, w).contiguous()
        
        # Encode all frames jointly, then decode them in temporal order
        feats_list, pos_enc = self.sam2_image_encoder(imgs_flat, depths_flat)
        for i in range(len(feats_list)):
            c, hf, wf = feats_list[i].shape[1:]
            feats_list[i] = feats_list[i].view(bsz, T, c, hf, wf)
            c, hp, wp = pos_enc[i].shape[1:]
            pos_enc[i] = pos_enc[i].view(bsz, T, c, hp, wp) 
        frames_pred = []
        for ti in range(T):
            # E1/E2 supply high-resolution decoder features; E3 is the main feature
            curr_feats = [feats_list[i][:, ti] for i in range(3)]      # [B, C_i, H_i, W_i]
            curr_pos_enc = [pos_enc[i][:, ti] for i in range(3)]       # [B, C_i, H_i, W_i]
            feat_conditioned = curr_feats[2]  # Main E3 feature
            high_res_feats = curr_feats[:2]   # E1/E2 high-resolution features
            image_pe = self.sam2.sam_prompt_encoder.get_dense_pe().expand(bsz, -1, -1, -1)

            # Align dense positional embeddings with the main feature map
            hf, wf = feat_conditioned.shape[-2:]
            if image_pe.shape[-2:] != (hf, wf):
                image_pe = F.interpolate(image_pe, size=(hf, wf), mode="bilinear", align_corners=False)
            if self.enable_memory and len(self.memory_bank["vision_features"]) > 0:
                # Pack recent visual memory and longer object-pointer memory
                mem_v = torch.stack(self.memory_bank["vision_features"], dim=0)   # [N_vis, B, C, H, W]
                mem_p = torch.stack(self.memory_bank["vision_pos_enc"], dim=0)    # [N_vis, B, C, H, W]
                mem_ptr = torch.stack(self.memory_bank["obj_ptr"], dim=0)         # [N_ptr, B, C_ptr]

                device = imgs.device
                B = mem_v.shape[1]

                # Visual memory uses reverse relative ages for the recent sliding window
                N_vis = mem_v.shape[0]
                # Assign bounded reverse-time indices to the recent visual frames
                aligned_vis_time = torch.arange(N_vis, 0, -1, device=device, dtype=torch.long)
                
                # Apply SAM2's pretrained visual temporal encoding
                time_pe = self.sam2.maskmem_tpos_enc[aligned_vis_time]
                time_pe_expanded = time_pe.view(time_pe.shape[0], 1, -1, 1, 1)
                mem_p = mem_p + time_pe_expanded

                # Flatten visual features for memory attention
                _, _, C, Hf, Wf = mem_v.shape
                memory_tokens = mem_v.view(N_vis, B, C, Hf * Wf).permute(0, 3, 1, 2).reshape(-1, B, C)
                memory_pos = mem_p.view(N_vis, B, C, Hf * Wf).permute(0, 3, 1, 2).reshape(-1, B, C)
                
                # Object pointers retain longer-range temporal context
                N_ptr = mem_ptr.shape[0]  
                C_ptr = mem_ptr.shape[-1]
                mem_dim = memory_tokens.shape[2] # Native SAM2 memory width

                # Split each high-dimensional pointer into native-width memory tokens
                if mem_dim < C_ptr:
                    num_split = C_ptr // mem_dim
                    ptr_tokens = mem_ptr.view(N_ptr, B, num_split, mem_dim)
                    ptr_tokens = ptr_tokens.permute(0, 2, 1, 3).flatten(0, 1) # [N_ptr * num_split, B, mem_dim]
                else:
                    ptr_tokens = mem_ptr 
                    num_split = 1

                if getattr(self.sam2, 'use_obj_ptrs_in_encoder', True):
                    ptr_indices = torch.tensor(self.memory_bank["ptr_frame_indices"], device=device)
                    rel_time = ti - ptr_indices
                    
                    # Normalize relative pointer times by the pointer-window capacity
                    t_diff_max = max(self.max_ptr_frames, 1)
                    tpos_dim = C_ptr if getattr(self.sam2, 'proj_tpos_enc_in_obj_ptrs', False) else mem_dim
                    
                    # Sinusoidal encoding supports temporal spans beyond the training window
                    obj_pos_indices = rel_time.float()
                    ptr_time_pe = get_1d_sine_pe(obj_pos_indices / t_diff_max, dim=tpos_dim)
                    
                    # Apply SAM2's optional pointer-time projection
                    if hasattr(self.sam2, 'obj_ptr_tpos_proj'):
                        ptr_time_pe = self.sam2.obj_ptr_tpos_proj(ptr_time_pe) 

                    if mem_dim < C_ptr:
                        ptr_time_pe = ptr_time_pe.repeat_interleave(num_split, dim=0)

                    ptr_pos = ptr_time_pe.unsqueeze(1).expand(-1, B, mem_dim)
                else:
                    ptr_pos = torch.zeros_like(ptr_tokens)

                # Concatenate local visual tokens with longer-range pointer tokens
                final_memory_tokens = torch.cat([memory_tokens, ptr_tokens], dim=0)
                final_memory_pos = torch.cat([memory_pos, ptr_pos], dim=0)
                
                # Prepare current-frame queries
                q = feat_conditioned.flatten(2).permute(2, 0, 1)
                q_pe = image_pe.flatten(2).permute(2, 0, 1)

                # Attend to native visual and object-pointer memory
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

            # Select the best mask and create its object pointer
            best_idx = torch.argmax(ious, dim=-1)
            batch_inds = torch.arange(bsz, device=self.device)
            selected_token = sam_output_tokens[batch_inds, best_idx]
            obj_ptr = self.sam2.obj_ptr_proj(selected_token)

            # Resize the selected mask to the input resolution
            best_masks = low_res_masks[batch_inds, best_idx].unsqueeze(1)
            
            
            # Encode the prediction into native SAM2 memory
            current_mask_probs = F.interpolate(best_masks, size=(h, w), mode='bilinear', align_corners=False)
            frames_pred.append(current_mask_probs)
            current_mask_probs = torch.sigmoid(current_mask_probs)
                # MemoryEncoder expects an input-resolution mask and downsamples internally
            mask_for_mem = current_mask_probs
            mem_out = None
            if self.enable_memory:
                mem_out = self.sam2.memory_encoder(
                    pix_feat=curr_feats[2],  # Main E3 feature
                    masks=mask_for_mem,
                    skip_mask_sigmoid=True # Probabilities were computed above
                )
            # Update visual and pointer memory at the configured stride
            if self.enable_memory and (
                self.frame_counter == 0 or (self.frame_counter % self.mem_stride) == 0
            ):
                # Clip-relative indices remain consistent with random clip sampling
                self.memory_bank["vision_features"].append(mem_out["vision_features"])
                self.memory_bank["vision_pos_enc"].append(mem_out["vision_pos_enc"][-1])
                self.memory_bank["vis_frame_indices"].append(ti)
                self.memory_bank["obj_ptr"].append(obj_ptr)
                self.memory_bank["ptr_frame_indices"].append(ti)
            self.frame_counter += 1

            if self.enable_memory:
                # Keep only the most recent visual memory frames
                if len(self.memory_bank["vision_features"]) > self.max_vis_frames:
                    self.memory_bank["vision_features"].pop(0)
                    self.memory_bank["vision_pos_enc"].pop(0)
                    self.memory_bank["vis_frame_indices"].pop(0)
                # Keep only the most recent object pointers
                if len(self.memory_bank["obj_ptr"]) > self.max_ptr_frames:
                    self.memory_bank["obj_ptr"].pop(0)
                    self.memory_bank["ptr_frame_indices"].pop(0)

        # Stack per-frame predictions
        final_masks = torch.stack(frames_pred, dim=1).squeeze(2) 
        return final_masks, pattern_weights