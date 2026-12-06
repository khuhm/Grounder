import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from einops import rearrange
import math

class AdaIN3d(nn.Module):
    """독립적으로 사용할 수 있는 AdaIN 모듈"""
    def __init__(self, num_features, text_dim, bottleneck_ratio=4):
        super().__init__()
        self.norm = nn.InstanceNorm3d(num_features, affine=False)
        hidden_dim = max(text_dim // bottleneck_ratio, num_features)
        
        self.text_mlp = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.GELU(approximate='none'),
            nn.Linear(hidden_dim, num_features * 2) # gamma, beta
        )
        # 초기 변조가 기존 네트워크 흐름을 망치지 않도록 0으로 초기화하는 것이 좋습니다.
        nn.init.zeros_(self.text_mlp[-1].weight)
        nn.init.zeros_(self.text_mlp[-1].bias)

    def forward(self, x, text_emb):
        out = self.norm(x)
        B, C = out.shape[:2]
        
        cond = self.text_mlp(text_emb)
        gamma, beta = torch.split(cond, C, dim=1)
        gamma = gamma.view(B, C, 1, 1, 1)
        beta = beta.view(B, C, 1, 1, 1)
        
        # Scale & Shift
        return out * (1.0 + gamma) + beta

# ---------------------------------------------------------
# 1. 인코더용 Residual Block (nnU-Net 방식)
# ---------------------------------------------------------
class ResBlock3d(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, 
                 use_text_cond=False, text_dim=None, adain_target='none', 
                 cond_type='residual_film', # 🌟 외부에서 넘겨받는 조건부 타입 ('adain' or 'residual_film')
                 common_dim=2560, bottleneck_ratio=4):
        super().__init__()
        self.use_text_cond = use_text_cond
        self.adain_target = adain_target # 'none', 'both', 'first', 'second'
        self.cond_type = cond_type
        
        # =========================================================
        # --- Block 1 ---
        # =========================================================
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=True)
        
        # 🌟 분기 1: AdaIN 모드일 때만 norm1을 교체, 아니면 기존 InstanceNorm 유지
        if use_text_cond and self.cond_type == 'adain' and adain_target in ['both', 'first'] and text_dim is not None:
            self.norm1 = AdaIN3d(out_channels, text_dim, bottleneck_ratio)
        else:
            self.norm1 = nn.InstanceNorm3d(out_channels, eps=1e-05, affine=True)
            
        self.lrelu1 = nn.LeakyReLU(inplace=True)
        
        # =========================================================
        # --- Block 2 ---
        # =========================================================
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=True)
        
        # 🌟 분기 2: AdaIN 모드일 때만 norm2를 교체, 아니면 기존 InstanceNorm 유지
        if use_text_cond and self.cond_type == 'adain' and adain_target in ['both', 'second'] and text_dim is not None:
            self.norm2 = AdaIN3d(out_channels, text_dim, bottleneck_ratio)
        else:
            self.norm2 = nn.InstanceNorm3d(out_channels, eps=1e-05, affine=True)
            
        self.lrelu2 = nn.LeakyReLU(inplace=True)

        # --- Skip Connection ---
        self.skip = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.InstanceNorm3d(out_channels, eps=1e-05, affine=True)
            )

        # =========================================================
        # 🌟 분기 3: Residual FiLM 모드일 때만 독립적인 텍스트 MLP 생성
        # =========================================================
        if use_text_cond and self.cond_type == 'residual_film' and text_dim is not None:
            if self.adain_target in ['both', 'first']:
                self.text_mlp1 = self._build_film_mlp(text_dim, common_dim, out_channels)
            if self.adain_target in ['both', 'second']:
                self.text_mlp2 = self._build_film_mlp(text_dim, common_dim, out_channels)

    def _build_film_mlp(self, text_dim, hidden_dim, out_channels):
        mlp = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.GELU(approximate='none'),
            nn.Linear(hidden_dim, out_channels * 2) # delta_gamma, delta_beta 예측
        )
        nn.init.zeros_(mlp[-1].weight)
        nn.init.zeros_(mlp[-1].bias)
        return mlp

    def forward(self, x, text_emb=None):
        residual = self.skip(x)
        
        # --- Block 1 ---
        out = self.conv1(x)
        
        # 🌟 Norm 1 (AdaIN이면 text_emb를 넘기고, 아니면 그냥 통과)
        if self.use_text_cond and self.cond_type == 'adain' and self.adain_target in ['both', 'first'] and text_emb is not None:
            out = self.norm1(out, text_emb)
        else:
            out = self.norm1(out)
            
        # 🌟 Residual FiLM 1 적용
        if self.use_text_cond and self.cond_type == 'residual_film' and text_emb is not None and hasattr(self, 'text_mlp1'):
            cond1 = self.text_mlp1(text_emb)
            gamma1, beta1 = torch.split(cond1, out.shape[1], dim=1)
            gamma1 = gamma1.view(out.shape[0], out.shape[1], 1, 1, 1)
            beta1 = beta1.view(out.shape[0], out.shape[1], 1, 1, 1)
            out = out * (1.0 + gamma1) + beta1
            
        out = self.lrelu1(out)
        
        # --- Block 2 ---
        out = self.conv2(out)
        
        # 🌟 Norm 2
        if self.use_text_cond and self.cond_type == 'adain' and self.adain_target in ['both', 'second'] and text_emb is not None:
            out = self.norm2(out, text_emb)
        else:
            out = self.norm2(out)
            
        # 🌟 Residual FiLM 2 적용
        if self.use_text_cond and self.cond_type == 'residual_film' and text_emb is not None and hasattr(self, 'text_mlp2'):
            cond2 = self.text_mlp2(text_emb)
            gamma2, beta2 = torch.split(cond2, out.shape[1], dim=1)
            gamma2 = gamma2.view(out.shape[0], out.shape[1], 1, 1, 1)
            beta2 = beta2.view(out.shape[0], out.shape[1], 1, 1, 1)
            out = out * (1.0 + gamma2) + beta2
            
        out += residual
        return self.lrelu2(out)


class EncoderStage(nn.Module):
    def __init__(self, in_channels, out_channels, num_blocks, stride,
                 use_text_cond=False, text_dim=None, adain_target='none', 
                 cond_type='residual_film', # 🌟 신규 파라미터 전달
                 block_apply_mode='all', common_dim=2560, bottleneck_ratio=4):
        super().__init__()
        
        self.stage = nn.ModuleList()
        
        for i in range(num_blocks):
            current_stride = stride if i == 0 else 1
            current_in = in_channels if i == 0 else out_channels
            
            current_adain_target = 'none'
            if use_text_cond:
                if block_apply_mode == 'all':
                    current_adain_target = adain_target
                elif block_apply_mode == 'last' and i == (num_blocks - 1):
                    current_adain_target = adain_target

            self.stage.append(ResBlock3d(
                current_in, out_channels, stride=current_stride,
                use_text_cond=use_text_cond, text_dim=text_dim, 
                adain_target=current_adain_target, 
                cond_type=cond_type, # 🌟 ResBlock으로 조건부 타입 전달
                common_dim=common_dim, bottleneck_ratio=bottleneck_ratio
            ))

    def forward(self, x, text_emb=None):
        out = x
        for block in self.stage:
            out = block(out, text_emb)
        return out





# class ResBlock3d(nn.Module):
#     def __init__(self, in_channels, out_channels, stride=1, 
#                  use_text_cond=False, text_dim=None, adain_target='none', bottleneck_ratio=4):
#         super().__init__()
#         self.use_text_cond = use_text_cond
#         self.adain_target = adain_target # 'none', 'both', 'first', 'second'
        
#         self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=True)
#         # 🌟 첫 번째 Norm 선택
#         if use_text_cond and adain_target in ['both', 'first'] and text_dim is not None:
#             self.norm1 = AdaIN3d(out_channels, text_dim, bottleneck_ratio)
#         else:
#             self.norm1 = nn.InstanceNorm3d(out_channels, eps=1e-05, affine=True)
            
#         self.lrelu1 = nn.LeakyReLU(inplace=True)
        
#         self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=True)
#         # 🌟 두 번째 Norm 선택
#         if use_text_cond and adain_target in ['both', 'second'] and text_dim is not None:
#             self.norm2 = AdaIN3d(out_channels, text_dim, bottleneck_ratio)
#         else:
#             self.norm2 = nn.InstanceNorm3d(out_channels, eps=1e-05, affine=True)
            
#         self.lrelu2 = nn.LeakyReLU(inplace=True)

#         self.skip = nn.Identity()
#         if stride != 1 or in_channels != out_channels:
#             self.skip = nn.Sequential(
#                 nn.Conv3d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
#                 nn.InstanceNorm3d(out_channels, eps=1e-05, affine=True)
#             )

#     def forward(self, x, text_emb=None):
#         residual = self.skip(x)
        
#         out = self.conv1(x)
#         # 🌟 조건부 norm1 적용
#         if self.use_text_cond and text_emb is not None and self.adain_target in ['both', 'first']:
#             out = self.norm1(out, text_emb)
#         else:
#             out = self.norm1(out)
#         out = self.lrelu1(out)
        
#         out = self.conv2(out)
#         # 🌟 조건부 norm2 적용
#         if self.use_text_cond and text_emb is not None and self.adain_target in ['both', 'second']:
#             out = self.norm2(out, text_emb)
#         else:
#             out = self.norm2(out)
            
#         out += residual
#         return self.lrelu2(out)


# class EncoderStage(nn.Module):
#     def __init__(self, in_channels, out_channels, num_blocks, stride,
#                  use_text_cond=False, text_dim=None, adain_target='none', 
#                  block_apply_mode='all', bottleneck_ratio=4, cond_type=None, common_dim=2560): # block_apply_mode: 'all' or 'last'
#         super().__init__()
#         self.blocks = nn.ModuleList()
        
#         for i in range(num_blocks):
#             current_stride = stride if i == 0 else 1
#             current_in = in_channels if i == 0 else out_channels
            
#             # 🌟 block_apply_mode에 따라 현재 블록의 AdaIN 적용 여부 결정
#             current_adain_target = 'none'
#             if use_text_cond:
#                 if block_apply_mode == 'all':
#                     current_adain_target = adain_target
#                 elif block_apply_mode == 'last' and i == (num_blocks - 1):
#                     current_adain_target = adain_target

#             self.blocks.append(ResBlock3d(
#                 current_in, out_channels, stride=current_stride,
#                 use_text_cond=use_text_cond, text_dim=text_dim, 
#                 adain_target=current_adain_target, bottleneck_ratio=bottleneck_ratio
#             ))

#     def forward(self, x, text_emb=None):
#         out = x
#         for block in self.blocks:
#             out = block(out, text_emb)
#         return out



# ---------------------------------------------------------
# 1. 인코더용 Residual Block (nnU-Net 방식)
# ---------------------------------------------------------
# class ResBlock3d(nn.Module):
#     def __init__(self, in_channels, out_channels, stride=1):
#         super().__init__()
#         # 첫 번째 Conv (여기서 downsampling 발생 가능)
#         self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=True)
#         self.norm1 = nn.InstanceNorm3d(out_channels, eps=1e-05, affine=True)
#         self.lrelu1 = nn.LeakyReLU(inplace=True)
    
#         # 두 번째 Conv (stride=1 고정)
#         self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=True)
#         self.norm2 = nn.InstanceNorm3d(out_channels, eps=1e-05, affine=True)
#         self.lrelu2 = nn.LeakyReLU(inplace=True)

#         # Skip Connection 맞춤형 처리 (채널 수가 변하거나 이미지가 작아질 때)
#         self.skip = nn.Identity()
#         if stride != 1 or in_channels != out_channels:
#             self.skip = nn.Sequential(
#                 nn.Conv3d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
#                 nn.InstanceNorm3d(out_channels, eps=1e-05, affine=True)
#             )

#     def forward(self, x):
#         residual = self.skip(x)
#         out = self.conv1(x)
#         out = self.norm1(out)
#         out = self.lrelu1(out)
#         out = self.conv2(out)
#         out = self.norm2(out)
#         # Element-wise Add 후 Activation
#         out += residual
#         return self.lrelu2(out)


# class EncoderStage(nn.Module):
#     def __init__(self, in_channels, out_channels, num_blocks, stride):
#         super().__init__()
#         blocks = []
#         # 첫 번째 블록에서만 Stride를 적용하여 해상도를 줄임
#         blocks.append(ResBlock3d(in_channels, out_channels, stride))

#         # 나머지 블록은 해상도 유지
#         for _ in range(1, num_blocks):
#             blocks.append(ResBlock3d(out_channels, out_channels, stride=1))
#         self.stage = nn.Sequential(*blocks)

#     def forward(self, x):
#         return self.stage(x)


# ---------------------------------------------------------
# 2. 디코더용 기본 Conv Block (nnU-Net 디코더는 기본 Conv를 씀)
# ---------------------------------------------------------
class ConvBlock3d(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1, bias=True),
            nn.InstanceNorm3d(out_channels, eps=1e-05, affine=True),
            nn.LeakyReLU(inplace=True)
        )
    def forward(self, x):
        return self.block(x)

class ResidualFiLMBlock3d(nn.Module):
    """
    기존 사전학습된 ConvBlock3d 구조를 온전히 보존하면서,
    Text 조건이 Residual하게 스케일과 시프트를 주도록 감싸는 래퍼 클래스.
    """
    def __init__(self, in_channels, out_channels, text_dim=None, bottleneck_ratio=4, common_dim=2560, use_res_film_norm=False, use_dropout=False, dropout_prob=0.1,
            use_gaussian_noise=False, noise_std=0.0):
        super().__init__()
        
        # 🌟 기존 Baseline과 동일한 구조 (가중치 로드 시 100% 호환됨)
        # ⚠️ 주의: 이름(Key)을 'block'으로 유지해야 기존 가중치가 'block.0', 'block.1'로 부드럽게 들어갑니다.
        self.block = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1, bias=True),
            nn.InstanceNorm3d(out_channels, eps=1e-05, affine=True), # 🌟 Affine=True 유지!
        )
        self.act = nn.LeakyReLU(inplace=True)
        self.use_text_cond = (text_dim is not None)
        self.use_gaussian_noise = use_gaussian_noise
        self.noise_std = noise_std
        self.use_res_film_norm = use_res_film_norm 

        if self.use_text_cond:
            hidden_dim = common_dim
            mlp_layers = [] # 🌟 동적 레이어 할당을 위한 빈 리스트
            
            # 1. LayerNorm 및 첫 번째 Dropout (Feature Augmentation)
            if use_res_film_norm:
                mlp_layers.append(nn.LayerNorm(text_dim))
            if use_dropout:
                mlp_layers.append(nn.Dropout(p=dropout_prob))
                pass
            
            # 2. 첫 번째 Linear 및 활성화 함수
            mlp_layers.append(nn.Linear(text_dim, hidden_dim))
            mlp_layers.append(nn.GELU(approximate='none'))
            
            # 3. 두 번째 Dropout (MLP Regularization)
            if use_dropout:
                mlp_layers.append(nn.Dropout(p=dropout_prob))
                
            # 4. 마지막 Linear (delta 예측)
            mlp_layers.append(nn.Linear(hidden_dim, out_channels * 2))
            # mlp_layers.append(nn.Linear(text_dim, out_channels * 2))
            
            # 리스트 언패킹으로 Sequential 구성
            self.text_mlp = nn.Sequential(*mlp_layers)
            
            nn.init.zeros_(self.text_mlp[-1].weight)
            nn.init.zeros_(self.text_mlp[-1].bias)

    def forward(self, x, text_emb=None):
        # 1. 기존 Conv -> IN (사전학습 가중치 작동)
        out = self.block(x)
        
        # 2. Text Residual FiLM (Modulation)
        if self.use_text_cond and text_emb is not None:
            B, C = out.shape[:2]

            # 🌟 1. 노이즈 주입 모드 (Train 중이면서 옵션이 켜져 있을 때만)
            if self.use_gaussian_noise and self.training:
                cond = text_emb

                # 케이스 A: LayerNorm을 사용하지 않는 경우 -> 맨 처음에 쌩 노이즈 주입
                if not self.use_res_film_norm:
                    noise = torch.randn_like(cond) * self.noise_std
                    cond = cond + noise
                
                # MLP 층을 하나씩 통과 (Dropout, Linear, GELU 등)
                for layer in self.text_mlp:
                    cond = layer(cond)
                    
                    # 케이스 B: LayerNorm을 사용하는 경우 -> LayerNorm 통과 직후 Adaptive 노이즈 주입
                    # if isinstance(layer, nn.LayerNorm):
                    #     gamma = layer.weight.abs().unsqueeze(0) # (1, text_dim)
                    #     noise = torch.randn_like(cond) * self.noise_std
                    #     noise = noise * gamma 
                    #     cond = cond + noise

                    # 방금 통과한 레이어가 LayerNorm이라면 직후에 노이즈 주입!
                    # if isinstance(layer, nn.LayerNorm):
                    #     noise = torch.randn_like(cond) * self.noise_std
                    #     cond = cond + noise
            
            # 🌟 2. 일반 모드 (기존 Baseline과 완벽히 동일한 동작)
            else:
                cond = self.text_mlp(text_emb)
            
            # 여기서 delta는 IN의 기존 affine 파라미터 위에 '추가로' 얹어지는 잔차(Residual)입니다.
            delta_gamma, delta_beta = torch.split(cond, C, dim=1)
            delta_gamma = delta_gamma.view(B, C, 1, 1, 1)
            delta_beta = delta_beta.view(B, C, 1, 1, 1)
            
            # 🌟 Residual Modulation: (1 + 0) * out + 0 으로 시작하여 서서히 조정됨
            out = out * (1.0 + delta_gamma) + delta_beta
            
        # 3. Activation
        out = self.act(out)
        return out

class VoxelCrossAttentionBlock(nn.Module):
    def __init__(self, in_channels, text_dim=2560, num_heads=8, 
                 use_sink_token=True, use_gamma=True, use_ffn=True, ffn_ratio=1.0, use_norm=True, use_zero_init=True): 
        super().__init__()
        self.in_channels = in_channels
        self.use_sink_token = use_sink_token 
        self.use_gamma = use_gamma
        self.use_ffn = use_ffn # 🌟 상태 저장
        self.use_norm = use_norm,
        self.use_zero_init = use_zero_init

        assert in_channels % num_heads == 0, f"Channel ({in_channels}) must be divisible by heads ({num_heads})"
        
        # === Attention Layer ===
        if self.use_norm:
            self.norm_q = nn.LayerNorm(in_channels)
            self.norm_k = nn.LayerNorm(text_dim)
        else:
            self.norm_q = nn.Identity() # 연산 없이 통과
            self.norm_k = nn.Identity()
        
        if self.use_sink_token:
            self.sink_token = nn.Parameter(torch.randn(1, 1, text_dim) * 0.02)
        
        self.attn = nn.MultiheadAttention(
            embed_dim=in_channels, 
            num_heads=num_heads, 
            kdim=text_dim, 
            vdim=text_dim, 
            batch_first=True
        )
        
        if self.use_zero_init:
            nn.init.zeros_(self.attn.out_proj.weight)
            if self.attn.out_proj.bias is not None:
                nn.init.zeros_(self.attn.out_proj.bias)

        if self.use_gamma:
            self.gamma = nn.Parameter(torch.zeros(1))

        # === 🌟 FFN (Feed-Forward Network) Layer ===
        if self.use_ffn:
            if self.use_norm:
                self.norm_ffn = nn.LayerNorm(in_channels)
            else:
                self.norm_ffn = nn.Identity()
    
            hidden_dim = int(in_channels * ffn_ratio)
            
            self.ffn = nn.Sequential(
                nn.Linear(in_channels, hidden_dim),
                nn.GELU(approximate='none'),
                nn.Linear(hidden_dim, in_channels)
            )
            
            # 🌟 2. FFN의 마지막 Linear 레이어 Zero Init
            if self.use_zero_init:
                nn.init.zeros_(self.ffn[-1].weight)
                if self.ffn[-1].bias is not None:
                    nn.init.zeros_(self.ffn[-1].bias)
                    
            # FFN용 독립적인 Gamma 파라미터 (0으로 초기화하여 항등 매핑으로 시작)
            if self.use_gamma:
                self.gamma_ffn = nn.Parameter(torch.zeros(1))

    def forward(self, x_flat, dense_text, attention_mask):
        # 🌟 x_flat은 이미 [B, N, C] 형태로 들어옵니다.
        B, N, C = x_flat.shape
        
        # 1. Multi-Head Cross-Attention
        q_norm = self.norm_q(x_flat)
        
        # (Sink Token 및 Mask 로직 동일)
        if self.use_sink_token:
            batch_sink = self.sink_token.expand(B, -1, -1)
            dense_text_input = torch.cat([dense_text, batch_sink], dim=1)
            sink_mask = torch.ones((B, 1), dtype=attention_mask.dtype, device=attention_mask.device)
            mask_input = torch.cat([attention_mask, sink_mask], dim=1)
            key_padding_mask = (mask_input == 0.0)
        else:
            dense_text_input = dense_text
            key_padding_mask = (attention_mask == 0.0)
            all_masked_rows = key_padding_mask.all(dim=1)
            key_padding_mask[all_masked_rows, 0] = False

        k_norm = self.norm_k(dense_text_input)
        
        attn_out, _ = self.attn(
            query=q_norm, 
            key=k_norm, 
            value=k_norm, 
            key_padding_mask=key_padding_mask,
            need_weights=False
        )
        
        # 첫 번째 Residual Connection (1D 상태 유지)
        if self.use_gamma:
            hidden_state = x_flat + self.gamma * attn_out
        else:
            hidden_state = x_flat + attn_out

        # 2. Feed-Forward Network (FFN)
        if self.use_ffn:
            ffn_in = self.norm_ffn(hidden_state)
            ffn_out = self.ffn(ffn_in)
            
            # 두 번째 Residual Connection (1D 상태 유지)
            if self.use_gamma:
                hidden_state = hidden_state + self.gamma_ffn * ffn_out
            else:
                hidden_state = hidden_state + ffn_out

        # 🌟 3D로 복구하지 않고 [B, N, C] 형태 그대로 반환!
        return hidden_state


class TextSelfAttention(nn.Module):
    def __init__(self, dim, num_heads=1, num_layers=3, ffn_multiplier=1):
        super().__init__()
        # batch_first=True: 입력 텐서 형태가 [B, L, D]
        # norm_first=True: Pre-LN 구조로 학습 안정성 도모
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim, 
            nhead=num_heads, 
            dim_feedforward=dim * ffn_multiplier,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, dense_text, attention_mask=None):
        """
        dense_text: [B, L, D]
        attention_mask: [B, L] (1: 유효 토큰, 0: 패딩 토큰)
        """
        if attention_mask is not None:
            # PyTorch Transformer의 src_key_padding_mask는 무시할 패딩 위치가 True여야 함
            padding_mask = (attention_mask == 0)
            out = self.transformer(dense_text, src_key_padding_mask=padding_mask)
        else:
            out = self.transformer(dense_text)
        return out


class QueryFFN(nn.Module):
    def __init__(self, dim, expansion_factor=2):
        super().__init__()
        hidden_dim = dim * expansion_factor
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(approximate='none'),
            nn.Linear(hidden_dim, dim)
        )
        self.ln = nn.LayerNorm(dim)
        nn.init.zeros_(self.ffn[-1].weight)
        nn.init.zeros_(self.ffn[-1].bias)

    def forward(self, q):
        q_squeezed = q.squeeze(-1)
        out = q_squeezed + self.ffn(self.ln(q_squeezed))
        return out.unsqueeze(-1)


class SpatialModulation3D(nn.Module):
    def __init__(self, in_channels, text_dim, num_heads=1, mod_type='both', activation='tanh', 
                 use_img_layernorm=True,
                 use_query_refinement=True,
                 image_proj_type='separate',  
                 proj_dim=64,
                 use_query_ffn=True,
                 num_refinement_layers=1,
                 bias_query_mode='shared', 
                 pre_addition_act='none',
                 share_proj_mlp=True):  # 🌟 공유 MLP 옵션 추가 (기본값 True 권장)
        super().__init__()
        self.in_channels = in_channels
        self.mod_type = mod_type
        self.activation = activation
        self.use_img_layernorm = use_img_layernorm
        self.num_heads = num_heads
        self.pre_addition_act = pre_addition_act
        self.share_proj_mlp = share_proj_mlp

        self.use_query_refinement = use_query_refinement
        self.image_proj_type = image_proj_type
        self.use_query_ffn = use_query_ffn
        self.num_refinement_layers = num_refinement_layers
        self.bias_query_mode = bias_query_mode
        
        self.proj_dim = in_channels
        self.scale_factor = self.proj_dim ** 0.5

        # ==========================================================
        # 🌟 1. Text Query Projections (Shared or Separate)
        # ==========================================================
        if self.share_proj_mlp and self.mod_type == 'both':
            # Scale과 Bias를 동시에 예측하기 위해 마지막 출력 차원을 2배(* 2)로 설정
            self.proj_shared = nn.Sequential(
                nn.LayerNorm(text_dim),
                nn.Linear(text_dim, text_dim),       
                nn.GELU(approximate='none'),
                nn.Linear(text_dim, self.proj_dim * self.num_heads * 2) 
            )
            nn.init.zeros_(self.proj_shared[-1].weight)
            nn.init.zeros_(self.proj_shared[-1].bias)
        else:
            # 기존처럼 각각 분리해서 사용하는 방식
            if self.mod_type in ['scale', 'both']:
                self.proj_scale = nn.Sequential(
                    nn.LayerNorm(text_dim),
                    nn.Linear(text_dim, text_dim),       
                    nn.GELU(approximate='none'),
                    nn.Linear(text_dim, self.proj_dim * self.num_heads)
                )
                nn.init.zeros_(self.proj_scale[-1].weight)
                nn.init.zeros_(self.proj_scale[-1].bias)

            if self.mod_type in ['bias', 'both']:
                self.proj_bias = nn.Sequential(
                    nn.LayerNorm(text_dim), # (선택) 교수님 취향에 맞게 주석 해제 가능
                    nn.Linear(text_dim, text_dim),
                    nn.GELU(approximate='none'),
                    nn.Linear(text_dim, self.proj_dim * self.num_heads)
                )
                nn.init.zeros_(self.proj_bias[-1].weight)
                nn.init.zeros_(self.proj_bias[-1].bias)

        # ==========================================================
        # 2. Image Key/Value Projections & LayerNorms (기존과 동일)
        # ==========================================================
        if self.image_proj_type == 'separate':
            self.img_key_conv = nn.Conv3d(in_channels, self.proj_dim, kernel_size=1, bias=False)
            self.img_val_conv = nn.Conv3d(in_channels, self.proj_dim, kernel_size=1, bias=False)
            
            if self.bias_query_mode == 'independent' and self.mod_type in ['bias', 'both']:
                self.img_key_bias_conv = nn.Conv3d(in_channels, self.proj_dim, kernel_size=1, bias=False)
                self.img_val_bias_conv = nn.Conv3d(in_channels, self.proj_dim, kernel_size=1, bias=False)
                
        elif self.image_proj_type == 'shared':
            self.img_shared_conv = nn.Conv3d(in_channels, self.proj_dim, kernel_size=1, bias=False)

        if self.use_img_layernorm:
            self.key_ln = nn.LayerNorm(self.proj_dim)
            if self.image_proj_type == 'separate':
                self.val_ln = nn.LayerNorm(self.proj_dim)
                if self.bias_query_mode == 'independent' and self.mod_type in ['bias', 'both']:
                    self.key_bias_ln = nn.LayerNorm(self.proj_dim)
                    self.val_bias_ln = nn.LayerNorm(self.proj_dim)

        # ==========================================================
        # 3. Query Refinement Specifics (기존과 동일)
        # ==========================================================
        if self.use_query_refinement and self.num_refinement_layers > 0:
            self.alpha_scale = 1.0
            if self.use_query_ffn:
                self.scale_ffns = nn.ModuleList([
                    # QueryFFN 구현부에 따라 다를 수 있음
                    nn.Linear(self.proj_dim, self.proj_dim) for _ in range(num_refinement_layers) 
                ])

            if self.bias_query_mode == 'independent' and self.mod_type in ['bias', 'both']:
                self.alpha_bias = nn.Parameter(torch.zeros(1))
                if self.use_query_ffn:
                    self.bias_ffns = nn.ModuleList([
                        nn.Linear(self.proj_dim, self.proj_dim) for _ in range(num_refinement_layers)
                    ])

    def _refine_query(self, q_init, k_flat, v_flat, alpha, ffn_module_list=None):
        q = q_init
        for i in range(self.num_refinement_layers):
            attn_scores = torch.bmm(q.transpose(1, 2), k_flat) / self.scale_factor
            attn_weights = torch.softmax(attn_scores, dim=-1)
            q_refined = torch.bmm(v_flat, attn_weights.transpose(1, 2))
            
            q = q + alpha * q_refined
            
            if self.use_query_ffn and ffn_module_list is not None:
                q = ffn_module_list[i](q)
        return q

    def _apply_pre_addition_act(self, x):
        if self.pre_addition_act == 'leaky_relu':
            return F.leaky_relu(x, negative_slope=0.2)
        elif self.pre_addition_act == 'relu':
            return F.relu(x)
        elif self.pre_addition_act == 'gelu':
            return F.gelu(x)
        return x

    def forward(self, x, text_emb):
        B, C, D, H, W = x.shape
        N = D * H * W
        out = x

        # -------------------------------------------------
        # 1. Image Feature Processing (기존과 동일하므로 상세 코드 생략 처리 방지 위해 원본 유지)
        # -------------------------------------------------
        if self.image_proj_type == 'separate':
            img_key_scale = self.img_key_conv(x)
            img_val_scale = self.img_val_conv(x)
            if self.use_img_layernorm:
                img_key_scale = self.key_ln(img_key_scale.permute(0, 2, 3, 4, 1)).permute(0, 4, 1, 2, 3)
                img_val_scale = self.val_ln(img_val_scale.permute(0, 2, 3, 4, 1)).permute(0, 4, 1, 2, 3)
            
            if self.bias_query_mode == 'independent' and self.mod_type in ['bias', 'both']:
                img_key_bias = self.img_key_bias_conv(x)
                img_val_bias = self.img_val_bias_conv(x)
                if self.use_img_layernorm:
                    img_key_bias = self.key_bias_ln(img_key_bias.permute(0, 2, 3, 4, 1)).permute(0, 4, 1, 2, 3)
                    img_val_bias = self.val_bias_ln(img_val_bias.permute(0, 2, 3, 4, 1)).permute(0, 4, 1, 2, 3)
            else:
                img_key_bias = img_val_bias = img_key_scale
                
        elif self.image_proj_type == 'shared':
            img_key_scale = self.img_shared_conv(x)
            if self.use_img_layernorm:
                img_key_scale = self.key_ln(img_key_scale.permute(0, 2, 3, 4, 1)).permute(0, 4, 1, 2, 3)
            img_val_scale = img_key_bias = img_val_bias = img_key_scale
            
        else: # 'none'
            img_key_scale = x
            if self.use_img_layernorm:
                img_key_scale = self.key_ln(img_key_scale.permute(0, 2, 3, 4, 1)).permute(0, 4, 1, 2, 3)
            img_val_scale = img_key_bias = img_val_bias = img_key_scale

        # -------------------------------------------------
        # 2. Text Query 준비 및 Refinement 수행
        # -------------------------------------------------
        # 🌟 Shared MLP 분기 처리
        if self.share_proj_mlp and self.mod_type == 'both':
            # [B, proj_dim * num_heads * 2]
            shared_out = self.proj_shared(text_emb)
            # 절반으로 쪼개기 -> 각각 [B, proj_dim * num_heads]
            q_scale_raw, q_bias_raw = torch.chunk(shared_out, 2, dim=-1)
            q_scale = q_scale_raw.view(B, self.proj_dim, self.num_heads)
            q_bias = q_bias_raw.view(B, self.proj_dim, self.num_heads)
        else:
            if self.mod_type in ['scale', 'both']:
                q_scale = self.proj_scale(text_emb).view(B, self.proj_dim, self.num_heads)
            if self.mod_type in ['bias', 'both']:
                q_bias = self.proj_bias(text_emb).view(B, self.proj_dim, self.num_heads)

        # Refinement 로직
        if self.mod_type in ['scale', 'both']:
            if self.use_query_refinement and self.num_refinement_layers > 0:
                k_scale_flat = img_key_scale.view(B, self.proj_dim, N)
                v_scale_flat = img_val_scale.view(B, self.proj_dim, N)
                q_scale = self._refine_query(q_scale, k_scale_flat, v_scale_flat, self.alpha_scale, getattr(self, 'scale_ffns', None))

        if self.mod_type in ['bias', 'both']:
            if self.use_query_refinement and self.num_refinement_layers > 0:
                if self.bias_query_mode == 'shared':
                    q_bias = q_scale
                elif self.bias_query_mode == 'independent':
                    k_bias_flat = img_key_bias.view(B, self.proj_dim, N)
                    v_bias_flat = img_val_bias.view(B, self.proj_dim, N)
                    q_bias = self._refine_query(q_bias, k_bias_flat, v_bias_flat, self.alpha_bias, getattr(self, 'bias_ffns', None))

        # -------------------------------------------------
        # 3. Spatial Gate & Bias 적용 
        # -------------------------------------------------
        if self.mod_type in ['scale', 'both']:
            q_scale_t = q_scale.transpose(1, 2)  
            k_scale_flat = img_key_scale.view(B, self.proj_dim, N)
            
            s_scale = torch.bmm(q_scale_t, k_scale_flat) / self.scale_factor
            s_scale = s_scale.view(B, self.num_heads, D, H, W)
            
            s_scale = self._apply_pre_addition_act(s_scale)
            s_scale = torch.sum(s_scale, dim=1, keepdim=True)

            if self.activation == 'tanh':
                gate = 1.0 + torch.tanh(s_scale)
            elif self.activation == 'sigmoid':
                gate = 2.0 * torch.sigmoid(s_scale)
            else:
                gate = 1.0 + s_scale

            out = out * gate

        if self.mod_type in ['bias', 'both']:
            q_bias_t = q_bias.transpose(1, 2)  
            k_bias_flat = img_key_bias.view(B, self.proj_dim, N)
            
            s_bias = torch.bmm(q_bias_t, k_bias_flat) / self.scale_factor
            s_bias = s_bias.view(B, self.num_heads, D, H, W)
            
            s_bias = self._apply_pre_addition_act(s_bias)
            s_bias = torch.sum(s_bias, dim=1, keepdim=True)
            
            out = out + s_bias

        return out


class JointCSFiLMBlock3d(nn.Module):
    """
    Channel-wise and Spatial-wise Modulation Block.
    Fully self-contained, no external SpatialModulation3D dependency.
    """
    def __init__(
        self, 
        in_channels, 
        out_channels, 
        text_dim=2560, 
        common_dim=2560, 
        use_res_film_norm=False,
        modulation_axis='both',         # 'channel', 'spatial', 'both'
        spatial_type='both',           # 'scale', 'bias', 'both'
        spatial_act='none',             # 'tanh', 'sigmoid', 'none'
        integration_mode='interleaved',    # 'sequential', 'interleaved', 'parallel'
        shared_mlp=False,                # If True, generates Channel+Spatial params from one MLP
        use_image_layernorm=False,
        use_spatial_rezero=True
    ):
        super().__init__()
        
        # 1. Baseline Block
        self.block = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1, bias=True),
            nn.InstanceNorm3d(out_channels, eps=1e-05, affine=True),
        )
        self.act = nn.LeakyReLU(negative_slope=0.01, inplace=True)
        
        self.out_channels = out_channels
        self.modulation_axis = modulation_axis
        self.spatial_type = spatial_type
        self.spatial_act = spatial_act
        self.integration_mode = integration_mode
        self.shared_mlp = shared_mlp
        self.use_image_layernorm = use_image_layernorm
        self.use_spatial_rezero = use_spatial_rezero

        if self.use_image_layernorm:
            self.img_layernorm = nn.LayerNorm(out_channels)

        # 2. Determine Parameter Dimensions
        self.num_ch_params = out_channels * 2 if modulation_axis in ['channel', 'both'] else 0
        
        if modulation_axis in ['spatial', 'both']:
            self.num_sp_params = out_channels * 2 if spatial_type == 'both' else out_channels
        else:
            self.num_sp_params = 0

        self.total_params = self.num_ch_params + self.num_sp_params

        # 3. Initialize MLPs
        if self.total_params > 0:
            norm_layer = nn.LayerNorm(text_dim) if use_res_film_norm else nn.Identity()
            
            if self.shared_mlp:
                self.mlp = nn.Sequential(
                    norm_layer,
                    nn.Linear(text_dim, common_dim),
                    nn.GELU(approximate='none'),
                    nn.Linear(common_dim, self.total_params)
                )
                nn.init.zeros_(self.mlp[-1].weight)
                nn.init.zeros_(self.mlp[-1].bias)
            else:
                if self.num_ch_params > 0:
                    self.channel_mlp = nn.Sequential(
                        norm_layer,
                        nn.Linear(text_dim, common_dim),
                        nn.GELU(approximate='none'),
                        nn.Linear(common_dim, self.num_ch_params)
                    )
                    nn.init.zeros_(self.channel_mlp[-1].weight)
                    nn.init.zeros_(self.channel_mlp[-1].bias)
                
                if self.num_sp_params > 0:
                    self.spatial_mlp = nn.Sequential(
                        norm_layer, # if not self.num_ch_params else nn.Identity(), # Avoid double norm if reusing text_emb
                        nn.Linear(text_dim, common_dim),
                        nn.GELU(approximate='none'),
                        nn.Linear(common_dim, self.num_sp_params)
                    )
                    nn.init.zeros_(self.spatial_mlp[-1].weight)
                    nn.init.zeros_(self.spatial_mlp[-1].bias)

                # 🌟 [NEW] 조건에 따라 ReZero용 스칼라 파라미터(alpha)를 정의합니다.
                if self.use_spatial_rezero and self.num_sp_params > 0:
                    if self.spatial_type in ['scale', 'both']:
                        self.spatial_scale_alpha = nn.Parameter(torch.zeros(1))
                    if self.spatial_type in ['bias', 'both']:
                        self.spatial_bias_alpha = nn.Parameter(torch.zeros(1))
                        
    def _get_spatial_map(self, feat, query):
        """
        Calculates voxel-wise spatial map via dot product.
        feat: [B, C, D, H, W]
        query: [B, C]
        Returns: [B, 1, D, H, W]
        """
        B, C, D, H, W = feat.shape
        query = query.view(B, C, 1, 1, 1)
        # Dot product along channel dim, scaled by sqrt(C)
        return torch.sum(feat * query, dim=1, keepdim=True) / math.sqrt(C)

    def _apply_temp_layernorm(self, feat):
        """ [NEW] Channel 방향 임시 LayerNorm 수행 (B, C, D, H, W -> B, D, H, W, C 변환 필요) """
        if not self.use_image_layernorm:
            return feat
        # Permute to put channel at the end: [B, D, H, W, C]
        feat_permuted = feat.permute(0, 2, 3, 4, 1)
        # Apply LayerNorm on the last dimension
        feat_normed = self.img_layernorm(feat_permuted)
        # Permute back to [B, C, D, H, W]
        return feat_normed.permute(0, 4, 1, 2, 3)

    def forward(self, x, text_emb=None):
        out = self.block(x)
        
        if text_emb is not None and self.total_params > 0:
            # --- A. Parameter Generation ---
            if self.shared_mlp:
                params = self.mlp(text_emb)
                if self.modulation_axis == 'both':
                    ch_params = params[:, :self.num_ch_params]
                    sp_params = params[:, self.num_ch_params:]
                elif self.modulation_axis == 'channel':
                    ch_params = params
                else:
                    sp_params = params
            else:
                if self.modulation_axis in ['channel', 'both']:
                    ch_params = self.channel_mlp(text_emb)
                if self.modulation_axis in ['spatial', 'both']:
                    sp_params = self.spatial_mlp(text_emb)

            # Split spatial queries if necessary
            if self.modulation_axis in ['spatial', 'both']:
                if self.spatial_type == 'both':
                    q_scale, q_bias = torch.split(sp_params, self.out_channels, dim=1)
                elif self.spatial_type == 'scale':
                    q_scale = sp_params
                else:
                    q_bias = sp_params

            # --- B. Flow Integration ---
            
            # Parallel Mode: Spatial maps are calculated from the pre-channel-modulated features
            if self.integration_mode == 'parallel' and self.modulation_axis == 'both':
                spatial_base = out
                
                # [NEW] Dot product용 임시 정규화 피처 생성 (원본은 그대로 유지)
                temp_spatial_base = self._apply_temp_layernorm(spatial_base)
                
                if self.spatial_type in ['scale', 'both']:
                    s_scale = self._get_spatial_map(temp_spatial_base, q_scale)
                if self.spatial_type in ['bias', 'both']:
                    s_bias = self._get_spatial_map(temp_spatial_base, q_bias)
                
                # Apply Channel
                gamma, beta = torch.split(ch_params, self.out_channels, dim=1)
                out = out * (1.0 + gamma.view(-1, self.out_channels, 1, 1, 1)) + beta.view(-1, self.out_channels, 1, 1, 1)
                
                # Apply Spatial (원본 out에 적용)
                if self.spatial_type in ['scale', 'both']:
                    if self.spatial_act == 'tanh':
                        gate = 1.0 + torch.tanh(s_scale)
                    elif self.spatial_act == 'sigmoid':
                        gate = 2.0 * torch.sigmoid(s_scale)
                    else:
                        gate = 1.0 + s_scale
                    out = out * gate
                
                if self.spatial_type in ['bias', 'both']:
                    out = out + s_bias

            # Sequential or Interleaved Modes
            else:
                if self.modulation_axis in ['channel', 'both']:
                    gamma, beta = torch.split(ch_params, self.out_channels, dim=1)
                    out = out * (1.0 + gamma.view(-1, self.out_channels, 1, 1, 1)) + beta.view(-1, self.out_channels, 1, 1, 1)
                
                if self.integration_mode == 'interleaved' and self.modulation_axis == 'both':
                    out = self.act(out)
                
                if self.modulation_axis in ['spatial', 'both']:
                    spatial_base = out # Calculated from post-channel features
                    
                    # [NEW] Dot product용 임시 정규화 피처 생성 (원본 out은 그대로 유지)
                    temp_spatial_base = self._apply_temp_layernorm(spatial_base)
                    
                    if self.spatial_type in ['scale', 'both']:
                        s_scale = self._get_spatial_map(temp_spatial_base, q_scale)
                        # 🌟 [NEW] use_spatial_rezero가 True일 때만 alpha 적용
                        if self.use_spatial_rezero:
                            s_scale = s_scale * self.spatial_scale_alpha

                        if self.spatial_act == 'tanh':
                            gate = 1.0 + torch.tanh(s_scale)
                        elif self.spatial_act == 'sigmoid':
                            gate = 2.0 * torch.sigmoid(s_scale)
                        else:
                            gate = 1.0 + s_scale
                        # 원본 out에 곱하기 연산 적용
                        out = out * gate
                    
                    if self.spatial_type in ['bias', 'both']:
                        s_bias = self._get_spatial_map(temp_spatial_base, q_bias)
                        # 🌟 [NEW] use_spatial_rezero가 True일 때만 alpha 적용
                        if self.use_spatial_rezero:
                            s_bias = s_bias * self.spatial_bias_alpha

                        # 원본 out에 더하기 연산 적용
                        out = out + s_bias

        # Final Activation
        # out = self.act(out)
        
        return out


class DecoderStage(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels, num_convs, 
                 use_text_cond=False, cond_type='film', text_dim=2560, bottleneck_ratio=4,
                 voxtell_heads=1, common_dim=2560,
                 use_cross_attn=False, cross_attn_dim=256, cross_attn_heads=8, use_sink_token=True, use_gamma=True, use_zero_init=True, use_cross_attn_ffn=True, ffn_ratio=1.0,
                 num_cross_attn_layers=1, cross_attn_common_dim=2560,
                 project_image_cross_attn=False, project_text_cross_attn=False,
                 use_cross_attn_norm=True, use_res_film_norm=False,
                 modulation_axis='both', interleave_relu=True,
                 use_spatial_modulation=False, spatial_modulation_type='scale', spatial_gating_activation='tanh', use_spatial_img_layernorm=False,
                 use_query_refinement=False, image_proj_type='separate', proj_dim=64, use_query_ffn=False, num_refinement_layers=1, bias_query_mode='shared',
                 use_dropout=False, dropout_prob=0.1,): 
        super().__init__()
        self.upsample = nn.ConvTranspose3d(in_channels, out_channels, kernel_size=2, stride=2, bias=True)     
        self.cond_types = [cond_type] if isinstance(cond_type, str) else cond_type
        self.use_text_cond = use_text_cond
        self.cond_type = cond_type
        
        # === 🌟 1. 기존 adain -> film 으로 명칭 변경 ===
        if self.use_text_cond and 'film' in self.cond_types:
            convs = []
            convs.append(TextCondConvBlock3d(
                out_channels + skip_channels, out_channels, 
                text_dim=text_dim, bottleneck_ratio=bottleneck_ratio, common_dim=common_dim, use_zero_init=use_zero_init, use_res_film_norm=use_res_film_norm
            ))
            for _ in range(1, num_convs):
                convs.append(TextCondConvBlock3d(
                    out_channels, out_channels, 
                    text_dim=text_dim, bottleneck_ratio=bottleneck_ratio, common_dim=common_dim, use_zero_init=use_zero_init, use_res_film_norm=use_res_film_norm
                ))
            self.convs = nn.ModuleList(convs)
            self.conditioning = None # 내부 블록에서 처리하므로 외부 블록은 None
            
        # === 🌟 2. 신규: Residual FiLM 모드 ===
        elif self.use_text_cond and 'residual_film' in self.cond_types:
            convs = []
            # 첫 번째 블록 -> convs.0 이 됨!
            convs.append(ResidualFiLMBlock3d(
                out_channels + skip_channels, out_channels, 
                text_dim=text_dim, bottleneck_ratio=bottleneck_ratio, common_dim=common_dim, use_res_film_norm=use_res_film_norm,
                use_dropout=use_dropout, dropout_prob=dropout_prob
            ))
            for _ in range(1, num_convs):
                convs.append(ResidualFiLMBlock3d(
                    out_channels, out_channels, 
                    text_dim=text_dim, bottleneck_ratio=bottleneck_ratio, common_dim=common_dim, use_res_film_norm=use_res_film_norm,
                    use_dropout=use_dropout, dropout_prob=dropout_prob
                ))
            self.convs = nn.ModuleList(convs)
            self.conditioning = None
            
            # === 🌟 3. 신규 통합 모듈: cs_film ===
        elif self.use_text_cond and 'cs_film' in self.cond_types:
            convs = []
            convs.append(JointCSFiLMBlock3d(
                in_channels=out_channels + skip_channels, out_channels=out_channels, 
                text_dim=text_dim, common_dim=common_dim, use_res_film_norm=use_res_film_norm,
                modulation_axis=modulation_axis, 
                spatial_type=spatial_modulation_type, spatial_act=spatial_gating_activation
            ))
            for _ in range(1, num_convs):
                convs.append(JointCSFiLMBlock3d(
                    in_channels=out_channels, out_channels=out_channels, 
                    text_dim=text_dim, bottleneck_ratio=bottleneck_ratio, common_dim=common_dim, use_res_film_norm=use_res_film_norm,
                    modulation_axis=modulation_axis, interleave_relu=interleave_relu, 
                    spatial_type=spatial_modulation_type, spatial_act=spatial_gating_activation, use_img_layernorm=use_spatial_img_layernorm,
                    use_query_refinement=use_query_refinement,
                    image_proj_type=image_proj_type,
                    proj_dim=proj_dim,
                    use_query_ffn=use_query_ffn,
                    num_refinement_layers=num_refinement_layers,
                    bias_query_mode=bias_query_mode
                ))
            self.convs = nn.ModuleList(convs)
            self.conditioning = None

        else:
            convs = []
            convs.append(ConvBlock3d(out_channels + skip_channels, out_channels))
            for _ in range(1, num_convs):
                convs.append(ConvBlock3d(out_channels, out_channels))
            self.convs = nn.Sequential(*convs)

        # ==========================================
        # 🌟 2. Post-Conv Conditioning (voxtell 등)
        # ==========================================
        # 후처리 모듈이 필요한 타입 추출
        post_cond_types = [c for c in self.cond_types if c in ['voxtell', 'dynamic_add', 'dynamic_concat', 'gated_adain']]
        
        if self.use_text_cond and len(post_cond_types) > 0:
            # 리스트 중 첫 번째 후처리 타입 적용 (예: 'voxtell')
            active_post_cond = post_cond_types[0] 
            self.conditioning = TextConditioningBlock(
                out_channels, text_dim, active_post_cond, bottleneck_ratio, voxtell_heads=voxtell_heads
            )
        else:
            self.conditioning = None

        # 3. 신규: Spatial Modulation Block 초기화
        self.use_spatial_modulation = use_spatial_modulation
        if self.use_spatial_modulation:
            self.spatial_mod = SpatialModulation3D(
                in_channels=out_channels,  # convs 통과 후의 채널 수
                text_dim=text_dim,
                mod_type=spatial_modulation_type,
                activation=spatial_gating_activation
            )
        else:
            self.spatial_mod = None

        # Dense Cross-Attention Block
        self.use_cross_attn = use_cross_attn
        self.project_image_cross_attn = project_image_cross_attn
        self.project_text_cross_attn = project_text_cross_attn

        if self.use_cross_attn:
            # 프로젝션 여부에 따라 Attention 블록에 들어갈 최종 채널 크기 결정
            attn_in_dim = cross_attn_common_dim if project_image_cross_attn else out_channels
            attn_text_dim = cross_attn_common_dim if project_text_cross_attn else text_dim
            # attn_text_dim = text_dim

            # Image Project In/Out 모듈 생성
            if self.project_image_cross_attn:
                self.image_proj_in = nn.Sequential(
                    nn.LayerNorm(out_channels) if use_cross_attn_norm else nn.Identity(),
                    nn.Linear(out_channels, cross_attn_common_dim),
                    nn.GELU(approximate='none'),
                    nn.Linear(cross_attn_common_dim, cross_attn_common_dim)
                )
                self.image_proj_out = nn.Linear(cross_attn_common_dim, out_channels)
                nn.init.zeros_(self.image_proj_out.weight)
                nn.init.zeros_(self.image_proj_out.bias)

            # Text Project In 모듈 생성
            if self.project_text_cross_attn:
                self.text_proj_in = nn.Sequential(
                    nn.LayerNorm(text_dim) if use_cross_attn_norm else nn.Identity(), 
                    nn.Linear(text_dim, text_dim),
                    nn.GELU(approximate='none'),
                    # nn.Linear(text_dim, text_dim),
                    # nn.GELU(approximate='none'),
                    nn.Linear(text_dim, cross_attn_common_dim),
                    # nn.Linear(text_dim, text_dim)
                )
                
            # Attention 블록 생성 (LayerNorm 스위치 전달)
            self.cross_attn_blocks = nn.ModuleList([
                VoxelCrossAttentionBlock(
                    in_channels=attn_in_dim,      
                    text_dim=attn_text_dim,       
                    num_heads=cross_attn_heads,
                    use_sink_token=use_sink_token,
                    use_gamma=use_gamma,
                    use_ffn=use_cross_attn_ffn,
                    ffn_ratio=ffn_ratio,
                    use_norm=use_cross_attn_norm,
                    use_zero_init=use_zero_init,
                ) for _ in range(num_cross_attn_layers)
            ])
        else:
            self.cross_attn_blocks = None


    def forward(self, x, skip, text_emb=None, dense_text=None, attention_mask=None):
        up = self.upsample(x)
        concat = torch.cat([up, skip], dim=1)
        
        # 🌟 1. Convolution (+ In-Conv Conditioning) 수행
        if self.use_text_cond and any(c in self.cond_types for c in ['film', 'residual_film', 'cs_film']):
            out = concat
            for conv_block in self.convs:
                out = conv_block(out, text_emb)
        else:
            out = self.convs(concat)

        # 🌟 2. Post-Conv Conditioning (voxtell 등) 수행
        if self.use_text_cond and text_emb is not None and self.conditioning is not None:
            out = self.conditioning(out, text_emb)

        # 3. Spatial Modulation (기존 로직 유지)
        if hasattr(self, 'use_spatial_modulation') and self.use_spatial_modulation and self.spatial_mod is not None and text_emb is not None:
            out = self.spatial_mod(out, text_emb)

        # ==========================================
        # 🌟 4. Cross-Attention 수행 (독립 라우팅 로직)
        # ==========================================
        if self.use_cross_attn and self.cross_attn_blocks is not None:
            if dense_text is not None and attention_mask is not None:
                B, C, D, H, W = out.shape
                N = D * H * W
                
                # 입구: 1D로 펼치기
                out_flat = out.view(B, C, N).permute(0, 2, 1)
                
                # 1. 쿼리(Q) 입력 결정 (이미지 투영)
                if self.project_image_cross_attn:
                    q_input = self.image_proj_in(out_flat)
                else:
                    q_input = out_flat
                    
                # 2. 키/밸류(K, V) 입력 결정 (텍스트 투영)
                if self.project_text_cross_attn:
                    k_input = self.text_proj_in(dense_text)
                else:
                    k_input = dense_text
                    
                # 3. Attention 블록 연속 통과
                for attn_block in self.cross_attn_blocks:
                    q_input = attn_block(q_input, k_input, attention_mask)
                    
                # 4. 출력 및 Global Residual 처리
                if self.project_image_cross_attn:
                    attn_out_flat = self.image_proj_out(q_input)
                    out_flat = out_flat + attn_out_flat # 외부 잔차 덧셈
                else:
                    out_flat = q_input # 내부 잔차가 이미 적용되어 있음
                
                # 출구: 3D 복구
                out = out_flat.permute(0, 2, 1).contiguous().view(B, C, D, H, W)

        return out


class TextCondConvBlock3d(nn.Module):
    """cond_type='film' 일 때만 사용되는 통합형 Conv 블록"""
    def __init__(self, in_channels, out_channels, text_dim=None, bottleneck_ratio=4, common_dim=2560, use_zero_init=True, use_res_film_norm=False):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1, bias=True)
        self.act = nn.LeakyReLU(inplace=True)
        
        self.use_text_cond = (text_dim is not None)
        
        if self.use_text_cond:
            # 🌟 Affine=False로 두고 Text가 Scale/Shift를 담당
            self.norm = nn.InstanceNorm3d(out_channels, affine=False)
            
            # hidden_dim = max(text_dim // bottleneck_ratio, out_channels)
            hidden_dim = common_dim
            if use_res_film_norm:
                self.text_mlp = nn.Sequential(
                nn.LayerNorm(text_dim),
                nn.Linear(text_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, out_channels * 2) # delta_gamma, delta_beta 예측
            )
            else:
                self.text_mlp = nn.Sequential(
                nn.Linear(text_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, out_channels * 2) # delta_gamma, delta_beta 예측
            )

            if use_zero_init:
                nn.init.zeros_(self.text_mlp[-1].weight)
                nn.init.zeros_(self.text_mlp[-1].bias)
        else:
            # text_cond가 안 쓰이는 층이라면 일반 IN 사용
            self.norm = nn.InstanceNorm3d(out_channels, affine=True)

    def forward(self, x, text_emb=None):
        out = self.conv(x)
        out = self.norm(out)
        
        if self.use_text_cond and text_emb is not None:
            B, C = out.shape[:2]
            cond = self.text_mlp(text_emb)
            gamma, beta = torch.split(cond, C, dim=1)
            gamma = gamma.view(B, C, 1, 1, 1)
            beta = beta.view(B, C, 1, 1, 1)
            
            # 🌟 Scale & Shift 직접 수행
            out = out * (1.0 + gamma) + beta
            
        out = self.act(out)
        return out


class PromptDecoder(nn.Module):
    def __init__(
        self, 
        prompt_dim=2048,  # 외부에서 이미 맞춰져서 들어오는 공통 차원
        num_layers=3, 
        num_heads=8, 
        pe_type='sinusoidal', 
        bottleneck_size=(4, 7, 7)
    ):
        super().__init__()
        self.prompt_dim = prompt_dim
        self.pe_type = pe_type
        
        # 🌟 1. 자체 구현된 3D Positional Encoding (투영 제거됨, 바로 prompt_dim 사용)
        if self.pe_type == 'learnable':
            self.pos_embed = nn.Parameter(torch.zeros(1, prompt_dim, *bottleneck_size))
            nn.init.trunc_normal_(self.pos_embed, std=0.02)
        elif self.pe_type == 'sinusoidal':
            # 인스턴스화 시점에 주파수 맵을 한 번만 계산하여 버퍼에 등록 (메모리 최적화)
            pe = self._get_3d_sinusoidal_pe(*bottleneck_size, prompt_dim)
            self.register_buffer("pos_embed", pe)
        else:
            self.pos_embed = None

        # 2. Transformer Decoder Layers
        self.layers = nn.ModuleList([
            nn.TransformerDecoderLayer(
                d_model=prompt_dim,
                nhead=num_heads,
                dim_feedforward=prompt_dim,
                dropout=0.1,
                activation='gelu',
                batch_first=True
            ) for _ in range(num_layers)
        ])

    def _get_3d_sinusoidal_pe(self, d, h, w, dim, temperature=10000):
        """
        D, H, W 공간 축에 대해 고유한 주파수를 부여하는 3D Sinusoidal 함수
        """
        # 채널을 3개의 축(D, H, W)으로 균등하게 분할
        dim_d = (dim // 3 // 2) * 2
        dim_h = (dim // 3 // 2) * 2
        dim_w = dim - dim_d - dim_h  # 남은 자투리 차원은 W에 할당

        def get_1d_pe(length, d_model):
            pe = torch.zeros(length, d_model)
            position = torch.arange(0, length, dtype=torch.float).unsqueeze(1)
            div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(temperature) / d_model))
            pe[:, 0::2] = torch.sin(position * div_term)
            if d_model > 1:
                pe[:, 1::2] = torch.cos(position * div_term)
            return pe

        # 1D 주파수를 3D 그리드로 확장
        pe_d = get_1d_pe(d, dim_d).view(d, 1, 1, dim_d).expand(d, h, w, dim_d)
        pe_h = get_1d_pe(h, dim_h).view(1, h, 1, dim_h).expand(d, h, w, dim_h)
        pe_w = get_1d_pe(w, dim_w).view(1, 1, w, dim_w).expand(d, h, w, dim_w)

        # [D, H, W, dim] 형태로 결합 후 PyTorch 3D 비전 표준인 [1, dim, D, H, W] 로 변환
        pe = torch.cat([pe_d, pe_h, pe_w], dim=-1)
        return pe.permute(3, 0, 1, 2).unsqueeze(0)

    def forward(self, x_bottleneck, text_emb):
        # x_bottleneck: [B, prompt_dim, D, H, W]
        # text_emb: [B, prompt_dim]
        B, C, D, H, W = x_bottleneck.shape
        
        # 투영 단계 생략, 바로 이미지 피처로 사용
        img_feat = x_bottleneck
        
        # 🌟 PE 적용 (동적 해상도 방어 로직 포함)
        if self.pos_embed is not None:
            if self.pos_embed.shape[2:] != (D, H, W):
                # 입력 해상도가 변형되었을 경우 자연스럽게 Interpolation
                pe = F.interpolate(self.pos_embed, size=(D, H, W), mode='trilinear', align_corners=False)
            else:
                pe = self.pos_embed
            # permute 없이 원본 텐서에 즉시 Element-wise 합산 (가장 빠름)
            img_feat = img_feat + pe
            
        # 트랜스포머 입력 규격(Sequence)으로 평탄화: [B, D*H*W, prompt_dim]
        memory = rearrange(img_feat, 'b c d h w -> b (d h w) c')
        
        # 텍스트 투영 단계 생략 및 시퀀스화: [B, prompt_dim] -> [B, 1, prompt_dim]
        tgt = text_emb.unsqueeze(1)
        
        # Cross-Attention 통과
        for layer in self.layers:
            tgt = layer(tgt, memory)
            
        # [B, 1, prompt_dim] -> [B, prompt_dim] 으로 원상복구하여 반환
        return tgt.squeeze(1)


class VoxtellCrossAttnLayer(nn.Module):
    def __init__(self, embed_dim, num_heads, ffn_ratio=4.0, 
                 use_norm=False, use_ffn=False, use_kv_proj=False):
        super().__init__()
        
        self.use_norm = use_norm
        self.use_ffn = use_ffn
        self.use_kv_proj = use_kv_proj
        
        # 1. LayerNorm 옵션 처리
        self.norm1 = nn.LayerNorm(embed_dim) if self.use_norm else nn.Identity()
        self.norm2 = nn.LayerNorm(embed_dim) if self.use_norm else nn.Identity()
        
        # 2. Key / Value Projection 옵션 처리
        # (이미 [B, Seq, C]로 flatten되어 들어오므로 nn.Linear가 1x1x1 Conv와 완벽히 동일한 역할 수행)
        if self.use_kv_proj:
            self.k_proj = nn.Linear(embed_dim, embed_dim)
            self.v_proj = nn.Linear(embed_dim, embed_dim)
            
        # 기본적으로 nn.MultiheadAttention 내부에 Q, K, V를 위한 선형 투영(in_proj_weight)이 내장되어 있음
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        
        # 3. FFN 옵션 처리
        if self.use_ffn:
            ffn_hidden = int(embed_dim * ffn_ratio)
            self.ffn = nn.Sequential(
                nn.Linear(embed_dim, ffn_hidden),
                nn.GELU(),
                nn.Linear(ffn_hidden, embed_dim)
            )
        else:
            self.ffn = nn.Identity()
        
    def forward(self, query, kv):
        # query: [B, voxtell_heads, C]
        # kv: [B, D*H*W, C] 
        
        q_norm = self.norm1(query)
        
        # KV Projection 적용 여부
        if self.use_kv_proj:
            k = self.k_proj(kv)
            v = self.v_proj(kv)
        else:
            k = kv
            v = kv
            
        # Cross Attention 수행
        attn_out, _ = self.attn(query=q_norm, key=k, value=v)
        query = query + attn_out
        
        # FFN 수행
        if self.use_ffn:
            query = query + self.ffn(self.norm2(query))
            
        return query

        
class TextConditioningBlock(nn.Module):
    def __init__(self, in_channels, text_dim, cond_type='dynamic_concat', bottleneck_ratio=4, voxtell_heads=1, use_img2text_cross_attn=False, 
                 cross_attn_layers=1, cross_attn_heads=1, cross_attn_ffn_ratio=1.0,
                 cross_attn_use_norm=False, cross_attn_use_ffn=False, cross_attn_use_kv_proj=False):
        super().__init__()
        self.cond_type = cond_type
        self.in_channels = in_channels
        self.voxtell_heads = voxtell_heads  # 🌟 voxtell 헤드 수 저장
        self.use_img2text_cross_attn = use_img2text_cross_attn
        hidden_dim = max(text_dim // bottleneck_ratio, in_channels) 
        hidden_dim = 2560
        
        # 🌟 voxtell 로직 추가
        if cond_type == 'voxtell':
            self.mlp = nn.Sequential(
                nn.Linear(text_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, in_channels * self.voxtell_heads) # C * num_heads 만큼 출력
            )

            # Cross-Attention 모듈 리스트 생성
            if self.use_img2text_cross_attn:
                self.cross_attn_blocks = nn.ModuleList([
                    VoxtellCrossAttnLayer(
                        embed_dim=in_channels, 
                        num_heads=cross_attn_heads, 
                        ffn_ratio=cross_attn_ffn_ratio,
                        use_norm=cross_attn_use_norm,       
                        use_ffn=cross_attn_use_ffn,         
                        use_kv_proj=cross_attn_use_kv_proj
                    ) for _ in range(cross_attn_layers)
                ])
        
        elif cond_type == 'gated_adain':
            self.mlp = nn.Sequential(
                nn.Linear(text_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, in_channels * 3) 
            )

            nn.init.zeros_(self.mlp[-1].weight)
            nn.init.zeros_(self.mlp[-1].bias)
            
            self.norm = nn.InstanceNorm3d(in_channels, affine=False)

        elif cond_type in ['dynamic_add', 'dynamic_concat']:
            self.mlp = nn.Sequential(
                nn.Linear(text_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, in_channels * in_channels)
            )

            nn.init.zeros_(self.mlp[-1].weight)
            nn.init.zeros_(self.mlp[-1].bias)
            
            if cond_type == 'dynamic_concat':
                self.fusion = nn.Sequential(
                    nn.Conv3d(in_channels * 2, in_channels, kernel_size=1, bias=False),
                    nn.InstanceNorm3d(in_channels),
                    nn.LeakyReLU(inplace=True)
                )

    def forward(self, x, text_emb):
        B, C, D, H, W = x.shape
        if text_emb is None: return x
        
        # 🌟 voxtell 로직 실행
        if self.cond_type == 'voxtell':
            # cond: [B, C * num_heads]
            cond = self.mlp(text_emb)
            # cond: [B, num_heads, C]
            cond = cond.view(B, self.voxtell_heads, C)
            
            # 🌟 2. Image-to-Text Cross Attention (선택적 수행)
            if self.use_img2text_cross_attn:
                # Image Feature를 평탄화하여 Key, Value로 사용 [B, D*H*W, C]
                # transpose(1, 2)를 통해 공간 차원을 Sequence 길이(L)로 만듦
                kv_features = x.view(B, C, -1).transpose(1, 2)
                
                # 생성된 여러 레이어 통과하며 Query(Text) 업데이트
                for attn_layer in self.cross_attn_blocks:
                    cond = attn_layer(query=cond, kv=kv_features)

            # Dot Product 수행: Image(x)와 Text(cond) 간의 채널 차원(C) 내적
            # x shape: [B, C, D, H, W]
            # cond shape: [B, num_heads, C]
            # 출력 shape: [B, num_heads, D, H, W]
            sim_maps = torch.einsum('bcdhw,bnc->bndhw', x, cond)
            
            # 기존 Image Feature에 Similarity Maps를 Concat하여 반환
            return torch.cat([x, sim_maps], dim=1)  # 결과 채널: C + num_heads
            
        elif self.cond_type == 'film':
            # ... 기존 코드 동일 ...
            cond = self.mlp(text_emb)
            gamma, beta = torch.split(cond, self.in_channels, dim=1)
            return x * (1.0 + gamma.view(B, C, 1, 1, 1)) + beta.view(B, C, 1, 1, 1)
            
        elif self.cond_type == 'gated_adain':
            # ... 기존 코드 동일 ...
            cond = self.mlp(text_emb)
            gamma, beta, alpha = torch.split(cond, self.in_channels, dim=1)
            gamma = gamma.view(B, C, 1, 1, 1)
            beta  = beta.view(B, C, 1, 1, 1)
            alpha = alpha.view(B, C, 1, 1, 1)
            x_norm = self.norm(x)
            x_modulated = x_norm * (1.0 + gamma) + beta
            return x + alpha * x_modulated

        elif self.cond_type in ['dynamic_add', 'dynamic_concat']:
            # ... 기존 코드 동일 ...
            W_dyn = self.mlp(text_emb).view(B, C, C)
            x_flat = x.view(B, C, -1)
            text_feat = torch.bmm(W_dyn, x_flat).view(B, C, D, H, W)
            if self.cond_type == 'dynamic_add':
                return x + text_feat
            else:
                fused = self.fusion(torch.cat([x, text_feat], dim=1))
                return x + fused


# ---------------------------------------------------------
# 1. 🌟 수정된 모듈: Text-Image Interaction Head
# ---------------------------------------------------------
class GroundingHead(nn.Module):
    def __init__(
        self, 
        img_dim, 
        text_dim, 
        num_classes=1,
        proj_mode='text_to_img', # 'img_to_text', 'text_to_img', 'img_only', 'both_to_common'
        proj_type='mlp',         
        norm_type='layer',       
        use_scale_bias=True,
        common_dim=32,               # both_to_common 일 때 사용할 목표 차원
        bottleneck_ratio=8
    ):
        super().__init__()
        self.proj_mode = proj_mode
        self.norm_type = norm_type
        self.use_scale_bias = use_scale_bias

        # 🌟 1. proj_mode에 따른 올바른 common_dim 동적 할당 (버그 수정)
        if proj_mode == 'both_to_common':
            self.common_dim = common_dim
        elif proj_mode == 'text_to_img':
            self.common_dim = img_dim     # 텍스트를 이미지 차원에 맞춤
        elif proj_mode == 'img_to_text':
            self.common_dim = text_dim    # 이미지를 텍스트 차원에 맞춤
        elif proj_mode == 'img_only':
            self.common_dim = num_classes
        else:
            raise ValueError(f"지원하지 않는 proj_mode: {proj_mode}")

        # 🌟 1. Image Projection 수정 (text_to_img일 때는 원본 이미지 피처 보존)
        if proj_mode == 'text_to_img':
            self.img_proj = nn.Identity()
        elif proj_mode in ['img_to_text', 'both_to_common']:
            self.img_proj = nn.Conv3d(img_dim, self.common_dim, kernel_size=1)
        elif proj_mode == 'img_only':
            self.img_proj = nn.Conv3d(img_dim, num_classes, kernel_size=1)

        if proj_mode in ['text_to_img', 'both_to_common']:
            # hidden_dim = max(text_dim // bottleneck_ratio, self.common_dim) # 최소 in_channels 크기는 보장
            hidden_dim = common_dim
            if proj_type == 'linear':
                self.text_proj = nn.Linear(text_dim, self.common_dim)
            elif proj_type == 'mlp':
                self.text_proj = nn.Sequential(
                    # nn.LayerNorm(text_dim),  
                    nn.Linear(text_dim, hidden_dim), # text_dim
                    nn.GELU(),
                    nn.Linear(hidden_dim, self.common_dim) # text_dim
                )
            elif proj_type == 'ln_mlp':
                self.text_proj = nn.Sequential(
                    nn.LayerNorm(text_dim),
                    nn.Linear(text_dim, hidden_dim), # text_dim
                    nn.GELU(),
                    nn.Linear(hidden_dim, self.common_dim) # text_dim
                )
        elif proj_mode == 'img_to_text':
            self.text_proj = nn.Identity() # 텍스트 차원 유지
        elif proj_mode == 'img_only':
            self.text_proj = None

        # 4. LayerNorm 모듈 선언
        if self.norm_type == 'layer' and proj_mode != 'img_only':
            self.img_ln = nn.LayerNorm(self.common_dim)
            self.text_ln = nn.LayerNorm(self.common_dim)

        # 5. Logit Scale & Bias
        if use_scale_bias:
            if self.norm_type == 'layer':
                self.logit_scale = nn.Parameter(torch.tensor(0.0))
            else:
                self.logit_scale = nn.Parameter(torch.tensor(np.log(1 / 0.07)))
            self.logit_bias = nn.Parameter(torch.zeros([]))

    def forward(self, img_feat, text_emb=None):
        if self.proj_mode == 'img_only':
            logit = self.img_proj(img_feat)
            if self.use_scale_bias:
                safe_scale = torch.clamp(self.logit_scale, max=np.log(100.0))
                logit = logit * torch.exp(safe_scale) + self.logit_bias
            return logit

        # Projection
        v_I = self.img_proj(img_feat)   
        v_T = self.text_proj(text_emb)  

        # Normalization
        if self.norm_type == 'l2':
            v_I = F.normalize(v_I, p=2, dim=1) 
            v_T = F.normalize(v_T, p=2, dim=1)
        elif self.norm_type == 'layer':
            v_I = v_I.permute(0, 2, 3, 4, 1)
            v_I = self.img_ln(v_I)
            v_I = v_I.permute(0, 4, 1, 2, 3) 
            v_T = self.text_ln(v_T)

        logit = torch.einsum('bczyx, bc -> bzyx', v_I, v_T).unsqueeze(1)

        # Scaling for LayerNorm
        if self.norm_type == 'layer':
            logit = logit / np.sqrt(self.common_dim)

        # Scale & Bias
        if self.use_scale_bias:
            safe_scale = torch.clamp(self.logit_scale, max=np.log(100.0))
            logit = logit * torch.exp(safe_scale) + self.logit_bias

        return logit


# ---------------------------------------------------------
# 2. 메인 네트워크 (Grounding U-Net)
# ---------------------------------------------------------
class GroundingResEncUNet3D(nn.Module):
    def __init__(
        self, 
        text_dim=2560, 
        in_channels=1, 
        num_classes=1,
        deep_supervision=False,
        proj_mode='text_to_img',
        proj_type='mlp',
        norm_type='layer',
        use_scale_bias=True,
        common_dim=64,
        dec_cond_stages=None,
        dec_cond_type='dynamic_concat',
        dec_bottleneck_ratio=4,
        use_prompt_decoder=True,
        prompt_dim=512,
        prompt_layers=3,
        prompt_heads=8,
        prompt_pe_type='sinusoidal',
        bottleneck_size=(4, 7, 7),
        voxtell_heads=None,  # 🌟 voxtell 전용 파라미터: 각 stage별 num_heads 리스트 (예: [4, 4, 4, 4, 4])
        project_bottleneck=False,  # 🌟 신규: bottleneck 투영 여부
        project_text=False,        # 🌟 신규: text 임베딩 투영 여부
        project_dim=2048,           # 🌟 신규: 투영할 공통 차원
        enc_cond_stages=None,            # 예: [3, 4, 5] (마지막 3개 스테이지 및 바틀넥에 적용)
        enc_cond_type='residual_film',
        enc_adain_target='second',       # 'none', 'both', 'first', 'second' (ResBlock 내 위치)
        enc_block_apply_mode='last',     # 'all', 'last' (EncoderStage 내 어느 블록에 적용할지)
        bottleneck_cross_attn_layers=0,
        bottleneck_cross_attn_dim=768,
        bottleneck_cross_attn_heads=8,
        btn_project_image_cross_attn=False,
        btn_project_text_cross_attn=False,
        project_image_cross_attn=False,
        project_text_cross_attn=False,
        use_cross_attn_norm=False,
        cross_attn_common_dims=256, # 스칼라 또는 리스트
        cross_attn_layers=None,
        cross_attn_heads=8,
        use_sink_token=True,
        use_gamma=True,
        use_zero_init=True,     
        use_cross_attn_ffn=True, 
        ffn_ratio=1.0,
        use_res_film_norm=False,
        use_text_self_attn=False,
        text_self_attn_layers=3,
        text_self_attn_heads=8,
        update_global_from_dense=False,
        encoder_features=[32, 64, 128, 256, 320, 320], 
        encoder_blocks=[1, 3, 4, 6, 6, 6],             
        decoder_blocks=[1, 1, 1, 1, 1],    
        scale_down=False,
        scale_factor=2,            
        use_spatial_modulation=False,
        spatial_modulation_type='scale', # ['scale', 'bias', 'both']
        spatial_gating_activation='tanh', # ['tanh', 'sigmoid', 'none'],
        modulation_axis='both',
        interleave_relu=True,
        use_spatial_img_layernorm=False,
        use_query_refinement=False,
        image_proj_type='separate',
        proj_dim=64,
        use_query_ffn=False,
        num_refinement_layers=1,
        bias_query_mode='shared',
        use_dropout=False,      
        dropout_prob=0.1,
        use_categorical_embed=False,       
        num_pathology_classes=0,
        use_location_embed=False,          
        num_lung_segments=20,
    ):
        super().__init__()
        self.deep_supervision = deep_supervision
        self.use_prompt_decoder = use_prompt_decoder
        self.dec_cond_stages = dec_cond_stages if dec_cond_stages is not None else []
        
        if isinstance(dec_cond_type, str):
            dec_cond_type = [dec_cond_type]

        self.dec_cond_type = dec_cond_type
        self.proj_mode = proj_mode

        self.project_bottleneck = project_bottleneck
        self.project_text = project_text
        self.project_dim = project_dim

        self.enc_cond_stages = enc_cond_stages if enc_cond_stages is not None else []
        self.enc_cond_type = enc_cond_type
        self.enc_adain_target = enc_adain_target
        self.enc_block_apply_mode = enc_block_apply_mode

        self.cross_attn_heads = cross_attn_heads

        self.use_sink_token = use_sink_token
        self.use_gamma = use_gamma
        self.use_cross_attn_ffn = use_cross_attn_ffn

        self.cross_attn_common_dims = cross_attn_common_dims
        self.cross_attn_layers = cross_attn_layers if cross_attn_layers is not None else [0, 0, 0, 0, 0]

        self.project_image_cross_attn = project_image_cross_attn
        self.project_text_cross_attn = project_text_cross_attn
        self.use_cross_attn_norm = use_cross_attn_norm

        self.use_res_film_norm = use_res_film_norm

        self.use_text_self_attn = use_text_self_attn
        self.update_global_from_dense = update_global_from_dense
        
        self.scale_down = scale_down
        self.scale_factor = scale_factor

        self.use_categorical_embed = use_categorical_embed
        self.use_location_embed = use_location_embed
        self.num_pathology_classes = num_pathology_classes

        # 🌟 인덱스를 text_dim 크기의 벡터로 매핑하는 Learnable Embedding Layer
        if self.use_categorical_embed:
            self.category_embed = nn.Sequential(
                # nn.Linear(num_pathology_classes, text_dim),
                # nn.GELU(),  
                # nn.Linear(text_dim, text_dim)
            )

        # 🌟 Location 임베딩 (Multi-hot Vector -> MLP -> text_dim)
        if self.use_location_embed:
            self.location_embed = nn.Sequential(
                # nn.Linear(num_lung_segments, text_dim),
                # nn.GELU(),  
                # nn.Linear(text_dim, text_dim)
            )

        # 둘 다 사용 시 Combined Linear 생성
        if self.use_categorical_embed and self.use_location_embed:
            combined_dim = num_pathology_classes + num_lung_segments 
            self.combined_embed = nn.Sequential(
                # nn.Linear(combined_dim, 2560),
                # nn.Linear(combined_dim, text_dim),
                # nn.GELU(),  
                # nn.Linear(text_dim, text_dim)
            )

        if self.use_text_self_attn:
            self.text_self_attn = TextSelfAttention(
                dim=text_dim, 
                num_heads=text_self_attn_heads, 
                num_layers=text_self_attn_layers
            )
        else:
            self.text_self_attn = None
            
        features = encoder_features
        blocks_enc = encoder_blocks
        blocks_dec = decoder_blocks
        
        strides = [1, 2, 2, 2, 2, 2, 2]
        
        # 바틀넥 채널 (예: 320)
        bottleneck_dim = features[-1]

        if voxtell_heads is None:
            self.voxtell_heads = [1, 1, 1, 1, 1]
        else:
            # assert len(voxtell_heads) == len(blocks_dec), "voxtell_heads must match the number of decoder stages (5)"
            self.voxtell_heads = voxtell_heads

        # ---------------------------------------------------------
        # 🌟 신규: Text Projection
        # ---------------------------------------------------------
        if self.project_text:
            self.project_text_embed = nn.Sequential(
                nn.Linear(in_features=text_dim, out_features=project_dim, bias=True),
                nn.GELU(approximate='none'),
                nn.Linear(in_features=project_dim, out_features=project_dim, bias=True)
            )
            base_text_dim = project_dim
        else:
            self.project_text_embed = None
            base_text_dim = text_dim
            
        current_text_dim = base_text_dim
        self.final_text_dim = current_text_dim

        # ---------------------------------------------------------
        # 🌟 신규: Bottleneck Projection
        # ---------------------------------------------------------
        if self.project_bottleneck:
            self.project_bottleneck_embed = nn.Sequential(
                nn.Linear(in_features=features[-1], out_features=project_dim, bias=True),
                nn.GELU(approximate='none'),
                nn.Linear(in_features=project_dim, out_features=project_dim, bias=True)
            )
            bottleneck_dim = project_dim
        else:
            self.project_bottleneck_embed = None
            bottleneck_dim = features[-1]


        # 🌟 바틀넥 Cross-Attention 모듈 세팅
        if bottleneck_cross_attn_layers > 0:
            attn_in_dim = bottleneck_cross_attn_dim if btn_project_image_cross_attn else features[-1]
            attn_text_dim = bottleneck_cross_attn_dim if btn_project_text_cross_attn else text_dim
            
            if btn_project_image_cross_attn:
                self.btn_img_proj_in = nn.Sequential(
                    nn.LayerNorm(features[-1]) if use_cross_attn_norm else nn.Identity(),
                    nn.Linear(features[-1], bottleneck_cross_attn_dim),
                    nn.GELU(approximate='none'),
                    nn.Linear(bottleneck_cross_attn_dim, bottleneck_cross_attn_dim)
                )
                self.btn_img_proj_out = nn.Linear(bottleneck_cross_attn_dim, features[-1])
                nn.init.zeros_(self.btn_img_proj_out.weight)
                nn.init.zeros_(self.btn_img_proj_out.bias)
                
            if btn_project_text_cross_attn:
                self.btn_txt_proj_in = nn.Sequential(
                    nn.LayerNorm(text_dim) if use_cross_attn_norm else nn.Identity(),
                    nn.Linear(text_dim, text_dim),
                    nn.GELU(approximate='none'),
                    nn.Linear(text_dim, bottleneck_cross_attn_dim)
                )
                
            self.btn_cross_attn_blocks = nn.ModuleList([
                VoxelCrossAttentionBlock(
                    in_channels=attn_in_dim, 
                    text_dim=attn_text_dim, 
                    num_heads=bottleneck_cross_attn_heads,
                    use_sink_token=use_sink_token,
                    use_gamma=use_gamma,
                    use_ffn=use_cross_attn_ffn,
                    ffn_ratio=ffn_ratio,
                    use_norm=use_cross_attn_norm
                ) for _ in range(bottleneck_cross_attn_layers)
            ])
            self.btn_project_image_cross_attn = btn_project_image_cross_attn
            self.btn_project_text_cross_attn = btn_project_text_cross_attn
        else:
            self.btn_cross_attn_blocks = None

        # 1. Encoder
        self.encoder = nn.ModuleList()
        current_in = in_channels
        for i in range(len(features)):
            # 🌟 현재 Encoder Stage에 텍스트 컨디셔닝을 할지 판단
            is_enc_cond_active = i in self.enc_cond_stages
            
            # self.encoder.append(EncoderStage(
            #     in_channels=current_in, 
            #     out_channels=features[i], 
            #     num_blocks=blocks_enc[i], 
            #     stride=strides[i]
            # ))

            self.encoder.append(EncoderStage(
                in_channels=current_in, 
                out_channels=features[i], 
                num_blocks=blocks_enc[i], 
                stride=strides[i],
                use_text_cond=is_enc_cond_active,
                text_dim=base_text_dim, 
                adain_target=self.enc_adain_target if is_enc_cond_active else 'none',
                cond_type=self.enc_cond_type,
                block_apply_mode=self.enc_block_apply_mode,
                bottleneck_ratio=dec_bottleneck_ratio,
                common_dim=common_dim
            ))
            current_in = features[i]
            
        # 2. Prompt Decoder
        if use_prompt_decoder:
            self.prompt_decoder = PromptDecoder(
                prompt_dim=base_text_dim, 
                num_layers=prompt_layers, 
                num_heads=prompt_heads,
                pe_type=prompt_pe_type,
                bottleneck_size=bottleneck_size
            )
        else:
            self.prompt_decoder = None

        # 3. Decoder & Grounding Heads
        self.decoder = nn.ModuleList()

        # self.grounding_heads = nn.ModuleList() 
        self.grounding_heads = nn.ModuleDict() # 🌟 Dict 형태로 변경하여 키(Key) 매핑 활용

        # 🌟 Decoder 진입 전 초기 채널 (Bottleneck의 출력 채널)
        current_dec_in = bottleneck_dim

        for idx, i in enumerate(range(len(features)-1, 0, -1)):
            level_idx = i - 1
            skip_in = features[i-1]
            dec_out = features[i-1]
            is_cond_active = level_idx in self.dec_cond_stages
            
            # 'voxtell'이 리스트(dec_cond_type) 안에 있는지 확인
            stage_num_heads = self.voxtell_heads[level_idx] if (is_cond_active and 'voxtell' in dec_cond_type) else 0

            # 현재 level_idx에 해당하는 어텐션 스태킹 횟수 가져오기
            num_cross_attn_layers = self.cross_attn_layers[idx] 
            use_cross_attn = num_cross_attn_layers > 0

            stage_cross_attn_heads = self.cross_attn_heads[idx] if isinstance(self.cross_attn_heads, list) else self.cross_attn_heads
            stage_common_dim = self.cross_attn_common_dims[idx] if isinstance(self.cross_attn_common_dims, list) else self.cross_attn_common_dims

            # current_dec_in은 이전 스테이지에서 넘어오는 채널 (voxtell 사용 시 증가됨)
            self.decoder.append(DecoderStage(
                in_channels=current_dec_in, 
                skip_channels=skip_in, 
                out_channels=dec_out, 
                num_convs=blocks_dec[i-1],
                use_text_cond=is_cond_active,
                cond_type=dec_cond_type,
                text_dim=current_text_dim, 
                bottleneck_ratio=dec_bottleneck_ratio,
                voxtell_heads=stage_num_heads,  
                common_dim=common_dim,
                use_cross_attn=use_cross_attn,                 
                cross_attn_heads=stage_cross_attn_heads,  
                use_sink_token=self.use_sink_token,
                use_gamma=self.use_gamma,
                use_zero_init=use_zero_init,
                use_cross_attn_ffn=self.use_cross_attn_ffn,
                ffn_ratio=ffn_ratio,
                num_cross_attn_layers=num_cross_attn_layers,   
                cross_attn_common_dim=stage_common_dim,
                project_image_cross_attn=self.project_image_cross_attn,
                project_text_cross_attn=self.project_text_cross_attn,
                use_cross_attn_norm=self.use_cross_attn_norm,        
                use_res_film_norm=self.use_res_film_norm,
                use_spatial_modulation=use_spatial_modulation,
                spatial_modulation_type=spatial_modulation_type,
                spatial_gating_activation=spatial_gating_activation,
                modulation_axis=modulation_axis,
                interleave_relu=interleave_relu,
                use_spatial_img_layernorm=use_spatial_img_layernorm,
                use_query_refinement=use_query_refinement,
                image_proj_type=image_proj_type,
                proj_dim=proj_dim,
                use_query_ffn=use_query_ffn,
                num_refinement_layers=num_refinement_layers,
                bias_query_mode=bias_query_mode,
                use_dropout=use_dropout,    # 🌟 파라미터 전달
                dropout_prob=dropout_prob,
            ))
            
            # voxtell 적용 후, Head와 다음 단계 Decoder의 입력으로 쓰일 실제 채널 크기
            final_out_channels = dec_out + stage_num_heads

            if self.deep_supervision or level_idx == 0:
                head = GroundingHead(
                    img_dim=final_out_channels, 
                    text_dim=current_text_dim, 
                    num_classes=num_classes, # 🌟 Head로 전달
                    proj_mode=proj_mode, 
                    proj_type=proj_type, 
                    norm_type=norm_type, 
                    use_scale_bias=use_scale_bias, 
                    common_dim=common_dim
                )
                
                # 생성된 Head를 문자열 키(예: '0', '1', '2'...)로 저장
                self.grounding_heads[str(level_idx)] = head

            # head = GroundingHead(
            #     final_out_channels, current_text_dim, proj_mode, proj_type, 
            #     norm_type, use_scale_bias, common_dim
            # )
            
            # if not self.deep_supervision and level_idx != 0:
            #     for param in head.parameters():
            #         param.requires_grad = False
                    
            # self.grounding_heads.append(head)
            
            # 다음 Decoder Stage의 Upsample 입력 채널 업데이트
            current_dec_in = final_out_channels

    def forward(self, x, global_text=None, dense_text=None, attention_mask=None, category_idx=None, location_multihot=None, lobe_mask=None):
        # 🌟 원본 이미지의 공간 해상도 저장 (D, H, W) - 나중에 업스케일링 시 사용
        orig_spatial_shape = x.shape[2:]

        # 🌟 다운스케일 적용
        if self.scale_down and self.scale_factor > 1:
            # 부동소수점 에러를 방지하기 위해 타겟 사이즈를 명시적으로 계산
            target_shape = [max(1, int(s / self.scale_factor)) for s in orig_spatial_shape]
            x = F.interpolate(
                x, 
                size=target_shape, 
                mode='trilinear', 
                align_corners=False
            )

        llm_text_emb = global_text 
        structured_emb = None

        if self.use_categorical_embed or self.use_location_embed:
            # 🌟 [추가] Category Index 안전 처리 (-1 대응)
            if self.use_categorical_embed and category_idx is not None:
                # 1. 유효한 인덱스(>=0)인지 확인하는 마스크 생성 [B, 1]
                valid_cat_mask = (category_idx >= 0).float().unsqueeze(-1) 
                
                # 2. F.one_hot 에러를 막기 위해 임시로 -1을 0으로 변경 (어차피 마스크로 지울 예정)
                safe_idx = torch.clamp(category_idx, min=0) 
                
                # 3. One-hot 변환 후, Dropout 걸렸던 곳(-1)은 마스크를 곱해 완전한 0 벡터로 만듦
                one_hot_idx = F.one_hot(safe_idx, num_classes=self.num_pathology_classes).float()
                one_hot_idx = one_hot_idx * valid_cat_mask

            # ==================================================
            # 분기 처리 (기존 로직 유지하되 새로 만든 one_hot_idx 사용)
            # ==================================================
            if self.use_categorical_embed and self.use_location_embed and category_idx is not None and location_multihot is not None:
                combined_vec = torch.cat([one_hot_idx, location_multihot], dim=-1)
                structured_emb = self.combined_embed(combined_vec) # [B, 2560]
                
            elif self.use_location_embed and location_multihot is not None:
                # location_multihot은 Dataset에서 이미 0벡터로 만들었으므로 그대로 사용
                structured_emb = self.location_embed(location_multihot) # [B, 2560]
                
            elif self.use_categorical_embed and category_idx is not None:
                structured_emb = self.category_embed(one_hot_idx) # [B, 2560]

        # 3. 🌟 최종 결합 (Feature Fusion)
        if llm_text_emb is not None and structured_emb is not None:
            # 둘 다 있으면 더한다 (Addition) - 수학적으로 가장 안정적인 밸런싱
            text_emb = llm_text_emb + structured_emb
            # text_emb = torch.cat([llm_text_emb, structured_emb], dim=-1)
            # --------------------------------------------------------
            # [참고: Concat 기반 Gated Fusion 버전을 원하실 경우 주석 해제]
            # ※ 주의: 이 방식을 쓰려면 모델 __init__에 아래 레이어가 선언되어 있어야 합니다.
            # self.fusion_linear = nn.Linear(text_dim * 2, text_dim)
            #
            # cat_emb = torch.cat([llm_text_emb, structured_emb], dim=-1) # [B, 5120]
            # text_emb = self.fusion_linear(cat_emb)                      # [B, 2560]
            # --------------------------------------------------------

        elif structured_emb is not None:
            text_emb = structured_emb
            
        elif llm_text_emb is not None:
            text_emb = llm_text_emb
            
        else:
            text_emb = None

        # 🌟 신규: Text Self-Attention 적용 및 Global Text 업데이트
        if self.use_text_self_attn and self.text_self_attn is not None and dense_text is not None:
            # 1. Dense Text를 Self-Attention으로 업데이트 (Contextualization)
            dense_text = self.text_self_attn(dense_text, attention_mask)
            
            # 2. 업데이트된 Dense Text를 바탕으로 Global Text 갱신 여부 확인
            if self.update_global_from_dense and attention_mask is not None:
                batch_size = dense_text.size(0)
                # attention_mask가 1인 개수를 세어서, 마지막 유효 토큰(EOS)의 인덱스를 찾음
                last_token_idx = attention_mask.sum(dim=1).long() - 1
                # 인덱스 범위 초과 방지 (최소 0 이상)
                last_token_idx = torch.clamp(last_token_idx, min=0) 
                
                # 배치 내 각 샘플별로 마지막 토큰의 임베딩을 추출 [B, D]
                global_text = dense_text[torch.arange(batch_size, device=dense_text.device), last_token_idx]

        # text_emb = global_text

        if self.project_text and self.project_text_embed is not None and text_emb is not None:
            text_emb = self.project_text_embed(text_emb)

        if lobe_mask is not None:
            # lobe_mask shape: [B, 1, D, H, W]
            lobe_mask = lobe_mask.squeeze(1).long() # [B, D, H, W]
            
            # One-hot 변환: shape [B, D, H, W, 6] -> [B, 6, D, H, W]
            lobe_onehot = F.one_hot(lobe_mask, num_classes=6).permute(0, 4, 1, 2, 3).to(x.dtype)
            
            # 배경(0번 인덱스) 제외하고 1~5번 lobe 채널(5개)만 추출
            lobe_features = lobe_onehot[:, 1:, ...] # [B, 5, D, H, W]
            
            # 원본 Image(x)와 Concat -> [B, 6, D, H, W]
            x = torch.cat([x, lobe_features], dim=1)
            
        skips = []
        out = x
        for enc in self.encoder:
            if self.enc_cond_stages:
                out = enc(out, text_emb=text_emb)
            else:
                out = enc(out)
            skips.append(out)
            
        bottleneck_feat = skips.pop() 

        if self.project_bottleneck and self.project_bottleneck_embed is not None:
            bottleneck_feat = bottleneck_feat.permute(0, 2, 3, 4, 1)
            bottleneck_feat = self.project_bottleneck_embed(bottleneck_feat)
            bottleneck_feat = bottleneck_feat.permute(0, 4, 1, 2, 3)
        
        if self.use_prompt_decoder and self.prompt_decoder is not None:
            active_text_emb = self.prompt_decoder(bottleneck_feat, text_emb)
        else:
            active_text_emb = text_emb
            
        if hasattr(self, 'btn_cross_attn_blocks') and self.btn_cross_attn_blocks is not None:
            if dense_text is not None and attention_mask is not None:
                B, C, D, H, W = bottleneck_feat.shape
                out_flat = bottleneck_feat.view(B, C, D*H*W).permute(0, 2, 1)
                
                q_input = self.btn_img_proj_in(out_flat) if self.btn_project_image_cross_attn else out_flat
                k_input = self.btn_txt_proj_in(dense_text) if self.btn_project_text_cross_attn else dense_text
                
                for attn_block in self.btn_cross_attn_blocks:
                    q_input = attn_block(q_input, k_input, attention_mask)
                    
                if self.btn_project_image_cross_attn:
                    attn_out_flat = self.btn_img_proj_out(q_input)
                    out_flat = out_flat + attn_out_flat
                else:
                    out_flat = q_input
                    
                bottleneck_feat = out_flat.permute(0, 2, 1).contiguous().view(B, C, D, H, W)

        out = bottleneck_feat
        seg_outputs = []
        num_stages = len(self.decoder)
        
        for i, dec in enumerate(self.decoder):
            skip = skips.pop() 
            out = dec(out, skip, text_emb, dense_text, attention_mask)
            
            level_idx = num_stages - 1 - i
            
            if str(level_idx) in self.grounding_heads:
                logit = self.grounding_heads[str(level_idx)](out, active_text_emb)
                seg_outputs.append(logit)
        
        seg_outputs = seg_outputs[::-1]

        # 🌟 업스케일 적용 (원본 이미지의 형태인 orig_spatial_shape로 복원)
        if self.scale_down and self.scale_factor > 1:
            upscaled_outputs = []
            for logit in seg_outputs:
                upscaled_logit = F.interpolate(
                    logit, 
                    size=orig_spatial_shape, 
                    mode='trilinear', 
                    align_corners=False
                )
                upscaled_outputs.append(upscaled_logit)
            seg_outputs = upscaled_outputs
            
        return seg_outputs if self.deep_supervision else seg_outputs[0]


# Architecture used by the released representative checkpoint.
GROUNDING_CONFIG = {
    "text_dim": 2560,
    "in_channels": 1,
    "num_classes": 1,
    "deep_supervision": False,
    "proj_mode": "img_only",
    "proj_type": "mlp",
    "norm_type": "none",
    "use_scale_bias": False,
    "common_dim": 2560,
    "enc_cond_stages": [],
    "enc_cond_type": "residual_film",
    "enc_adain_target": "second",
    "enc_block_apply_mode": "all",
    "dec_cond_stages": [0, 1, 2, 3, 4],
    "dec_cond_type": "residual_film",
    "dec_bottleneck_ratio": 1,
    "use_prompt_decoder": False,
    "prompt_dim": 512,
    "prompt_layers": 3,
    "prompt_heads": 8,
    "prompt_pe_type": "sinusoidal",
    "bottleneck_size": [4, 7, 7],
    "voxtell_heads": [1, 1, 1, 1, 1],
    "project_bottleneck": False,
    "project_text": False,
    "project_dim": 2048,
    "bottleneck_cross_attn_layers": 0,
    "bottleneck_cross_attn_dim": 320,
    "bottleneck_cross_attn_heads": 1,
    "btn_project_image_cross_attn": False,
    "btn_project_text_cross_attn": True,
    "project_image_cross_attn": False,
    "project_text_cross_attn": True,
    "use_cross_attn_norm": True,
    "cross_attn_common_dims": [320, 256, 128, 64, 32],
    "cross_attn_layers": [0, 0, 0, 0, 0],
    "cross_attn_heads": [1, 1, 1, 1, 1],
    "use_sink_token": False,
    "use_gamma": False,
    "use_zero_init": True,
    "use_cross_attn_ffn": False,
    "ffn_ratio": 1.0,
    "use_res_film_norm": False,
    "use_categorical_embed": False,
    "num_pathology_classes": 0,
    "use_location_embed": False,
    "num_lung_segments": 20,
    "use_dropout": False,
    "dropout_prob": 0.1,
}


def build_grounder(**overrides):
    """Build the architecture used by the released checkpoint."""
    config = dict(GROUNDING_CONFIG)
    config.update(overrides)
    return GroundingResEncUNet3D(**config)
