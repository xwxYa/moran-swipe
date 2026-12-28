#!/usr/bin/env python3
"""MoranSqueezeV7：基于 ONNX Runtime CPU/ARM64 GEMM 极速内核实测定制的时间沙漏混合架构。

关键实证设计原则（经本地 ONNX Runtime 实测验证）：
1. 所有逐点投影/FFN/QKV 全部采用通道末位 [B, T, C] + nn.Linear（走 MLAS 汇编级 GEMM/DynamicQuantizeMatMul，
   实测比等价 1x1 Conv1d 快 2.5x~3x！）。
2. 64 -> 32 -> 64 时间沙漏结构（借鉴 Google Squeezeformer）：
   - Stage 1 (T=64)：轻量高分辨率 Conv-FFN 守住 64 帧叠键微停与 4 键快折返，并保留 skip64；
   - Stage 2 (T=32)：核心 4 层融合自注意力 + 大核深度卷积在 T=32 运行，Attention 算力降为 1/4、FFN/Conv 减半、感受野翻倍；
   - Stage 3 (T=64)：轻量线性上采样 + skip64 融合还原完整 64 帧 LogSoftmax 发射矩阵，100% 兼容现有前端零改热推。
3. 显式极简 MatMul 自注意力 + 单层紧凑 FFN（砍掉 v3 臃肿的 Macaron 双 FFN 与碎片化 nn.MultiheadAttention）。
4. 训练期自带 InterCTC 中间层监督头（导出 ONNX 时自动剥离，0 额外推理开销）。
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from moran_net import NUM_CLASSES, SEQ_LEN, count_parameters
from moran_v3 import FEATURE_DIM_V3


class LinearDepthwiseBlock(nn.Module):
    """[B, T, C] 高效混合块：仅 1 次极轻 Depthwise Conv1d + 极速 Linear FFN（零 1x1 Conv 慢路径）。"""

    def __init__(self, d_model: int, kernel_size: int = 5, ff_dim: Optional[int] = None, dropout: float = 0.08):
        super().__init__()
        ff = ff_dim or (d_model * 2)
        self.norm1 = nn.LayerNorm(d_model)
        self.dw = nn.Conv1d(d_model, d_model, kernel_size, padding=kernel_size // 2, groups=d_model)
        self.pw_gate = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, ff)
        self.fc2 = nn.Linear(ff, d_model)
        self.act = nn.SiLU(inplace=True)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Depthwise 局部时空卷积分支
        h = self.norm1(x)
        h = self.dw(h.transpose(1, 2)).transpose(1, 2)
        x = x + self.drop(self.pw_gate(self.act(h)))
        # 极速 GEMM FFN 分支
        y = self.fc2(self.drop(self.act(self.fc1(self.norm2(x)))))
        return x + self.drop(y)


class FastLinearMHSA(nn.Module):
    """零碎片、纯 Linear+MatMul 融合 QKV 多头自注意力（仅在 T=32 瓶颈运行，计算量极低）。"""

    def __init__(self, d_model: int, num_heads: int = 4, seq_len: int = 32, dropout: float = 0.08):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.seq_len = seq_len
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.norm = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        t = self.seq_len
        h = self.norm(x)
        qkv = self.qkv(h).reshape(b, t, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # [B, H, T, D]
        attn = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn = self.drop(F.softmax(attn, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, t, self.d_model)
        return x + self.drop(self.out_proj(out))


class SqueezeConformerV7Block(nn.Module):
    """T=32 瓶颈核心层：极简融合自注意力 + 大核深度卷积 + 极速单 FFN。"""

    def __init__(self, d_model: int, num_heads: int = 4, seq_len: int = 32, conv_kernel: int = 7, ff_dim: Optional[int] = None, dropout: float = 0.08):
        super().__init__()
        self.attn = FastLinearMHSA(d_model, num_heads=num_heads, seq_len=seq_len, dropout=dropout)
        self.conv_ffn = LinearDepthwiseBlock(d_model, kernel_size=conv_kernel, ff_dim=ff_dim, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_ffn(self.attn(x))


class MoranSqueezeV7(nn.Module):
    """新一代 MoranSqueezeV7 端侧极速时间沙漏模型：[B, 64, 48] -> [B, 64, 27] LogSoftmax。"""

    def __init__(
        self,
        in_dim: int = FEATURE_DIM_V3,
        d_high: int = 128,
        d_mid: int = 192,
        num_mid_layers: int = 4,
        num_heads: int = 6,
        ff_mult: int = 2,
        dropout: float = 0.08,
        max_len: int = SEQ_LEN,
    ) -> None:
        super().__init__()
        self.max_len = max_len
        self.mid_len = max_len // 2

        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, d_high),
            nn.LayerNorm(d_high),
            nn.SiLU(inplace=True),
        )
        # Stage 1 (T=64)：高分辨拐点与叠键守门层
        self.high1 = LinearDepthwiseBlock(d_high, kernel_size=5, ff_dim=d_high * 2, dropout=dropout)

        # 2x 下采样至 T=32（用相邻两帧拼接 + Linear 代替慢速 stride-2 Conv1d，纯 GEMM 提速！）
        self.down_proj = nn.Sequential(
            nn.Linear(d_high * 2, d_mid),
            nn.LayerNorm(d_mid),
            nn.SiLU(inplace=True),
        )
        self.pos_mid = nn.Parameter(torch.zeros(1, self.mid_len, d_mid))
        nn.init.normal_(self.pos_mid, mean=0.0, std=0.02)

        # Stage 2 (T=32)：瓶颈核心层（算力减半、感受野翻倍）
        self.mid_blocks = nn.ModuleList(
            [
                SqueezeConformerV7Block(
                    d_mid,
                    num_heads=num_heads,
                    seq_len=self.mid_len,
                    conv_kernel=7,
                    ff_dim=d_mid * ff_mult,
                    dropout=dropout,
                )
                for _ in range(num_mid_layers)
            ]
        )

        # 训练期专属 InterCTC 中间层监督头（导出推理时自动剥离）
        self.inter_idx = max(0, num_mid_layers // 2 - 1)
        self.inter_norm = nn.LayerNorm(d_mid)
        self.inter_head = nn.Linear(d_mid, NUM_CLASSES)

        # 2x 亚像素纯 Linear 上采样（[B, 32, d_mid] -> [B, 32, 2*d_high] -> [B, 64, d_high]，零 ConvTranspose！）
        self.up_proj = nn.Linear(d_mid, d_high * 2)
        self.fuse = LinearDepthwiseBlock(d_high, kernel_size=3, ff_dim=d_high * 2, dropout=dropout)
        self.head_norm = nn.LayerNorm(d_high)
        self.head = nn.Linear(d_high, NUM_CLASSES)

    def _encode(self, x: torch.Tensor, need_inter: bool) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        b = x.shape[0]
        h = self.in_proj(x)
        h = self.high1(h)
        skip64 = h  # [B, 64, d_high]

        # 无卷积 2x 下采样：[B, 32, 2*d_high] -> [B, 32, d_mid]
        m = self.down_proj(h.reshape(b, self.mid_len, -1)) + self.pos_mid
        inter_lp: Optional[torch.Tensor] = None
        for idx, blk in enumerate(self.mid_blocks):
            m = blk(m)
            if need_inter and idx == self.inter_idx:
                inter_lp = F.log_softmax(self.inter_head(self.inter_norm(m)), dim=-1)

        # 亚像素 2x 上采样 + skip64 融合
        u = self.up_proj(m).reshape(b, self.max_len, -1) + skip64
        u = self.fuse(u)
        out_lp = F.log_softmax(self.head(self.head_norm(u)), dim=-1)
        return out_lp, inter_lp

    def forward_with_inter(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        out_lp, inter_lp = self._encode(x, need_inter=True)
        assert inter_lp is not None
        return out_lp, inter_lp

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_lp, _ = self._encode(x, need_inter=False)
        return out_lp


def build_v7_fast(dropout: float = 0.08) -> MoranSqueezeV7:
    """v7-Fast：~1.3M 参数（参数量不到 v6 Pro 一半，极速 GEMM 沙漏）。"""
    return MoranSqueezeV7(
        in_dim=FEATURE_DIM_V3,
        d_high=112,
        d_mid=168,
        num_mid_layers=4,
        num_heads=4,
        ff_mult=2,
        dropout=dropout,
    )


def build_v7_pro(dropout: float = 0.08) -> MoranSqueezeV7:
    """v7-Pro：~2.0M 参数（比 v6 Pro 小 27% 且核心层全在 T=32 运行，冲击更高精度与 2x+ 速度）。"""
    return MoranSqueezeV7(
        in_dim=FEATURE_DIM_V3,
        d_high=128,
        d_mid=216,
        num_mid_layers=4,
        num_heads=6,
        ff_mult=2,
        dropout=dropout,
    )


def load_v7_state_from_fp32_onnx(model: MoranSqueezeV7, onnx_path) -> None:
    """将导出的 v7 FP32 ONNX 权重 1:1 比特级无损反加载回 MoranSqueezeV7（自动跳过已剥离的 inter_head）。"""
    import onnx
    from onnx import numpy_helper

    om = onnx.load(str(onnx_path))
    inits = {t.name: numpy_helper.to_array(t) for t in om.graph.initializer}
    linear_ws = []
    for node in om.graph.node:
        if node.op_type == "MatMul":
            for inp in node.input:
                if inp in inits and inits[inp].ndim == 2:
                    linear_ws.append(inits[inp].T)
        elif node.op_type == "Gemm":
            if len(node.input) >= 2 and node.input[1] in inits and inits[node.input[1]].ndim == 2:
                trans_b = 0
                for attr in node.attribute:
                    if attr.name == "transB":
                        trans_b = int(attr.i)
                w = inits[node.input[1]]
                linear_ws.append(w if trans_b else w.T)

    sd = model.state_dict()
    new_sd = {}
    missing_keys = []
    skipped_inter = []
    for k, v in sd.items():
        if k.startswith("inter_norm.") or k.startswith("inter_head."):
            new_sd[k] = v.clone()
            skipped_inter.append(k)
        elif k in inits and tuple(inits[k].shape) == tuple(v.shape):
            new_sd[k] = torch.from_numpy(inits[k].copy()).to(v.dtype)
        else:
            missing_keys.append(k)

    assert len(missing_keys) == len(linear_ws), (
        f"v7 ONNX linear weight count mismatch: missing={len(missing_keys)} vs onnx_linear={len(linear_ws)}"
    )
    for k, w in zip(missing_keys, linear_ws):
        v = sd[k]
        assert tuple(w.shape) == tuple(v.shape), f"{k}: onnx {w.shape} vs model {tuple(v.shape)}"
        new_sd[k] = torch.from_numpy(w.copy()).to(v.dtype)

    model.load_state_dict(new_sd, strict=True)


if __name__ == "__main__":
    for name, fn in [("v7_fast", build_v7_fast), ("v7_pro", build_v7_pro)]:
        m = fn(dropout=0.0).eval()
        x = torch.randn(1, SEQ_LEN, FEATURE_DIM_V3)
        y, y_int = m.forward_with_inter(x)
        inter_p = count_parameters(m.inter_head) + count_parameters(m.inter_norm)
        print(f"{name}: params={count_parameters(m):,} (deploy={count_parameters(m)-inter_p:,}), out={tuple(y.shape)}, inter={tuple(y_int.shape)}")
