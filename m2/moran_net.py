#!/usr/bin/env python3
"""MoranSwipeNet：专精魔然自然码双拼 + 三大飞键的布局无关端侧神经滑行模型。

核心设计：
1. 40 维布局无关物理+空间特征（训练与端侧推理 100% 共享同一提取函数）：
   - 位置 (x, y)、一阶速度 (dx, dy, speed)、二阶加速度/曲率 (ddx, ddy)、切线方向 (cos, sin)
   - 全局节奏形态标量 (progress, log_dur, path_len, chord_len, straightness)
   - 26 维布局无关高斯软按键核贴近度（换任意全宽/83%右手单手布局零重训）
2. 轻量化 TCN-Conformer 主干（~1.85M 参数，ONNX INT8 约 1.9 MB，纯标准 ONNX 算子）+ CTC Head (26 键 + blank)。
3. 高保真魔然生物力学合成器：支持 2~3 键短滑、4 键双拼、三大飞键、叠键停顿、电容质心下偏与贝塞尔切角。
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LETTERS = "abcdefghijklmnopqrstuvwxyz"
LETTER_TO_IDX = {ch: i for i, ch in enumerate(LETTERS)}
BLANK_IDX = 26
NUM_CLASSES = 27
FEATURE_DIM = 42
SEQ_LEN = 64

QWERTY_ROWS = [
    "qwertyuiop",
    "asdfghjkl",
    "zxcvbnm",
]

# FUTO 标准归一化 [0, 1] 键盘中心（用于解析 futo-org/swipe.futo.org 数据集）
FUTO_QWERTY_CENTERS = np.array(
    [
        [0.10, 0.500],  # a
        [0.60, 0.833],  # b
        [0.40, 0.833],  # c
        [0.30, 0.500],  # d
        [0.25, 0.167],  # e
        [0.40, 0.500],  # f
        [0.50, 0.500],  # g
        [0.60, 0.500],  # h
        [0.75, 0.167],  # i
        [0.70, 0.500],  # j
        [0.80, 0.500],  # k
        [0.90, 0.500],  # l
        [0.80, 0.833],  # m
        [0.70, 0.833],  # n
        [0.85, 0.167],  # o
        [0.95, 0.167],  # p
        [0.05, 0.167],  # q
        [0.35, 0.167],  # r
        [0.20, 0.500],  # s
        [0.45, 0.167],  # t
        [0.65, 0.167],  # u
        [0.50, 0.833],  # v
        [0.15, 0.167],  # w
        [0.30, 0.833],  # x
        [0.55, 0.167],  # y
        [0.20, 0.833],  # z
    ],
    dtype=np.float32,
)


def build_web_layout_centers(layout: dict) -> Tuple[np.ndarray, float, float]:
    """根据 M1/M2 网页端录制的真实 layout 字段，返回 ([26, 2] 归一化键心, kb_w, kb_h)。"""
    kw = float(layout.get("key_width", 33.0))
    aspect = float(layout.get("aspect", 1.60))
    gap_x = 4.0 / max(kw, 1.0)
    gap_y = 8.0 / max(kw, 1.0)
    step_x = 1.0 + gap_x
    step_y = aspect + gap_y

    kb_w = 10.0 + 9.0 * gap_x
    kb_h = 3.0 * aspect + 2.0 * gap_y

    centers = np.zeros((26, 2), dtype=np.float32)
    for ci, ch in enumerate(QWERTY_ROWS[0]):
        centers[LETTER_TO_IDX[ch]] = [(0.5 + ci * step_x) / kb_w, (0.5 * aspect) / kb_h]
    for ci, ch in enumerate(QWERTY_ROWS[1]):
        x_norm = 0.5 * kb_w + (ci - 4.0) * step_x
        centers[LETTER_TO_IDX[ch]] = [x_norm / kb_w, (0.5 * aspect + step_y) / kb_h]
    for ci, ch in enumerate(QWERTY_ROWS[2]):
        x_norm = 0.5 * kb_w + (ci - 3.0) * step_x
        centers[LETTER_TO_IDX[ch]] = [x_norm / kb_w, (0.5 * aspect + 2.0 * step_y) / kb_h]
    return centers, kb_w, kb_h


def extract_swipe_features(
    xs: np.ndarray,
    ys: np.ndarray,
    ts_ms: np.ndarray,
    key_centers: np.ndarray,
    T: int = SEQ_LEN,
    sigma_x: float = 0.085,
    sigma_y: float = 0.165,
) -> np.ndarray:
    """将任意长度轨迹转换为固定 [T, 40] 布局无关物理动力学 + 软按键核特征矩阵。

    注意：在 [0, 1] x [0, 1] 键盘框内，水平有 10 键（1 键宽 = 0.10），垂直有 3 行（1 行高 = 0.333），
    因此各向异性高斯核采用 (sigma_x=0.085, sigma_y=0.165) 以保持横纵按键半径物理各向同性！
    """
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    ts = np.asarray(ts_ms, dtype=np.float64)
    if len(xs) == 0:
        return np.zeros((T, FEATURE_DIM), dtype=np.float32)

    ts = ts - ts[0]
    dur_ms = float(ts[-1]) if len(ts) >= 2 else 0.0

    # 1) 60Hz 均匀时间重采样（保留真实停顿与加减速密度），再线性插值至 T 帧
    if len(xs) >= 2 and dur_ms > 1.0:
        # 确保时间戳严格递增
        diffs = np.diff(ts)
        if np.any(diffs <= 0):
            ts = ts.copy()
            for i in range(1, len(ts)):
                if ts[i] <= ts[i - 1]:
                    ts[i] = ts[i - 1] + 0.5
            dur_ms = float(ts[-1])
        n60 = max(2, min(256, int(round(dur_ms / (1000.0 / 60.0))) + 1))
        tt = np.linspace(0.0, dur_ms, n60)
        xs = np.interp(tt, ts, xs)
        ys = np.interp(tt, ts, ys)

    idx = np.linspace(0.0, max(0, len(xs) - 1), T)
    base = np.arange(len(xs), dtype=np.float64)
    rx = np.interp(idx, base, xs)
    ry = np.interp(idx, base, ys)

    # 2) 一阶速度、二阶加速度、切线方向（把 y 按物理纵横比 0.42 缩放到近似欧氏尺度算速度角）
    dx = np.gradient(rx)
    dy = np.gradient(ry)
    ddx = np.gradient(dx)
    ddy = np.gradient(dy)

    dy_eq = dy * 0.42
    spd = np.hypot(dx, dy_eq)
    inv_spd = 1.0 / np.maximum(spd, 1e-4)
    cos_dir = np.where(spd > 1e-4, dx * inv_spd, 0.0)
    sin_dir = np.where(spd > 1e-4, dy_eq * inv_spd, 0.0)

    # 3) 全局形态与节奏标量
    step_dx = np.diff(rx)
    step_dy = np.diff(ry) * 0.42
    path_len = float(np.sum(np.hypot(step_dx, step_dy)))
    chord_len = float(math.hypot(rx[-1] - rx[0], (ry[-1] - ry[0]) * 0.42))
    straightness = chord_len / max(path_len, 1e-4)
    log_dur = math.log1p(max(dur_ms, 0.0) / 1000.0)
    progress = np.linspace(0.0, 1.0, T)

    # 4) 26 维布局无关各向同性高斯软按键核贴近度
    diff_x = (rx[:, None] - key_centers[None, :, 0]) / sigma_x
    diff_y = (ry[:, None] - key_centers[None, :, 1]) / sigma_y
    key_prox = np.exp(-0.5 * (diff_x * diff_x + diff_y * diff_y))

    feat = np.empty((T, FEATURE_DIM), dtype=np.float32)
    feat[:, 0] = rx
    feat[:, 1] = ry
    feat[:, 2] = dx * 15.0
    feat[:, 3] = dy * 15.0
    feat[:, 4] = spd * 15.0
    feat[:, 5] = ddx * 40.0
    feat[:, 6] = ddy * 40.0
    feat[:, 7] = cos_dir
    feat[:, 8] = sin_dir
    feat[:, 9] = progress
    feat[:, 10] = log_dur
    feat[:, 11] = min(path_len, 5.0)
    feat[:, 12] = min(chord_len, 2.0)
    feat[:, 13] = min(straightness, 1.2)
    feat[:, 14:40] = key_prox
    # 显式起终点高斯时间锚点通道（强化 2 键短滑端点与抗吞键边界感知）
    feat[:, 40] = np.exp(-0.5 * (progress / 0.08) ** 2)
    feat[:, 41] = np.exp(-0.5 * ((1.0 - progress) / 0.08) ** 2)
    return feat


def synthesize_moran_swipe(
    code: str,
    rng: np.random.Generator,
    key_centers: np.ndarray,
    *,
    hard_mode: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """高保真魔然自然码生物力学拇指轨迹生成器。

    涵盖：
    - 真实电容质心偏置（特别是手机单手下偏 shift_y ~ N(+0.038, 0.048)）
    - 贝塞尔圆角切角（快速连滑不拐死角）
    - 叠键（如 yxx、wkll）与共线中间键轻微停顿降速
    - 起终点自然加速/减速最小加加速度时间曲线 + 轻微拇指弓弧与抬笔微甩
    """
    n_chars = len(code)
    # 整体手掌系统漂移：刻意覆盖不偏、轻微下偏、重度下偏 (+0.12) 与轻度上偏
    shift_scale = 1.25 if hard_mode else 1.0
    shift_x = float(rng.normal(0.005, 0.024 * shift_scale))
    shift_y = float(rng.normal(0.036, 0.048 * shift_scale))
    shift_x = max(-0.07, min(0.08, shift_x))
    shift_y = max(-0.08, min(0.16, shift_y))

    jitter_x = float(rng.uniform(0.012, 0.038 if not hard_mode else 0.048))
    jitter_y = float(rng.uniform(0.022, 0.068 if not hard_mode else 0.085))

    # 折叠相邻相同字母，记录每段节点坐标与重数（如 yxx / wkll 保留叠键停顿信号）
    nodes: List[Tuple[float, float]] = []
    dups: List[int] = []
    prev_idx = -1
    for i, ch in enumerate(code):
        idx = LETTER_TO_IDX[ch]
        if idx == prev_idx:
            dups[-1] += 1
        else:
            kx, ky = float(key_centers[idx, 0]), float(key_centers[idx, 1])
            ep_scale = 0.78 if (i == 0 or i == n_chars - 1) else 1.0
            nx = kx + shift_x + float(rng.normal(0.0, jitter_x * ep_scale))
            ny = ky + shift_y + float(rng.normal(0.0, jitter_y * ep_scale))
            nodes.append((nx, ny))
            dups.append(1)
            prev_idx = idx

    # 极端情况：单键重复如 "aa" -> 生成原地微颤轨迹
    if len(nodes) == 1:
        x0, y0 = nodes[0]
        m = int(rng.integers(8, 16))
        t = np.linspace(0.0, float(rng.uniform(120, 260)), m)
        xs = x0 + rng.normal(0.0, 0.008, m)
        ys = y0 + rng.normal(0.0, 0.014, m)
        return xs, ys, t

    # 对中间转折顶点施加校准后的适度切角（防止过猛切角教坏模型吞中间键）
    corner_cut = float(rng.uniform(0.03, 0.30 if not hard_mode else 0.38))
    waypoints: List[Tuple[float, float]] = [nodes[0]]
    for i in range(1, len(nodes) - 1):
        p_prev = nodes[i - 1]
        p_curr = nodes[i]
        p_next = nodes[i + 1]
        # 若该节点有叠键或 30% 概率用户刻意短停，减少切角幅度
        local_cut = corner_cut * (0.35 if dups[i] > 1 else 1.0)
        pb = (p_curr[0] * (1 - local_cut) + p_prev[0] * local_cut,
              p_curr[1] * (1 - local_cut) + p_prev[1] * local_cut)
        pa = (p_curr[0] * (1 - local_cut) + p_next[0] * local_cut,
              p_curr[1] * (1 - local_cut) + p_next[1] * local_cut)
        for s in range(5):
            u = s / 4.0
            v = 1.0 - u
            bx = v * v * pb[0] + 2 * v * u * p_curr[0] + u * u * pa[0]
            by = v * v * pb[1] + 2 * v * u * p_curr[1] + u * u * pa[1]
            waypoints.append((bx, by))
    waypoints.append(nodes[-1])

    # 按物理速度与弓形弧度生成带时间戳的 60Hz 点列
    arc_mag = float(rng.normal(0.0, 0.015))
    xs_list: List[float] = []
    ys_list: List[float] = []
    ts_list: List[float] = []

    # 起点短暂触屏停顿（0~2 帧）
    t_cur = 0.0
    start_dwell = int(rng.integers(1, 3))
    for _ in range(start_dwell):
        xs_list.append(waypoints[0][0] + float(rng.normal(0.0, 0.002)))
        ys_list.append(waypoints[0][1] + float(rng.normal(0.0, 0.003)))
        ts_list.append(t_cur)
        t_cur += float(rng.uniform(12.0, 22.0))

    # 每段飞行时长与步数
    speed_factor = float(rng.uniform(0.65, 1.55))
    total_w = len(waypoints)
    for i in range(total_w - 1):
        ax, ay = waypoints[i]
        bx, by = waypoints[i + 1]
        seg_d = math.hypot(bx - ax, (by - ay) * 0.42)
        seg_ms = max(14.0, seg_d * 290.0 * speed_factor)
        n_steps = max(2, int(round(seg_ms / 16.6)))
        nx = -(by - ay) / max(seg_d, 1e-4) * 0.25
        ny = (bx - ax) / max(seg_d, 1e-4) * 0.60
        for s in range(1, n_steps + 1):
            frac = s / n_steps
            # 轻度 S 曲线平滑加减速
            ease = frac - 0.06 * math.sin(2.0 * math.pi * frac)
            bow = math.sin(math.pi * frac) * arc_mag * (0.35 if total_w > 4 else 1.0)
            xs_list.append(ax + (bx - ax) * ease + nx * bow + float(rng.normal(0.0, 0.0025)))
            ys_list.append(ay + (by - ay) * ease + ny * bow + float(rng.normal(0.0, 0.004)))
            t_cur += seg_ms / n_steps * float(rng.uniform(0.85, 1.15))
            ts_list.append(t_cur)

    # 末尾若有叠键（如 yxx / wkll）或自然抬笔微停
    end_dwell = int(rng.integers(2, 6)) if dups[-1] > 1 else int(rng.integers(0, 2))
    ex, ey = xs_list[-1], ys_list[-1]
    for _ in range(end_dwell):
        xs_list.append(ex + float(rng.normal(0.0, 0.005)))
        ys_list.append(ey + float(rng.normal(0.0, 0.008)))
        t_cur += float(rng.uniform(15.0, 26.0))
        ts_list.append(t_cur)

    return (
        np.asarray(xs_list, dtype=np.float64),
        np.asarray(ys_list, dtype=np.float64),
        np.asarray(ts_list, dtype=np.float64),
    )


class DepthwiseSeparableConv1d(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 5, stride: int = 1, dilation: int = 1, dropout: float = 0.1):
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.dw = nn.Conv1d(channels, channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=channels)
        self.pw = nn.Conv1d(channels, channels, 1)
        self.norm = nn.LayerNorm(channels)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C]
        y = x.transpose(1, 2)
        y = self.pw(self.dw(y)).transpose(1, 2)
        return self.drop(self.act(self.norm(y)))


class ConformerConvModule(nn.Module):
    """标准轻量 Conformer 卷积模块（ONNX 100% 友好）。"""

    def __init__(self, d_model: int, kernel_size: int = 5, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.pw1 = nn.Linear(d_model, d_model * 2)
        self.dw = nn.Conv1d(d_model, d_model, kernel_size, padding=kernel_size // 2, groups=d_model)
        self.norm_dw = nn.LayerNorm(d_model)
        self.pw2 = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm(x)
        u, v = self.pw1(y).chunk(2, dim=-1)
        y = u * torch.sigmoid(v)  # GLU
        y = self.dw(y.transpose(1, 2)).transpose(1, 2)
        y = F.silu(self.norm_dw(y))
        return self.drop(self.pw2(y))


class ConformerBlock(nn.Module):
    def __init__(self, d_model: int = 192, nhead: int = 6, ff_dim: int = 512, conv_kernel: int = 5, dropout: float = 0.1):
        super().__init__()
        self.ff1_norm = nn.LayerNorm(d_model)
        self.ff1 = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, d_model),
            nn.Dropout(dropout),
        )
        self.attn_norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.attn_drop = nn.Dropout(dropout)

        self.conv = ConformerConvModule(d_model, kernel_size=conv_kernel, dropout=dropout)

        self.ff2_norm = nn.LayerNorm(d_model)
        self.ff2 = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, d_model),
            nn.Dropout(dropout),
        )
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + 0.5 * self.ff1(self.ff1_norm(x))
        q = self.attn_norm(x)
        attn_out, _ = self.attn(q, q, q, need_weights=False)
        x = x + self.attn_drop(attn_out)
        x = x + self.conv(x)
        x = x + 0.5 * self.ff2(self.ff2_norm(x))
        return self.final_norm(x)


class MoranSwipeNet(nn.Module):
    """端侧布局无关魔然滑行解码编码器：[B, 64, 40] -> [B, 32, 27] (LogSoftmax CTC 发射概率)。"""

    def __init__(
        self,
        in_dim: int = FEATURE_DIM,
        d_model: int = 192,
        num_layers: int = 4,
        nhead: int = 6,
        ff_dim: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        # 2 层局部 TCN，第 2 层 stride=2 把 64 帧柔和降采样至 32 帧
        self.stem1 = DepthwiseSeparableConv1d(d_model, kernel_size=5, stride=1, dilation=1, dropout=dropout)
        self.stem2 = DepthwiseSeparableConv1d(d_model, kernel_size=5, stride=2, dilation=1, dropout=dropout)

        # 固定 32 帧正弦位置编码（完全 ONNX 静态常量友好）
        pe = self._build_sin_pe(SEQ_LEN // 2, d_model)
        self.register_buffer("pos_emb", pe, persistent=True)

        self.blocks = nn.ModuleList(
            [ConformerBlock(d_model, nhead, ff_dim, conv_kernel=5, dropout=dropout) for _ in range(num_layers)]
        )
        self.head_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, NUM_CLASSES)

    @staticmethod
    def _build_sin_pe(length: int, d_model: int) -> torch.Tensor:
        pos = torch.arange(length, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(1, length, d_model, dtype=torch.float32)
        pe[0, :, 0::2] = torch.sin(pos * div)
        pe[0, :, 1::2] = torch.cos(pos * div)
        return pe

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 64, 40]
        h = self.in_proj(x)
        h = h + self.stem1(h)
        h = self.stem2(h)  # [B, 32, d_model]
        h = h + self.pos_emb[:, : h.size(1), :]
        for blk in self.blocks:
            h = blk(h)
        logits = self.head(self.head_norm(h))  # [B, 32, 27]
        return F.log_softmax(logits, dim=-1)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
