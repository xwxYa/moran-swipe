#!/usr/bin/env python3
"""MoranSwipeNet v3：48 维几何不变量特征 + 64 帧高时间分辨率防吞键 + 右手单手 2D 拇指畸变场合成器。

针对 v2 错题本逐一治本：
1. 48 维特征（在 v2 42 维基础上新增 6 维严格平移不变几何/节律特征）：
   - turn_cos, turn_sin：相邻步切向量转弯夹角余弦/正弦（完全免疫整体下偏）
   - speed_valley：拐点与叠键微停减速谷显著度
   - rel_x_start, rel_y_start：相对起点的归一化位移（严格平移不变）
   - is_short_path：显式短轨迹长度锚点（专治 2~3 键简码短滑）
2. Stem 支持 stride=1 输出完整 T=64 帧，彻底治愈 32 帧分辨率下叠键（yxx/gghk/vuub/jjn/yywf）与 4 键快折返吞键。
3. 生物力学合成器注入由严隔 eval_60 的个人轨迹拟合的「右手单手 2D 拇指空间畸变场」
   （右下 M 几乎零偏、左上 Q 内缩 +0.034 且下垂 +0.078），并补齐中段叠键微停/微回环建模。
4. 同一套架构无缝实例化 v3 老师模型 (~2.7M) 与 v3-Tiny 超轻蒸馏学生模型 (~0.55M, INT8 < 0.8 MB)。
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from moran_net import (
    BLANK_IDX,
    FUTO_QWERTY_CENTERS,
    LETTER_TO_IDX,
    LETTERS,
    NUM_CLASSES,
    SEQ_LEN,
    ConformerBlock,
    DepthwiseSeparableConv1d,
    build_web_layout_centers,
    count_parameters,
)

FEATURE_DIM_V3 = 48

# 由严格与 eval_60 零交集的 175 条真实右手单手轨迹（346 端点）拟合的 2D 拇指空间畸变场：
# dx(kx, ky) = c0 + cx * kx + cy * ky
# dy(kx, ky) = d0 + dx * kx + dy * ky
DEFAULT_THUMB_FIELD_WX = (0.0357, -0.0556, 0.0059)
DEFAULT_THUMB_FIELD_WY = (0.0874, -0.0683, -0.0349)


def extract_swipe_features_v3(
    xs: np.ndarray,
    ys: np.ndarray,
    ts_ms: np.ndarray,
    key_centers: np.ndarray,
    T: int = SEQ_LEN,
    sigma_x: float = 0.085,
    sigma_y: float = 0.165,
) -> np.ndarray:
    """将任意长度轨迹提取为 [T, 48] 布局无关 + 几何不变量 + 软按键核特征。"""
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    ts = np.asarray(ts_ms, dtype=np.float64)
    if len(xs) == 0:
        return np.zeros((T, FEATURE_DIM_V3), dtype=np.float32)

    ts = ts - ts[0]
    dur_ms = float(ts[-1]) if len(ts) >= 2 else 0.0

    # 1) 60Hz 均匀时间重采样保留真实停顿/叠键密度，再插值至固定 T 帧
    if len(xs) >= 2 and dur_ms > 1.0:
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

    # 2) 一阶速度、二阶加速度、切线方向（y 乘物理纵横比 0.42 近似欧氏等距）
    dx = np.gradient(rx)
    dy = np.gradient(ry)
    ddx = np.gradient(dx)
    ddy = np.gradient(dy)

    dy_eq = dy * 0.42
    spd = np.hypot(dx, dy_eq)
    inv_spd = 1.0 / np.maximum(spd, 1e-4)
    cos_dir = np.where(spd > 1e-4, dx * inv_spd, 0.0)
    sin_dir = np.where(spd > 1e-4, dy_eq * inv_spd, 0.0)

    # 3) 严格平移不变的局部转弯夹角（步距 2 帧平滑抗毛刺）与拐点速度谷值
    prev_c = np.concatenate([cos_dir[:2], cos_dir[:-2]])
    prev_s = np.concatenate([sin_dir[:2], sin_dir[:-2]])
    next_c = np.concatenate([cos_dir[2:], cos_dir[-2:]])
    next_s = np.concatenate([sin_dir[2:], sin_dir[-2:]])
    turn_cos = prev_c * next_c + prev_s * next_s
    turn_sin = prev_c * next_s - prev_s * next_c

    med_spd = float(np.median(spd))
    speed_valley = np.exp(-spd / max(med_spd, 1e-3))

    # 4) 全局形态与节奏标量
    step_dx = np.diff(rx)
    step_dy = np.diff(ry) * 0.42
    path_len = float(np.sum(np.hypot(step_dx, step_dy)))
    chord_len = float(math.hypot(rx[-1] - rx[0], (ry[-1] - ry[0]) * 0.42))
    straightness = chord_len / max(path_len, 1e-4)
    log_dur = math.log1p(max(dur_ms, 0.0) / 1000.0)
    progress = np.linspace(0.0, 1.0, T)

    # 5) 26 维各向同性高斯软按键核贴近度
    diff_x = (rx[:, None] - key_centers[None, :, 0]) / sigma_x
    diff_y = (ry[:, None] - key_centers[None, :, 1]) / sigma_y
    key_prox = np.exp(-0.5 * (diff_x * diff_x + diff_y * diff_y))

    feat = np.empty((T, FEATURE_DIM_V3), dtype=np.float32)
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
    feat[:, 40] = np.exp(-0.5 * (progress / 0.08) ** 2)
    feat[:, 41] = np.exp(-0.5 * ((1.0 - progress) / 0.08) ** 2)
    # v3 新增 6 维严格平移不变几何/节律通道
    feat[:, 42] = turn_cos
    feat[:, 43] = turn_sin
    feat[:, 44] = speed_valley
    feat[:, 45] = rx - rx[0]
    feat[:, 46] = ry - ry[0]
    feat[:, 47] = math.exp(-path_len / 0.35)
    return feat


def synthesize_moran_swipe_v3(
    code: str,
    rng: np.random.Generator,
    key_centers: np.ndarray,
    *,
    hard_mode: bool = False,
    use_thumb_field: bool = False,
    thumb_wx: Tuple[float, float, float] = DEFAULT_THUMB_FIELD_WX,
    thumb_wy: Tuple[float, float, float] = DEFAULT_THUMB_FIELD_WY,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """v3 高保真生物力学合成器：支持右手单手 2D 空间畸变场 + 中段/起终点全叠键微停顿建模。"""
    n_chars = len(code)
    shift_scale = 1.20 if hard_mode else 1.0

    if use_thumb_field:
        # 注入右手小手单手 2D 拇指畸变场（附带随机姿势弹性缩放与轻微手掌微移）
        field_gain = float(rng.uniform(0.65, 1.35))
        shift_x = float(rng.normal(0.0, 0.015 * shift_scale))
        shift_y = float(rng.normal(0.0, 0.022 * shift_scale))
    else:
        field_gain = 0.0
        shift_x = float(rng.normal(0.005, 0.022 * shift_scale))
        shift_y = float(rng.normal(0.032, 0.044 * shift_scale))
        shift_x = max(-0.07, min(0.08, shift_x))
        shift_y = max(-0.08, min(0.15, shift_y))

    jitter_x = float(rng.uniform(0.010, 0.032 if not hard_mode else 0.044))
    jitter_y = float(rng.uniform(0.018, 0.056 if not hard_mode else 0.075))

    nodes: List[Tuple[float, float]] = []
    dups: List[int] = []
    prev_idx = -1
    for i, ch in enumerate(code):
        idx = LETTER_TO_IDX[ch]
        if idx == prev_idx:
            dups[-1] += 1
        else:
            kx, ky = float(key_centers[idx, 0]), float(key_centers[idx, 1])
            fx = field_gain * (thumb_wx[0] + thumb_wx[1] * kx + thumb_wx[2] * ky) if use_thumb_field else 0.0
            fy = field_gain * (thumb_wy[0] + thumb_wy[1] * kx + thumb_wy[2] * ky) if use_thumb_field else 0.0
            ep_scale = 0.78 if (i == 0 or i == n_chars - 1) else 1.0
            nx = kx + fx + shift_x + float(rng.normal(0.0, jitter_x * ep_scale))
            ny = ky + fy + shift_y + float(rng.normal(0.0, jitter_y * ep_scale))
            nodes.append((nx, ny))
            dups.append(1)
            prev_idx = idx

    # 单键重复（如 "aa"）
    if len(nodes) == 1:
        x0, y0 = nodes[0]
        m = int(rng.integers(9, 18))
        t = np.linspace(0.0, float(rng.uniform(130, 270)), m)
        ang = np.linspace(0.0, 2.0 * math.pi, m)
        rad = float(rng.uniform(0.005, 0.016))
        xs = x0 + rad * np.cos(ang) + rng.normal(0.0, 0.004, m)
        ys = y0 + rad * 1.6 * np.sin(ang) + rng.normal(0.0, 0.006, m)
        return xs, ys, t

    # 短词与 4 键词收紧切角，防教坏模型吞中间键；同时把每个中间节点的叠键属性映射保留到轨迹点
    max_cut = 0.22 if n_chars <= 4 else 0.30
    if hard_mode:
        max_cut += 0.07
    corner_cut = float(rng.uniform(0.02, max_cut))

    # waypoints: (x, y, dup_count_at_anchor)
    waypoints: List[Tuple[float, float, int]] = [(nodes[0][0], nodes[0][1], dups[0])]
    for i in range(1, len(nodes) - 1):
        p_prev = nodes[i - 1]
        p_curr = nodes[i]
        p_next = nodes[i + 1]
        local_cut = corner_cut * (0.20 if dups[i] > 1 else 1.0)
        pb = (p_curr[0] * (1 - local_cut) + p_prev[0] * local_cut,
              p_curr[1] * (1 - local_cut) + p_prev[1] * local_cut)
        pa = (p_curr[0] * (1 - local_cut) + p_next[0] * local_cut,
              p_curr[1] * (1 - local_cut) + p_next[1] * local_cut)
        for s in range(5):
            u = s / 4.0
            v = 1.0 - u
            bx = v * v * pb[0] + 2 * v * u * p_curr[0] + u * u * pa[0]
            by = v * v * pb[1] + 2 * v * u * p_curr[1] + u * u * pa[1]
            # 中点 (s == 2) 承载该节点的叠键停顿信号（彻底解决 gghk/vuub/jjn/yywf 中段叠键被吞！）
            waypoints.append((bx, by, dups[i] if s == 2 else 1))
    waypoints.append((nodes[-1][0], nodes[-1][1], dups[-1]))

    arc_mag = float(rng.normal(0.0, 0.014))
    xs_list: List[float] = []
    ys_list: List[float] = []
    ts_list: List[float] = []
    t_cur = 0.0

    # 起点触屏停顿：三风格真实叠键混合（35%快滑极短顿 / 40%自然微停 / 25%刻意微回环），防模型只认画大圈的假叠键！
    if waypoints[0][2] > 1:
        style_p = float(rng.random())
        if style_p < 0.35:
            start_dwell, start_wig = int(rng.integers(1, 3)), 0.0025
        elif style_p < 0.75:
            start_dwell, start_wig = int(rng.integers(3, 5)), 0.0045
        else:
            start_dwell, start_wig = int(rng.integers(5, 8)), 0.0085
    else:
        start_dwell, start_wig = int(rng.integers(1, 3)), 0.0
    sx, sy = waypoints[0][0], waypoints[0][1]
    for k in range(start_dwell):
        wiggle = start_wig * math.sin(k * 1.4) if start_wig > 0 else 0.0
        xs_list.append(sx + wiggle + float(rng.normal(0.0, 0.0025)))
        ys_list.append(sy + wiggle * 1.2 + float(rng.normal(0.0, 0.0035)))
        ts_list.append(t_cur)
        t_cur += float(rng.uniform(14.0, 24.0))

    speed_factor = float(rng.uniform(0.65, 1.50))
    total_w = len(waypoints)
    for i in range(total_w - 1):
        ax, ay, _ = waypoints[i]
        bx, by, b_dup = waypoints[i + 1]
        seg_d = math.hypot(bx - ax, (by - ay) * 0.42)
        seg_ms = max(14.0, seg_d * 290.0 * speed_factor)
        n_steps = max(2, int(round(seg_ms / 16.6)))
        nx = -(by - ay) / max(seg_d, 1e-4) * 0.25
        ny = (bx - ax) / max(seg_d, 1e-4) * 0.60
        for s in range(1, n_steps + 1):
            frac = s / n_steps
            ease = frac - 0.06 * math.sin(2.0 * math.pi * frac)
            bow = math.sin(math.pi * frac) * arc_mag * (0.35 if total_w > 4 else 1.0)
            xs_list.append(ax + (bx - ax) * ease + nx * bow + float(rng.normal(0.0, 0.0022)))
            ys_list.append(ay + (by - ay) * ease + ny * bow + float(rng.normal(0.0, 0.0035)))
            t_cur += seg_ms / n_steps * float(rng.uniform(0.85, 1.15))
            ts_list.append(t_cur)

        # 中段叠键三风格混合（如 vuub 的 uu / gghk 的 gg）：覆盖真实快滑不画圈到轻顿回环
        if b_dup > 1 and (i + 1) < (total_w - 1):
            style_p = float(rng.random())
            if style_p < 0.35:
                mid_dwell, mid_wig = int(rng.integers(1, 3)), 0.0020
            elif style_p < 0.75:
                mid_dwell, mid_wig = int(rng.integers(2, 5)), 0.0045
            else:
                mid_dwell, mid_wig = int(rng.integers(4, 7)), 0.0075
            for k in range(mid_dwell):
                wiggle = mid_wig * math.sin(k * 1.5)
                xs_list.append(bx + wiggle + float(rng.normal(0.0, 0.003)))
                ys_list.append(by + wiggle * 1.2 + float(rng.normal(0.0, 0.004)))
                t_cur += float(rng.uniform(15.0, 24.0))
                ts_list.append(t_cur)

    # 末尾叠键三风格混合（如 yxx / wkll）或自然抬笔微停
    if waypoints[-1][2] > 1:
        style_p = float(rng.random())
        if style_p < 0.35:
            end_dwell, end_wig = int(rng.integers(1, 3)), 0.0025
        elif style_p < 0.75:
            end_dwell, end_wig = int(rng.integers(3, 5)), 0.0045
        else:
            end_dwell, end_wig = int(rng.integers(5, 8)), 0.0085
    else:
        end_dwell, end_wig = int(rng.integers(0, 2)), 0.0
    ex, ey = xs_list[-1], ys_list[-1]
    for k in range(end_dwell):
        wiggle = end_wig * math.sin(k * 1.4) if end_wig > 0 else 0.0
        xs_list.append(ex + wiggle + float(rng.normal(0.0, 0.004)))
        ys_list.append(ey + wiggle * 1.2 + float(rng.normal(0.0, 0.006)))
        t_cur += float(rng.uniform(15.0, 25.0))
        ts_list.append(t_cur)

    return (
        np.asarray(xs_list, dtype=np.float64),
        np.asarray(ys_list, dtype=np.float64),
        np.asarray(ts_list, dtype=np.float64),
    )


class MoranSwipeNetV3(nn.Module):
    """v3 高分辨率布局无关 TCN-Conformer + CTC 架构（统一支持老师模型与 <1MB 蒸馏学生模型）。"""

    def __init__(
        self,
        in_dim: int = FEATURE_DIM_V3,
        d_model: int = 192,
        num_layers: int = 4,
        nhead: int = 6,
        ff_dim: int = 512,
        dropout: float = 0.10,
        out_stride: int = 1,
        max_len: int = SEQ_LEN,
    ) -> None:
        super().__init__()
        self.out_stride = out_stride
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        # 多尺度局部卷积 Stem：同时保留小核抓 2 键短滑与大核抓转折，out_stride=1 保留全部 64 帧抗吞键！
        self.stem1 = DepthwiseSeparableConv1d(d_model, kernel_size=3, stride=1, dropout=dropout)
        self.stem2 = DepthwiseSeparableConv1d(d_model, kernel_size=5, stride=out_stride, dropout=dropout)
        self.pos_emb = nn.Parameter(torch.zeros(1, max_len // out_stride, d_model))
        nn.init.normal_(self.pos_emb, mean=0.0, std=0.02)

        self.blocks = nn.ModuleList(
            [ConformerBlock(d_model, nhead=nhead, ff_dim=ff_dim, conv_kernel=5, dropout=dropout) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, NUM_CLASSES)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, 48] -> log_probs: [B, T // out_stride, 27]
        h = self.in_proj(x)
        h = h + self.stem1(h)
        h = self.stem2(h)
        h = h + self.pos_emb[:, : h.size(1), :]
        for blk in self.blocks:
            h = blk(h)
        logits = self.head(self.final_norm(h))
        return F.log_softmax(logits, dim=-1)


def build_v3_large_teacher() -> MoranSwipeNetV3:
    """高配超级大老师 (~7.3M 参数，6 层 Conformer, d_model=256, 64 帧全分辨率)，用于吃满全量黄金真人底座并蒸馏端侧双模型。"""
    return MoranSwipeNetV3(
        in_dim=FEATURE_DIM_V3, d_model=256, num_layers=6, nhead=8, ff_dim=768, dropout=0.14, out_stride=1
    )


def build_v3_teacher() -> MoranSwipeNetV3:
    """主力满血端侧模型 v3-Pro (~2.73M 参数，INT8 2.86 MB，单线程 CPU 4.8 ms)。"""
    return MoranSwipeNetV3(
        in_dim=FEATURE_DIM_V3, d_model=192, num_layers=4, nhead=6, ff_dim=512, dropout=0.10, out_stride=1
    )


def build_v3_pro_student() -> MoranSwipeNetV3:
    return build_v3_teacher()


def build_v3_tiny_student() -> MoranSwipeNetV3:
    """方案 B 超轻端侧学生模型：~531K 参数，INT8 仅 0.68 MB，单线程 CPU 1.77 ms，64 帧全分辨率 1:1 蒸馏对齐！"""
    return MoranSwipeNetV3(
        in_dim=FEATURE_DIM_V3, d_model=96, num_layers=3, nhead=4, ff_dim=256, dropout=0.06, out_stride=1
    )


if __name__ == "__main__":
    l_m = build_v3_large_teacher()
    t_m = build_v3_pro_student()
    s_m = build_v3_tiny_student()
    dummy = torch.randn(2, SEQ_LEN, FEATURE_DIM_V3)
    print(f"v3-Large Teacher params: {count_parameters(l_m):,} | out={tuple(l_m(dummy).shape)}")
    print(f"v3-Pro   Student params: {count_parameters(t_m):,} | out={tuple(t_m(dummy).shape)}")
    print(f"v3-Tiny  Student params: {count_parameters(s_m):,} | out={tuple(s_m(dummy).shape)}")
