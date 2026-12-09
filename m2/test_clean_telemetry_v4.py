#!/usr/bin/env python3
"""M4-B 五道门神清洗核心数学与防泄露切分单元测试。"""

from __future__ import annotations

import math
import pathlib
import sys
import unittest

import numpy as np

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "m2"))

from clean_telemetry_v4 import (
    clean_taps_gate5,
    ctc_forced_log_prob,
    endpoint_errors,
    fit_thumb_field_from_samples,
    path_length_ratio,
)
from moran_net import BLANK_IDX, FUTO_QWERTY_CENTERS, LETTER_TO_IDX


class TestCleanTelemetryV4(unittest.TestCase):
    def test_ctc_forced_log_prob_exact_bruteforce(self) -> None:
        rng = np.random.default_rng(42)
        T = 6
        logits = rng.normal(0.0, 1.0, size=(T, 27))
        log_probs = logits - np.log(np.sum(np.exp(logits), axis=-1, keepdims=True))

        # 含相邻同字符（aa）与普通双字符（ab），对照穷举所有路径总概率
        for target in ([0, 1], [0, 0], [0, 0, 1]):
            dp_lp = ctc_forced_log_prob(log_probs, target, blank_idx=BLANK_IDX)
            allowed = set(target) | {BLANK_IDX}
            allowed_list = sorted(allowed)

            paths_lp = []

            def dfs(t: int, seq: list[int], acc: float) -> None:
                if t == T:
                    collapsed = []
                    prev = -1
                    for c in seq:
                        if c != prev and c != BLANK_IDX:
                            collapsed.append(c)
                        prev = c
                    if collapsed == target:
                        paths_lp.append(acc)
                    return
                for c in allowed_list:
                    seq.append(c)
                    dfs(t + 1, seq, acc + float(log_probs[t, c]))
                    seq.pop()

            dfs(0, [], 0.0)
            m = max(paths_lp)
            brute_lp = m + math.log(sum(math.exp(x - m) for x in paths_lp))
            self.assertAlmostEqual(dp_lp, brute_lp, places=6)

    def test_fit_thumb_field_recovers_linear_plane(self) -> None:
        true_wx = (0.03, -0.05, 0.01)
        true_wy = (0.08, -0.06, -0.02)
        kc = FUTO_QWERTY_CENTERS.tolist()
        samples = []
        letters = "abcdefghijklmnopqrstuvwxyz"
        for i in range(26):
            for j in range(26):
                if i == j or (i + j) % 5 != 0:
                    continue
                c0 = kc[i]
                c1 = kc[j]
                p0 = [
                    c0[0] + true_wx[0] + true_wx[1] * c0[0] + true_wx[2] * c0[1],
                    c0[1] + true_wy[0] + true_wy[1] * c0[0] + true_wy[2] * c0[1],
                    0.0,
                ]
                p1 = [
                    c1[0] + true_wx[0] + true_wx[1] * c1[0] + true_wx[2] * c1[1],
                    c1[1] + true_wy[0] + true_wy[1] * c1[0] + true_wy[2] * c1[1],
                    200.0,
                ]
                samples.append({"code": letters[i] + letters[j], "points": [p0, p1], "key_centers": kc})

        wx, wy, n_ep = fit_thumb_field_from_samples(samples)
        self.assertGreater(n_ep, 100)
        for a, b in zip(wx, true_wx):
            self.assertAlmostEqual(a, b, places=5)
        for a, b in zip(wy, true_wy):
            self.assertAlmostEqual(a, b, places=5)
        d0, d1 = endpoint_errors(samples[0]["code"], samples[0]["points"], kc, wx, wy)
        self.assertAlmostEqual(d0, 0.0, places=5)
        self.assertAlmostEqual(d1, 0.0, places=5)

    def test_path_length_ratio_detects_mismatched_target(self) -> None:
        kc = FUTO_QWERTY_CENTERS.tolist()
        q = kc[LETTER_TO_IDX["q"]]
        p = kc[LETTER_TO_IDX["p"]]
        w = kc[LETTER_TO_IDX["w"]]
        # q -> w 短轨迹
        short_pts = [[q[0], q[1], 0], [w[0], w[1], 100]]
        self.assertAlmostEqual(path_length_ratio("qw", short_pts, kc), 1.0, places=3)
        # 张冠李戴成跨越全键盘的 qp，弧长比显著偏小 (< 0.45)
        self.assertLess(path_length_ratio("qp", short_pts, kc), 0.30)

    def test_gate5_taps_drops_3sigma_outlier(self) -> None:
        lay = {"mode": "Right", "wp": 77}
        rows = []
        for i in range(40):
            rows.append(
                {
                    "type": "tap",
                    "ts": 1000 + i * 100,
                    "ch": "a",
                    "x": 0.1 + 0.002 * (i % 3 - 1),
                    "y": 0.5 + 0.02,
                    "dx": 0.002 * (i % 3 - 1),
                    "dy": 0.02,
                    "layout": lay,
                }
            )
        # 注入一条合法范围边界内但远超 3σ 的离群误触
        rows.append({"type": "tap", "ts": 9999, "ch": "a", "x": 0.28, "y": 0.78, "dx": 0.18, "dy": 0.28, "layout": lay})
        # 注入一条非法超界点
        rows.append({"type": "tap", "ts": 10000, "ch": "a", "x": 0.9, "y": 0.9, "dx": 0.45, "dy": 0.50, "layout": lay})

        clean, audit = clean_taps_gate5(rows)
        self.assertEqual(len(clean), 40)
        self.assertEqual(audit["dropped_3sigma"], 1)
        self.assertEqual(audit["dropped_invalid"], 1)


if __name__ == "__main__":
    unittest.main()
