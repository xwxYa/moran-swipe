/*
 * SPDX-License-Identifier: LGPL-2.1-or-later
 * MoranSwipe M3 — 48 维平移不变几何 + 26 键高斯软核特征提取器
 * 严格 1:1 对齐 m2/moran_v3.py:extract_swipe_features_v3
 */
package org.fcitx.fcitx5.android.input.moran

import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.ln1p
import kotlin.math.max
import kotlin.math.min

object MoranSwipeFeatures {
    const val SEQ_LEN = 64
    const val FEATURE_DIM = 48
    const val NUM_LETTERS = 26
    const val SIGMA_X = 0.085
    const val SIGMA_Y = 0.165

    /**
     * 将任意长度归一化轨迹 (xs, ys in [0, 1], tsMs) 与当前键盘 26 键中心坐标 (length 52: [x0, y0, ..., x25, y25])
     * 提取为行主序 FloatArray[SEQ_LEN * FEATURE_DIM]，直接喂入 ONNX 张量 [1, 64, 48]。
     */
    fun extract(
        xsIn: DoubleArray,
        ysIn: DoubleArray,
        tsMsIn: DoubleArray,
        keyCenters: DoubleArray,
        seqLen: Int = SEQ_LEN,
        sigmaX: Double = SIGMA_X,
        sigmaY: Double = SIGMA_Y
    ): FloatArray {
        val feat = FloatArray(seqLen * FEATURE_DIM)
        val n0 = xsIn.size
        if (n0 == 0 || ysIn.size != n0 || tsMsIn.size != n0 || keyCenters.size < NUM_LETTERS * 2) {
            return feat
        }

        val t0 = tsMsIn[0]
        val ts = DoubleArray(n0) { i -> tsMsIn[i] - t0 }
        var durMs = if (n0 >= 2) ts[n0 - 1] else 0.0

        var xs = xsIn
        var ys = ysIn

        // 1) 60Hz 均匀时间重采样保留真实停顿/叠键密度，再插值至固定 seqLen 帧
        if (n0 >= 2 && durMs > 1.0) {
            var nonMono = false
            for (i in 1 until n0) {
                if (ts[i] <= ts[i - 1]) {
                    nonMono = true
                    break
                }
            }
            if (nonMono) {
                for (i in 1 until n0) {
                    if (ts[i] <= ts[i - 1]) {
                        ts[i] = ts[i - 1] + 0.5
                    }
                }
                durMs = ts[n0 - 1]
            }
            val n60 = max(2, min(256, Math.rint(durMs / (1000.0 / 60.0)).toInt() + 1))
            val tt = linspace(0.0, durMs, n60)
            xs = interp(tt, ts, xs)
            ys = interp(tt, ts, ys)
        }

        val nCur = xs.size
        val idx = linspace(0.0, max(0, nCur - 1).toDouble(), seqLen)
        val base = DoubleArray(nCur) { it.toDouble() }
        val rx = interp(idx, base, xs)
        val ry = interp(idx, base, ys)

        // 2) 一阶速度、二阶加速度、切线方向（y 乘物理纵横比 0.42 近似欧氏等距）
        val dx = gradient1d(rx)
        val dy = gradient1d(ry)
        val ddx = gradient1d(dx)
        val ddy = gradient1d(dy)

        val spd = DoubleArray(seqLen)
        val cosDir = DoubleArray(seqLen)
        val sinDir = DoubleArray(seqLen)
        for (i in 0 until seqLen) {
            val dyeq = dy[i] * 0.42
            val s = hypot(dx[i], dyeq)
            spd[i] = s
            if (s > 1e-4) {
                val inv = 1.0 / s
                cosDir[i] = dx[i] * inv
                sinDir[i] = dyeq * inv
            } else {
                cosDir[i] = 0.0
                sinDir[i] = 0.0
            }
        }

        // 3) 严格平移不变局部转弯夹角（步距 2 帧平滑）与拐点速度谷值
        val turnCos = DoubleArray(seqLen)
        val turnSin = DoubleArray(seqLen)
        for (i in 0 until seqLen) {
            val pi = if (i < 2) i else i - 2
            val ni = if (i + 2 < seqLen) i + 2 else seqLen - 2 + (i - (seqLen - 2))
            // 与 Python np.concatenate([c[:2], c[:-2]]) / np.concatenate([c[2:], c[-2:]]) 逐位一致
            val pc = cosDir[pi]
            val ps = sinDir[pi]
            val nc = cosDir[ni]
            val ns = sinDir[ni]
            turnCos[i] = pc * nc + ps * ns
            turnSin[i] = pc * ns - ps * nc
        }

        val medSpd = median(spd)
        val medDenom = max(medSpd, 1e-3)

        // 4) 全局形态与节奏标量
        var pathLen = 0.0
        for (i in 1 until seqLen) {
            pathLen += hypot(rx[i] - rx[i - 1], (ry[i] - ry[i - 1]) * 0.42)
        }
        val chordLen = hypot(rx[seqLen - 1] - rx[0], (ry[seqLen - 1] - ry[0]) * 0.42)
        val straightness = chordLen / max(pathLen, 1e-4)
        val logDur = ln1p(max(durMs, 0.0) / 1000.0)
        val pathClip = min(pathLen, 5.0).toFloat()
        val chordClip = min(chordLen, 2.0).toFloat()
        val straightClip = min(straightness, 1.2).toFloat()
        val logDurF = logDur.toFloat()
        val shortAnchorF = exp(-pathLen / 0.35).toFloat()
        val rx0 = rx[0]
        val ry0 = ry[0]
        val invSigX = 1.0 / sigmaX
        val invSigY = 1.0 / sigmaY

        // 5) 填充 [seqLen, 48] 特征张量
        val denomProg = if (seqLen > 1) (seqLen - 1).toDouble() else 1.0
        for (t in 0 until seqLen) {
            val baseOff = t * FEATURE_DIM
            val prog = t.toDouble() / denomProg
            val rxt = rx[t]
            val ryt = ry[t]

            feat[baseOff + 0] = rxt.toFloat()
            feat[baseOff + 1] = ryt.toFloat()
            feat[baseOff + 2] = (dx[t] * 15.0).toFloat()
            feat[baseOff + 3] = (dy[t] * 15.0).toFloat()
            feat[baseOff + 4] = (spd[t] * 15.0).toFloat()
            feat[baseOff + 5] = (ddx[t] * 40.0).toFloat()
            feat[baseOff + 6] = (ddy[t] * 40.0).toFloat()
            feat[baseOff + 7] = cosDir[t].toFloat()
            feat[baseOff + 8] = sinDir[t].toFloat()
            feat[baseOff + 9] = prog.toFloat()
            feat[baseOff + 10] = logDurF
            feat[baseOff + 11] = pathClip
            feat[baseOff + 12] = chordClip
            feat[baseOff + 13] = straightClip

            for (k in 0 until NUM_LETTERS) {
                val kx = keyCenters[k * 2]
                val ky = keyCenters[k * 2 + 1]
                val ux = (rxt - kx) * invSigX
                val uy = (ryt - ky) * invSigY
                feat[baseOff + 14 + k] = exp(-0.5 * (ux * ux + uy * uy)).toFloat()
            }

            val pStart = prog / 0.08
            val pEnd = (1.0 - prog) / 0.08
            feat[baseOff + 40] = exp(-0.5 * pStart * pStart).toFloat()
            feat[baseOff + 41] = exp(-0.5 * pEnd * pEnd).toFloat()
            feat[baseOff + 42] = turnCos[t].toFloat()
            feat[baseOff + 43] = turnSin[t].toFloat()
            feat[baseOff + 44] = exp(-spd[t] / medDenom).toFloat()
            feat[baseOff + 45] = (rxt - rx0).toFloat()
            feat[baseOff + 46] = (ryt - ry0).toFloat()
            feat[baseOff + 47] = shortAnchorF
        }

        return feat
    }

    private fun linspace(start: Double, end: Double, num: Int): DoubleArray {
        if (num <= 1) return doubleArrayOf(start)
        val out = DoubleArray(num)
        val step = (end - start) / (num - 1).toDouble()
        for (i in 0 until num - 1) {
            out[i] = start + i * step
        }
        out[num - 1] = end
        return out
    }

    private fun interp(x: DoubleArray, xp: DoubleArray, fp: DoubleArray): DoubleArray {
        val m = xp.size
        val out = DoubleArray(x.size)
        if (m == 0) return out
        if (m == 1) {
            out.fill(fp[0])
            return out
        }
        var j = 0
        for (i in x.indices) {
            val xi = x[i]
            when {
                xi <= xp[0] -> out[i] = fp[0]
                xi >= xp[m - 1] -> out[i] = fp[m - 1]
                else -> {
                    while (j + 1 < m && xp[j + 1] < xi) {
                        j++
                    }
                    val x0 = xp[j]
                    val x1 = xp[j + 1]
                    val span = x1 - x0
                    out[i] = if (span <= 0.0) {
                        fp[j + 1]
                    } else {
                        val t = (xi - x0) / span
                        fp[j] + t * (fp[j + 1] - fp[j])
                    }
                }
            }
        }
        return out
    }

    private fun gradient1d(a: DoubleArray): DoubleArray {
        val n = a.size
        val out = DoubleArray(n)
        if (n <= 1) return out
        out[0] = a[1] - a[0]
        for (i in 1 until n - 1) {
            out[i] = 0.5 * (a[i + 1] - a[i - 1])
        }
        out[n - 1] = a[n - 1] - a[n - 2]
        return out
    }

    private fun median(a: DoubleArray): Double {
        if (a.isEmpty()) return 0.0
        val copy = a.copyOf()
        copy.sort()
        val n = copy.size
        return if ((n and 1) == 1) {
            copy[n ushr 1]
        } else {
            0.5 * (copy[(n ushr 1) - 1] + copy[n ushr 1])
        }
    }
}
