/*
 * SPDX-License-Identifier: LGPL-2.1-or-later
 * MoranSwipe M4 — 纯本地日常滑行与单点触控采样器（默认关闭、密码框静音、后台异步写盘）
 *
 * 设计契约：
 *   1. 仅记录未加拇指偏置的原始归一化屏幕坐标、键盘布局参数与魔然字母编码，绝不联网。
 *   2. 遇到任何密码输入框立即丢弃挂起缓存并全面静音，不写入半个字节。
 *   3. 自动捕获四类高价值训练样本：
 *      - accepted / accepted_next_swipe / accepted_with_aux：滑行被隐式接受（正样本）；
 *      - alt_selected：滑完点击紫边胶囊换码（自带 100% 精准真值标签的困难样本）；
 *      - rejected_retyped / rejected_backspace：滑完秒按退格整词撤销并手敲补打真值码；
 *      - tap：普通单点字母键落点与键心偏移（供 M4-A 单点触控空间纠错定制调参）。
 *   4. 所有磁盘 I/O 均在低优先级单线程后台完成，单目录硬限 50 MB 自动按天滚动淘汰。
 */
package org.fcitx.fcitx5.android.input.moran

import android.content.Context
import android.os.Process
import android.text.InputType
import android.view.inputmethod.EditorInfo
import timber.log.Timber
import java.io.BufferedWriter
import java.io.File
import java.io.FileOutputStream
import java.io.OutputStreamWriter
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.Executors
import kotlin.math.roundToLong

data class MoranKeyboardContext(
    val screenW: Int,
    val screenH: Int,
    val density: Float,
    val alphaW: Float,
    val alphaH: Float,
    val oneHandedMode: String,
    val widthPercent: Int,
    val heightPercent: Int,
    val horizontalBias: Int,
    val bottomPaddingDp: Int
)

data class MoranSwipeTrace(
    val xs: DoubleArray,
    val ys: DoubleArray,
    val tsMs: DoubleArray,
    val keyCenters: DoubleArray,
    val layout: MoranKeyboardContext
)

data class MoranTapSample(
    val ch: Char,
    val x: Double,
    val y: Double,
    val dx: Double,
    val dy: Double,
    val layout: MoranKeyboardContext,
    val rawCh: Char = ch,
    val absorbed: Boolean = false
)

/**
 * 纯 JVM 可测的采样状态机与紧凑 JSONL 序列化核心（零 Android 依赖）。
 */
class MoranTelemetryCore(
    private val emitLine: (String) -> Unit,
    private val clockMs: () -> Long = { System.currentTimeMillis() }
) {
    companion object {
        const val SCHEMA_VERSION = 1
        private const val RETYPE_WINDOW_MS = 8_000L
        private const val TAP_REGRET_WINDOW_MS = 2_000L
        private const val MAX_RETYPE_LEN = 14
        private const val MAX_AUX_LEN = 6
    }

    private data class LastAbsorbedTap(
        val rawCh: Char,
        val finalCh: Char,
        val tsMs: Long
    )

    private data class PendingSwipe(
        val trace: MoranSwipeTrace,
        val candidates: List<MoranSwipeCandidate>,
        val top1Code: String,
        var activeCode: String,
        var switchedToAltIndex: Int = -1,
        val auxSuffix: StringBuilder = StringBuilder(),
        val createdAtMs: Long
    )

    private data class UndoneSwipe(
        val trace: MoranSwipeTrace,
        val candidates: List<MoranSwipeCandidate>,
        val rejectedCode: String,
        val undoneAtMs: Long,
        val retypeBuf: StringBuilder = StringBuilder()
    )

    @Volatile
    var enabled: Boolean = false

    @Volatile
    var passwordSuspended: Boolean = false

    private var pendingSwipe: PendingSwipe? = null
    private var undoneSwipe: UndoneSwipe? = null
    private var lastAbsorbedTap: LastAbsorbedTap? = null

    private fun isActive(): Boolean = enabled && !passwordSuspended

    @Synchronized
    fun onInputSessionStarted(isPassword: Boolean) {
        if (isPassword) {
            passwordSuspended = true
            pendingSwipe = null
            undoneSwipe = null
            lastAbsorbedTap = null
            return
        }
        val wasPwd = passwordSuspended
        passwordSuspended = false
        if (!wasPwd) {
            flushAll("session_switch")
        } else {
            pendingSwipe = null
            undoneSwipe = null
            lastAbsorbedTap = null
        }
    }

    @Synchronized
    fun onEnabledChanged(newEnabled: Boolean) {
        if (!newEnabled && enabled) {
            flushAll("disabled")
        }
        enabled = newEnabled
        if (!newEnabled) {
            pendingSwipe = null
            undoneSwipe = null
            lastAbsorbedTap = null
        }
    }

    @Synchronized
    fun discardPendingInMemory() {
        pendingSwipe = null
        undoneSwipe = null
        lastAbsorbedTap = null
    }

    @Synchronized
    fun onSwipeSubmitted(trace: MoranSwipeTrace?, candidates: List<MoranSwipeCandidate>) {
        if (!isActive() || trace == null || candidates.isEmpty()) return
        val now = clockMs()
        flushPendingSwipe(reason = "next_swipe")
        flushUndoneSwipe(reason = "next_swipe", nowMs = now)
        val top1 = candidates[0].code
        pendingSwipe = PendingSwipe(
            trace = trace,
            candidates = candidates.take(5),
            top1Code = top1,
            activeCode = top1,
            createdAtMs = now
        )
    }

    @Synchronized
    fun onAltChipSelected(newCode: String, candidateIndex: Int) {
        if (!isActive()) return
        val cur = pendingSwipe ?: return
        cur.activeCode = newCode
        cur.switchedToAltIndex = if (newCode == cur.top1Code) -1 else candidateIndex
    }

    @Synchronized
    fun onSwipeWholeUndone() {
        if (!isActive()) return
        val cur = pendingSwipe ?: return
        pendingSwipe = null
        val now = clockMs()
        flushUndoneSwipe(reason = "superseded", nowMs = now)
        undoneSwipe = UndoneSwipe(
            trace = cur.trace,
            candidates = cur.candidates,
            rejectedCode = cur.activeCode,
            undoneAtMs = now
        )
    }

    @Synchronized
    fun onManualLetterKey(ch: Char) {
        if (!isActive()) return
        val lower = ch.lowercaseChar()
        if (lower !in 'a'..'z') return
        val now = clockMs()
        val cur = pendingSwipe
        if (cur != null) {
            if (cur.auxSuffix.length < MAX_AUX_LEN) {
                cur.auxSuffix.append(lower)
            }
            return
        }
        val undone = undoneSwipe ?: return
        if (now - undone.undoneAtMs <= RETYPE_WINDOW_MS) {
            if (undone.retypeBuf.length < MAX_RETYPE_LEN) {
                undone.retypeBuf.append(lower)
            }
        } else {
            flushUndoneSwipe(reason = "timeout", nowMs = now)
        }
    }

    @Synchronized
    fun onRetypeBackspace() {
        if (!isActive()) return
        val undone = undoneSwipe ?: return
        if (undone.retypeBuf.isNotEmpty()) {
            undone.retypeBuf.deleteCharAt(undone.retypeBuf.length - 1)
        }
    }

    @Synchronized
    fun onLetterTapSample(sample: MoranTapSample) {
        if (!isActive()) return
        val now = clockMs()
        lastAbsorbedTap = if (sample.absorbed && sample.rawCh != sample.ch) {
            LastAbsorbedTap(sample.rawCh, sample.ch, now)
        } else {
            null
        }
        emitLine(serializeTapJson(sample, now))
    }

    @Synchronized
    fun onTapBackspace() {
        if (!isActive()) {
            lastAbsorbedTap = null
            return
        }
        val last = lastAbsorbedTap ?: return
        lastAbsorbedTap = null
        val delta = clockMs() - last.tsMs
        if (delta in 0L..TAP_REGRET_WINDOW_MS) {
            val sb = StringBuilder(96)
            sb.append("{\"v\":").append(SCHEMA_VERSION)
            sb.append(",\"type\":\"tap_regret\"")
            sb.append(",\"ts\":").append(clockMs())
            sb.append(",\"raw_ch\":\"").append(last.rawCh).append('"')
            sb.append(",\"final_ch\":\"").append(last.finalCh).append('"')
            sb.append(",\"delta_ms\":").append(delta)
            sb.append('}')
            emitLine(sb.toString())
        }
    }

    @Synchronized
    fun onSessionEnded(reason: String) {
        if (!isActive()) {
            pendingSwipe = null
            undoneSwipe = null
            return
        }
        flushAll(reason)
    }

    private fun flushAll(reason: String) {
        val now = clockMs()
        flushPendingSwipe(reason)
        flushUndoneSwipe(reason, now)
    }

    private fun flushPendingSwipe(reason: String) {
        val cur = pendingSwipe ?: return
        pendingSwipe = null
        val outcome = when {
            cur.switchedToAltIndex >= 0 -> "alt_selected"
            cur.auxSuffix.isNotEmpty() -> "accepted_with_aux"
            reason == "next_swipe" -> "accepted_next_swipe"
            else -> "accepted"
        }
        emitLine(
            serializeSwipeJson(
                tsMs = cur.createdAtMs,
                outcome = outcome,
                reason = reason,
                top1Code = cur.top1Code,
                labelCode = cur.activeCode,
                altIndex = cur.switchedToAltIndex,
                auxSuffix = cur.auxSuffix.toString(),
                retypedCode = null,
                trace = cur.trace,
                candidates = cur.candidates
            )
        )
    }

    private fun flushUndoneSwipe(reason: String, nowMs: Long) {
        val cur = undoneSwipe ?: return
        undoneSwipe = null
        val retyped = cur.retypeBuf.toString().takeIf { it.length in 2..12 }
        val outcome = if (retyped != null) "rejected_retyped" else "rejected_backspace"
        emitLine(
            serializeSwipeJson(
                tsMs = cur.undoneAtMs,
                outcome = outcome,
                reason = reason,
                top1Code = cur.candidates.firstOrNull()?.code ?: cur.rejectedCode,
                labelCode = retyped,
                altIndex = -1,
                auxSuffix = "",
                retypedCode = retyped,
                trace = cur.trace,
                candidates = cur.candidates,
                extraElapsedMs = (nowMs - cur.undoneAtMs).coerceAtLeast(0L)
            )
        )
    }

    private fun serializeSwipeJson(
        tsMs: Long,
        outcome: String,
        reason: String,
        top1Code: String,
        labelCode: String?,
        altIndex: Int,
        auxSuffix: String,
        retypedCode: String?,
        trace: MoranSwipeTrace,
        candidates: List<MoranSwipeCandidate>,
        extraElapsedMs: Long = -1L
    ): String {
        val sb = StringBuilder(1024)
        sb.append("{\"v\":").append(SCHEMA_VERSION)
        sb.append(",\"type\":\"swipe\"")
        sb.append(",\"ts\":").append(tsMs)
        sb.append(",\"outcome\":\"").append(outcome).append('"')
        sb.append(",\"reason\":\"").append(reason).append('"')
        sb.append(",\"top1\":\"").append(escapeJson(top1Code)).append('"')
        if (labelCode != null) {
            sb.append(",\"label_code\":\"").append(escapeJson(labelCode)).append('"')
        } else {
            sb.append(",\"label_code\":null")
        }
        if (altIndex >= 0) {
            sb.append(",\"alt_idx\":").append(altIndex)
        }
        if (auxSuffix.isNotEmpty()) {
            sb.append(",\"aux_suffix\":\"").append(escapeJson(auxSuffix)).append('"')
        }
        if (retypedCode != null) {
            sb.append(",\"retyped_code\":\"").append(escapeJson(retypedCode)).append('"')
        }
        if (extraElapsedMs >= 0L) {
            sb.append(",\"retype_ms\":").append(extraElapsedMs)
        }

        sb.append(",\"cands\":[")
        for (i in candidates.indices) {
            if (i > 0) sb.append(',')
            val c = candidates[i]
            sb.append("{\"c\":\"").append(escapeJson(c.code)).append("\",\"s\":")
            appendFixed3(sb, c.score)
            sb.append('}')
        }
        sb.append(']')

        sb.append(",\"layout\":")
        appendLayoutJson(sb, trace.layout)

        sb.append(",\"key_centers\":[")
        val kc = trace.keyCenters
        val numKeys = kc.size / 2
        for (k in 0 until numKeys) {
            if (k > 0) sb.append(',')
            sb.append('[')
            appendFixed4(sb, kc[k * 2])
            sb.append(',')
            appendFixed4(sb, kc[k * 2 + 1])
            sb.append(']')
        }
        sb.append(']')

        val n = minOf(trace.xs.size, trace.ys.size, trace.tsMs.size)
        val t0 = if (n > 0) trace.tsMs[0] else 0.0
        sb.append(",\"points\":[")
        for (i in 0 until n) {
            if (i > 0) sb.append(',')
            sb.append('[')
            appendFixed4(sb, trace.xs[i])
            sb.append(',')
            appendFixed4(sb, trace.ys[i])
            sb.append(',')
            val relT = (trace.tsMs[i] - t0).coerceAtLeast(0.0)
            sb.append(relT.roundToLong())
            sb.append(']')
        }
        sb.append("]}")
        return sb.toString()
    }

    private fun serializeTapJson(sample: MoranTapSample, tsMs: Long): String {
        val sb = StringBuilder(256)
        sb.append("{\"v\":").append(SCHEMA_VERSION)
        sb.append(",\"type\":\"tap\"")
        sb.append(",\"ts\":").append(tsMs)
        sb.append(",\"ch\":\"").append(sample.ch).append('"')
        if (sample.rawCh != sample.ch || sample.absorbed) {
            sb.append(",\"raw_ch\":\"").append(sample.rawCh).append('"')
            sb.append(",\"absorbed\":").append(sample.absorbed)
        }
        sb.append(",\"x\":"); appendFixed4(sb, sample.x)
        sb.append(",\"y\":"); appendFixed4(sb, sample.y)
        sb.append(",\"dx\":"); appendFixed4(sb, sample.dx)
        sb.append(",\"dy\":"); appendFixed4(sb, sample.dy)
        sb.append(",\"layout\":")
        appendLayoutJson(sb, sample.layout)
        sb.append('}')
        return sb.toString()
    }

    private fun appendLayoutJson(sb: StringBuilder, l: MoranKeyboardContext) {
        sb.append("{\"sw\":").append(l.screenW)
        sb.append(",\"sh\":").append(l.screenH)
        sb.append(",\"dpr\":"); appendFixed2(sb, l.density.toDouble())
        sb.append(",\"aw\":"); appendFixed1(sb, l.alphaW.toDouble())
        sb.append(",\"ah\":"); appendFixed1(sb, l.alphaH.toDouble())
        sb.append(",\"mode\":\"").append(escapeJson(l.oneHandedMode)).append('"')
        sb.append(",\"wp\":").append(l.widthPercent)
        sb.append(",\"hp\":").append(l.heightPercent)
        sb.append(",\"hb\":").append(l.horizontalBias)
        sb.append(",\"bp\":").append(l.bottomPaddingDp)
        sb.append('}')
    }

    private fun escapeJson(s: String): String {
        val out = StringBuilder(s.length)
        for (ch in s) {
            when (ch) {
                '\\' -> out.append("\\\\")
                '"' -> out.append("\\\"")
                '\n' -> out.append("\\n")
                '\r' -> out.append("\\r")
                '\t' -> out.append("\\t")
                else -> out.append(ch)
            }
        }
        return out.toString()
    }

    private fun appendFixed1(sb: StringBuilder, v: Double) = appendScaled(sb, v, 10L, 1)
    private fun appendFixed2(sb: StringBuilder, v: Double) = appendScaled(sb, v, 100L, 2)
    private fun appendFixed3(sb: StringBuilder, v: Double) = appendScaled(sb, v, 1000L, 3)
    private fun appendFixed4(sb: StringBuilder, v: Double) = appendScaled(sb, v, 10000L, 4)

    private fun appendScaled(sb: StringBuilder, v: Double, scale: Long, decimals: Int) {
        val safe = if (v.isFinite()) v else 0.0
        val scaled = (safe * scale).roundToLong()
        if (scaled < 0L) {
            sb.append('-')
        }
        val absVal = if (scaled < 0L) -scaled else scaled
        val whole = absVal / scale
        val frac = absVal % scale
        sb.append(whole).append('.')
        val fracStr = frac.toString()
        for (i in fracStr.length until decimals) {
            sb.append('0')
        }
        sb.append(fracStr)
    }
}

/**
 * Android 端单例封装：将核心状态机产出的 JSONL 行经后台单线程低优先级顺序追加到本地应用专属目录。
 */
class MoranTelemetryRecorder private constructor(private val appContext: Context) {

    companion object {
        private const val SUB_DIR = "moran-swipe/telemetry"
        private const val MAX_TOTAL_BYTES = 50L * 1024L * 1024L

        @Volatile
        private var instance: MoranTelemetryRecorder? = null

        fun getInstance(context: Context): MoranTelemetryRecorder {
            return instance ?: synchronized(this) {
                instance ?: MoranTelemetryRecorder(context.applicationContext).also { instance = it }
            }
        }

        /** 双保险判定密码输入框（除 CapabilityFlag.Password 外同步校验 EditorInfo.inputType 变体）。 */
        fun isPasswordInput(info: EditorInfo?, capPassword: Boolean): Boolean {
            if (capPassword) return true
            val t = info?.inputType ?: return false
            val cls = t and InputType.TYPE_MASK_CLASS
            val variation = t and InputType.TYPE_MASK_VARIATION
            return when (cls) {
                InputType.TYPE_CLASS_TEXT -> variation == InputType.TYPE_TEXT_VARIATION_PASSWORD ||
                    variation == InputType.TYPE_TEXT_VARIATION_WEB_PASSWORD ||
                    variation == InputType.TYPE_TEXT_VARIATION_VISIBLE_PASSWORD
                InputType.TYPE_CLASS_NUMBER -> variation == InputType.TYPE_NUMBER_VARIATION_PASSWORD
                else -> false
            }
        }
    }

    private val writerExecutor = Executors.newSingleThreadExecutor { r ->
        Thread({
            Process.setThreadPriority(Process.THREAD_PRIORITY_LOWEST)
            r.run()
        }, "moran-telemetry-io").apply { isDaemon = true }
    }

    private val dateFormat = SimpleDateFormat("yyyy-MM-dd", Locale.US)
    private var writesSincePrune = 0

    private val core = MoranTelemetryCore(emitLine = { line ->
        writerExecutor.execute { appendLineBlocking(line) }
    })

    fun setEnabled(enabled: Boolean) {
        if (core.enabled == enabled) return
        core.onEnabledChanged(enabled)
    }

    fun isActivelyRecording(): Boolean = core.enabled && !core.passwordSuspended

    fun onInputSessionStarted(info: EditorInfo?, capPassword: Boolean) {
        core.onInputSessionStarted(isPasswordInput(info, capPassword))
    }

    fun onSwipeSubmitted(trace: MoranSwipeTrace?, candidates: List<MoranSwipeCandidate>) {
        core.onSwipeSubmitted(trace, candidates)
    }

    fun onAltChipSelected(newCode: String, candidateIndex: Int) {
        core.onAltChipSelected(newCode, candidateIndex)
    }

    fun onSwipeWholeUndone() {
        core.onSwipeWholeUndone()
    }

    fun onManualLetterKey(ch: Char) {
        core.onManualLetterKey(ch)
    }

    fun onRetypeBackspace() {
        core.onRetypeBackspace()
    }

    fun onTapBackspace() {
        core.onTapBackspace()
    }

    fun onLetterTapSample(sample: MoranTapSample) {
        core.onLetterTapSample(sample)
    }

    fun onSessionEnded(reason: String) {
        core.onSessionEnded(reason)
    }

    /**
     * 清空内存挂起态并在串行写盘线程中删除全部本地 telemetry-*.jsonl 文件，返回删除文件数。
     */
    fun clearAllFilesAsync(onDone: ((deletedCount: Int) -> Unit)? = null) {
        core.discardPendingInMemory()
        writerExecutor.execute {
            var deleted = 0
            try {
                val base = appContext.getExternalFilesDir(null)
                val dir = if (base != null) File(base, SUB_DIR) else null
                if (dir != null && dir.isDirectory) {
                    val files = dir.listFiles { f -> f.isFile && f.name.endsWith(".jsonl") } ?: emptyArray()
                    for (f in files) {
                        if (f.delete()) deleted++
                    }
                }
            } catch (t: Throwable) {
                Timber.w(t, "MoranTelemetry clearAllFiles failed")
            }
            onDone?.invoke(deleted)
        }
    }

    private fun telemetryDir(): File? {
        val base = appContext.getExternalFilesDir(null) ?: return null
        val dir = File(base, SUB_DIR)
        if (!dir.exists()) {
            dir.mkdirs()
        }
        return if (dir.isDirectory) dir else null
    }

    private fun appendLineBlocking(line: String) {
        try {
            val dir = telemetryDir() ?: return
            val day = synchronized(dateFormat) { dateFormat.format(Date()) }
            val file = File(dir, "telemetry-$day.jsonl")
            BufferedWriter(OutputStreamWriter(FileOutputStream(file, true), Charsets.UTF_8)).use { bw ->
                bw.write(line)
                bw.newLine()
            }
            writesSincePrune++
            if (writesSincePrune >= 200) {
                writesSincePrune = 0
                pruneOldFilesIfNeeded(dir)
            }
        } catch (t: Throwable) {
            Timber.w(t, "MoranTelemetry write failed")
        }
    }

    private fun pruneOldFilesIfNeeded(dir: File) {
        val files = dir.listFiles { f -> f.isFile && f.name.endsWith(".jsonl") }
            ?.sortedBy { it.name }
            ?: return
        var total = files.sumOf { it.length() }
        var idx = 0
        while (total > MAX_TOTAL_BYTES && idx < files.size - 1) {
            val f = files[idx]
            val len = f.length()
            if (f.delete()) {
                total -= len
            }
            idx++
        }
    }
}
