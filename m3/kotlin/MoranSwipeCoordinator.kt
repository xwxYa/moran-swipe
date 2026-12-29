/*
 * SPDX-License-Identifier: LGPL-2.1-or-later
 * MoranSwipe M3 — 滑行备选编码状态机与 Smart Aux-First 协调器
 *
 * 核心交互契约：
 *   1. 滑行松手默认送 Top-1 编码给原生 Rime 魔然引擎；若此前存在未锁定词则先 select(0) 上屏。
 *   2. 候选栏右侧显示 Top-2/3 备选编码胶囊（中文预览），点击即刻 reset() 并喂入备选码。
 *   3. 刚滑完立即按退格：一键整词撤销刚才滑入的整组编码。
 *   4. 滑完后单点字母（Smart Aux-First 辅助码精调）：自动标记为手动编辑态、隐藏备选胶囊，
 *      按键原封不动直通原生 Rime，之后按退格恢复逐字母正常删除。
 */
package org.fcitx.fcitx5.android.input.moran

class MoranSwipeCoordinator {

    data class AltChip(
        val candidateIndex: Int,
        val code: String,
        val preview: String
    )

    data class PendingAdaptMeta(
        val startX: Double,
        val startY: Double,
        val endX: Double,
        val endY: Double,
        val keyCenters: DoubleArray,
        val bucket: TapBiasBucket
    )

    data class EnglishCandidateBarState(
        val words: List<String>,
        val activeIndex: Int
    )

    private var candidates: List<MoranSwipeCandidate> = emptyList()
    private var activeIndex: Int = -1
    private var dirtyByManualTap: Boolean = false
    private var selectedAltInSession: Boolean = false
    private var pendingAdaptMeta: PendingAdaptMeta? = null
    private var englishAltWords: List<String> = emptyList()
    private var pendingEnglishWord: String? = null
    private var lastEnglishLeadingSpace: Boolean = false
    private var lastEnglishCommitLen: Int = 0
    private var suppressEmptyUntilNs: Long = 0L

    var onAlternativesChanged: ((List<AltChip>) -> Unit)? = null
    var onSwipeConfirmed: ((code: String, isOov: Boolean, isAltSelected: Boolean, meta: PendingAdaptMeta?) -> Unit)? = null
    var onEnglishConfirmed: ((word: String, isAltSelected: Boolean) -> Unit)? = null
    var onLivePreviewChanged: ((text: String?, cancelArmed: Boolean) -> Unit)? = null
    var onEnglishCandidatesChanged: ((EnglishCandidateBarState?) -> Unit)? = null

    fun emitLivePreview(text: String?, cancelArmed: Boolean) {
        onLivePreviewChanged?.invoke(text, cancelArmed)
    }

    fun hasActivePureSwipe(): Boolean =
        candidates.isNotEmpty() && activeIndex in candidates.indices && !dirtyByManualTap

    fun activeCode(): String? =
        if (activeIndex in candidates.indices) candidates[activeIndex].code else null

    /**
     * 在 `select(0)` 或 `reset()` 紧接着喂入新滑行编码的原子切换期调用，
     * 防止上一帧异步回传的 `PreeditEmpty(true)` 误清刚建好的新滑行态。
     */
    fun markProgrammaticTransition(windowMs: Long = 260L) {
        suppressEmptyUntilNs = System.nanoTime() + windowMs * 1_000_000L
    }

    private fun confirmPendingIfAny() {
        val idx = activeIndex
        if (idx !in candidates.indices) {
            pendingAdaptMeta = null
            selectedAltInSession = false
            return
        }
        val meta = pendingAdaptMeta
        if (meta != null) {
            val cand = candidates[idx]
            val isMixedEn = (cand.flags and MoranBinaryTrie.FLAG_MIXED_EN) != 0
            val isOov = !isMixedEn && cand.code.length >= 4 && (cand.flags and MoranBinaryTrie.FLAG_SYLLABLE) != 0
            val wasAlt = selectedAltInSession
            pendingAdaptMeta = null
            selectedAltInSession = false
            if (isMixedEn) {
                onEnglishConfirmed?.invoke(cand.code, wasAlt)
            } else {
                onSwipeConfirmed?.invoke(cand.code, isOov, wasAlt, meta)
            }
        } else {
            selectedAltInSession = false
        }
    }

    /** 确认当前挂起滑行已正常上屏（例如按空格/回车/标点/非字母键）并清理状态。 */
    fun onConfirmedCommit() {
        confirmPendingIfAny()
        clear()
    }

    /** 仅丢弃本次待学习元数据（例如滑完又逐字退格修改），避免脏轨迹污染自适应。 */
    fun discardPendingAdaptation() {
        pendingAdaptMeta = null
        selectedAltInSession = false
    }

    /** 来自 KawaiiBar 的异步 PreeditEmpty 通知：忽略切换期回波，真实清空时确认上屏并清理状态。 */
    fun onPreeditBecameEmpty(): Boolean {
        if (System.nanoTime() < suppressEmptyUntilNs) {
            return false
        }
        confirmPendingIfAny()
        clear()
        return true
    }

    /** 记录新一次滑行解码结果并返回应当送入 Rime 的 Top-1 编码。 */
    fun onSwipeDecoded(
        decoded: List<MoranSwipeCandidate>,
        adaptMeta: PendingAdaptMeta? = null
    ): String? {
        // 连续滑行时先自动结算上一词的确认学习
        confirmPendingIfAny()
        clearEnglishUndo()
        if (decoded.isEmpty()) {
            clear()
            return null
        }
        candidates = decoded.take(5)
        activeIndex = 0
        dirtyByManualTap = false
        selectedAltInSession = false
        pendingAdaptMeta = adaptMeta
        markProgrammaticTransition()
        emitAlternatives()
        return candidates[0].code
    }

    /** 用户点击某个备选编码胶囊，切换为该编码并返回新编码。 */
    fun selectAlternative(candidateIndex: Int): String? {
        if (candidateIndex !in candidates.indices || candidateIndex == activeIndex) {
            return null
        }
        activeIndex = candidateIndex
        dirtyByManualTap = false
        selectedAltInSession = true
        markProgrammaticTransition()
        emitAlternatives()
        return candidates[activeIndex].code
    }

    /**
     * 滑完后用户单点字母（辅助码精调）：隐藏备选胶囊，恢复常规逐字退格。
     */
    fun onManualLetterTap() {
        if (candidates.isNotEmpty()) {
            dirtyByManualTap = true
            onAlternativesChanged?.invoke(emptyList())
        }
    }

    /**
     * 展示智能断码纠错备选胶囊：
     * - ChipOnly：当前码保持原样，右侧胶囊给出纠偏建议供一键替换；
     * - AutoCorrect：已自动换成纠偏码，右侧胶囊挂出原码支持一键 reset() 退回。
     */
    fun showBrokenCodeAlternative(
        activeCode: String,
        activePreview: String,
        altCode: String,
        altPreview: String
    ) {
        confirmPendingIfAny()
        clearEnglishUndo()
        candidates = listOf(
            MoranSwipeCandidate(activeCode, activePreview, 0.0, 0.0, 0),
            MoranSwipeCandidate(altCode, altPreview, -1.0, -1.0, 0)
        )
        activeIndex = 0
        // 标记为手动编辑态，退格保持逐字删除，且绝不写入滑行偏置学习
        dirtyByManualTap = true
        pendingAdaptMeta = null
        selectedAltInSession = false
        markProgrammaticTransition()
        emitAlternatives()
    }

    /**
     * 用户按下退格：若当前处于刚滑完且未手动修改态且 preedit 非空，返回 true 表示执行一键整词撤销。
     */
    fun consumeBackspaceWholeUndo(isPreeditNonEmpty: Boolean): Boolean {
        if (hasActivePureSwipe() && isPreeditNonEmpty) {
            discardPendingAdaptation()
            clear()
            // 保护紧随 reset() 而来的异步 PreeditEmpty 通知，避免误冲刷采样器待补打状态
            markProgrammaticTransition(300L)
            return true
        }
        return false
    }

    private fun confirmPendingEnglishIfAny() {
        val word = pendingEnglishWord ?: return
        pendingEnglishWord = null
        onEnglishConfirmed?.invoke(word, false)
    }

    /** 记录最近一次英文滑行直接上屏的候选列表与长度；顶栏隐藏已上屏 Top-1，把全部展示位留给备选替换词。 */
    fun recordEnglishCommit(
        committedLen: Int,
        words: List<String> = emptyList(),
        activeIdx: Int = 0,
        leadingSpace: Boolean = false
    ) {
        confirmPendingEnglishIfAny()
        clear(discardPendingEnglish = true)
        val dedup = words.filter { it.isNotBlank() }.distinct().take(4)
        lastEnglishCommitLen = committedLen.coerceAtLeast(0)
        lastEnglishLeadingSpace = leadingSpace
        val committed = if (activeIdx in dedup.indices) dedup[activeIdx] else dedup.firstOrNull()
        pendingEnglishWord = if (lastEnglishCommitLen > 0 && !committed.isNullOrBlank()) committed else null

        val alts = if (activeIdx in dedup.indices) {
            dedup.filterIndexed { idx, _ -> idx != activeIdx }.take(3)
        } else {
            emptyList()
        }
        if (alts.isNotEmpty() && lastEnglishCommitLen > 0) {
            englishAltWords = alts
            onEnglishCandidatesChanged?.invoke(EnglishCandidateBarState(alts, -1))
        } else {
            englishAltWords = emptyList()
            onEnglishCandidatesChanged?.invoke(null)
        }
    }

    /**
     * 用户点击顶栏英文备选替换词：
     * 原子级原地替换刚上屏的单词（保持前导空格状态），立刻收起顶栏，更新退格整词长度并确认个人词典学习。
     */
    fun prepareEnglishReplacement(targetIndex: Int): Pair<Int, String>? {
        if (targetIndex !in englishAltWords.indices || lastEnglishCommitLen <= 0) {
            clearEnglishCandidateBarOnly()
            return null
        }
        val oldLen = lastEnglishCommitLen
        val newWord = englishAltWords[targetIndex]
        val newText = if (lastEnglishLeadingSpace) " $newWord" else newWord
        clearEnglishCandidateBarOnly()
        pendingEnglishWord = null
        onEnglishConfirmed?.invoke(newWord, true)
        lastEnglishCommitLen = newText.length
        return Pair(oldLen, newText)
    }

    private fun clearEnglishCandidateBarOnly() {
        val hadBar = englishAltWords.isNotEmpty()
        englishAltWords = emptyList()
        if (hadBar) {
            onEnglishCandidatesChanged?.invoke(null)
        }
    }

    /** 若刚滑完英文紧接着按退格，返回应删除的整词字符数并丢弃待学习词、收起顶栏英文条；否则返回 0。 */
    fun consumeEnglishBackspaceUndo(): Int {
        val len = lastEnglishCommitLen
        if (len > 0) {
            clearEnglishUndo(confirmPending = false)
            return len
        }
        return 0
    }

    fun clearEnglishUndo(confirmPending: Boolean = true) {
        if (confirmPending) {
            confirmPendingEnglishIfAny()
        } else {
            pendingEnglishWord = null
        }
        val hadBar = englishAltWords.isNotEmpty()
        englishAltWords = emptyList()
        lastEnglishLeadingSpace = false
        lastEnglishCommitLen = 0
        if (hadBar) {
            onEnglishCandidatesChanged?.invoke(null)
        }
    }

    fun clear(discardPendingEnglish: Boolean = false) {
        pendingAdaptMeta = null
        selectedAltInSession = false
        clearEnglishUndo(confirmPending = !discardPendingEnglish)
        if (candidates.isNotEmpty() || activeIndex != -1) {
            candidates = emptyList()
            activeIndex = -1
            dirtyByManualTap = false
            onAlternativesChanged?.invoke(emptyList())
        }
    }

    private fun emitAlternatives() {
        if (candidates.size <= 1 || activeIndex !in candidates.indices) {
            onAlternativesChanged?.invoke(emptyList())
            return
        }
        val activeCode = candidates[activeIndex].code
        val activePreview = candidates[activeIndex].preview
        val seenCodes = HashSet<String>().apply { add(activeCode) }
        val chips = ArrayList<AltChip>(2)
        for (i in candidates.indices) {
            if (i == activeIndex) continue
            val c = candidates[i]
            if (!seenCodes.add(c.code)) continue
            // 预览文字相同时附带括号码方便区分，否则简洁显示中文预览
            val label = if (c.preview == activePreview) "${c.preview}(${c.code})" else c.preview
            chips.add(AltChip(i, c.code, label))
            if (chips.size >= 2) break
        }
        onAlternativesChanged?.invoke(chips)
    }
}
