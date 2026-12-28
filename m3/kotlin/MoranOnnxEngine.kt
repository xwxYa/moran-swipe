/*
 * SPDX-License-Identifier: LGPL-2.1-or-later
 * MoranSwipe M3 — 端侧 ONNX Runtime Mobile + MRTRIE01 热插拔滑行推理引擎
 *
 * 资产优先级（支持零重编热更新）：
 *   1. 外部专属目录: <externalFilesDir>/moran-swipe/model.onnx 与 moran_trie.bin
 *   2. APK 内置兜底: assets/moran-swipe/model.onnx 与 moran_trie.bin
 */
package org.fcitx.fcitx5.android.input.moran

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.os.SystemClock
import org.fcitx.fcitx5.android.R
import timber.log.Timber
import java.io.File
import java.nio.FloatBuffer
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference

data class MoranDecodeResult(
    val candidates: List<MoranSwipeCandidate>,
    val inferMs: Double,
    val decodeMs: Double,
    val totalMs: Double
)

class MoranOnnxEngine(private val appContext: Context) {

    companion object {
        private const val ASSET_DIR = "moran-swipe"
        private const val MODEL_FILENAME = "model.onnx"
        private const val TRIE_FILENAME = "moran_trie.bin"
        private const val EN_TRIE_FILENAME = "en_trie.bin"
        private const val LEXICON_FILENAME = "personal_lexicon.tsv"
        private const val BIAS_PREFS_NAME = "moran_tap_online_bias"
        private const val SWIPE_BIAS_PREFS_NAME = "moran_swipe_online_bias"

        @Volatile
        private var instance: MoranOnnxEngine? = null

        fun getInstance(context: Context): MoranOnnxEngine {
            return instance ?: synchronized(this) {
                instance ?: MoranOnnxEngine(context.applicationContext).also { instance = it }
            }
        }
    }

    private val worker = Executors.newSingleThreadExecutor { r ->
        Thread(r, "moran-swipe-engine").apply { isDaemon = true }
    }

    private val loading = AtomicBoolean(false)
    val tapBiasTracker = MoranOnlineBiasTracker()
    val swipeBiasTracker = MoranSwipeBiasTracker()
    val personalLexicon = MoranPersonalLexicon()

    private class PreviewRequest(
        val xs: DoubleArray,
        val ys: DoubleArray,
        val tsMs: DoubleArray,
        val keyCenters: DoubleArray,
        val bucket: TapBiasBucket,
        val usePersonalAdaptation: Boolean,
        val enableOpenSyllable: Boolean,
        val englishMode: Boolean,
        val onPreview: (String?) -> Unit
    )

    private val pendingPreview = AtomicReference<PreviewRequest?>(null)
    private val previewRunning = AtomicBoolean(false)

    @Volatile
    private var ortEnv: OrtEnvironment? = null

    @Volatile
    private var session: OrtSession? = null

    @Volatile
    private var trie: MoranBinaryTrie? = null

    @Volatile
    private var enTrie: MoranBinaryTrie? = null

    @Volatile
    var tapCorrector: MoranTapCorrector? = null
        private set

    @Volatile
    private var loadedModelMtime: Long = -1L

    @Volatile
    private var loadedTrieMtime: Long = -1L

    @Volatile
    private var loadedEnTrieMtime: Long = -1L

    init {
        loadSavedTapBiases()
        loadSavedSwipeAdaptations()
    }

    val isReady: Boolean
        get() = session != null && trie != null

    private fun loadSavedTapBiases() {
        runCatching {
            val sp = appContext.getSharedPreferences(BIAS_PREFS_NAME, Context.MODE_PRIVATE)
            for (b in TapBiasBucket.entries) {
                val p = b.name.lowercase()
                val bx = sp.getFloat("${p}_bx", 0f).toDouble()
                val by = sp.getFloat("${p}_by", 0f).toDouble()
                val cnt = sp.getInt("${p}_cnt", 0)
                tapBiasTracker.loadBucket(b, bx, by, cnt)
            }
        }
    }

    fun observeCleanTapBias(bucket: TapBiasBucket, dxKw: Double, dyKh: Double) {
        val updated = tapBiasTracker.observeCleanTap(bucket, dxKw, dyKh)
        // 每累计 5 次正常敲击异步落盘一次，零 UI 阻塞
        if (updated.sampleCount % 5 == 0) {
            val p = bucket.name.lowercase()
            worker.execute {
                runCatching {
                    appContext.getSharedPreferences(BIAS_PREFS_NAME, Context.MODE_PRIVATE)
                        .edit()
                        .putFloat("${p}_bx", updated.biasXKw.toFloat())
                        .putFloat("${p}_by", updated.biasYKh.toFloat())
                        .putInt("${p}_cnt", updated.sampleCount)
                        .apply()
                }
            }
        }
    }

    /** 仅重置单点与滑行三桶本地空间偏置，完整保留个人活词典。 */
    fun resetAdaptiveTapBias() {
        tapBiasTracker.resetAll()
        swipeBiasTracker.resetAll()
        worker.execute {
            runCatching {
                appContext.getSharedPreferences(BIAS_PREFS_NAME, Context.MODE_PRIVATE).edit().clear().apply()
                appContext.getSharedPreferences(SWIPE_BIAS_PREFS_NAME, Context.MODE_PRIVATE).edit().clear().apply()
            }
        }
    }

    /** 独立清空端侧个人活词典与双词上下文搭配（不改动已学习的拇指空间偏置）。 */
    fun clearPersonalLexicon() {
        personalLexicon.resetAll()
        worker.execute {
            runCatching {
                externalSwipeDir()?.let { File(it, LEXICON_FILENAME) }?.delete()
            }
        }
    }

    /** 切换输入框或离开中文语境时断开上一词上下文，防止跨会话串搭。 */
    fun resetPersonalContext() {
        personalLexicon.resetContext()
    }

    private fun loadSavedSwipeAdaptations() {
        worker.execute {
            runCatching {
                val sp = appContext.getSharedPreferences(SWIPE_BIAS_PREFS_NAME, Context.MODE_PRIVATE)
                for (b in TapBiasBucket.entries) {
                    val p = b.name.lowercase()
                    val cnt = sp.getInt("${p}_cnt", 0)
                    if (cnt > 0) {
                        swipeBiasTracker.loadBucket(
                            b,
                            SwipeBiasField(
                                wx0 = sp.getFloat("${p}_wx0", 0f).toDouble(),
                                wx1 = sp.getFloat("${p}_wx1", 0f).toDouble(),
                                wx2 = sp.getFloat("${p}_wx2", 0f).toDouble(),
                                wy0 = sp.getFloat("${p}_wy0", 0f).toDouble(),
                                wy1 = sp.getFloat("${p}_wy1", 0f).toDouble(),
                                wy2 = sp.getFloat("${p}_wy2", 0f).toDouble(),
                                sampleCount = cnt
                            )
                        )
                    }
                }
            }
            runCatching {
                val dir = externalSwipeDir() ?: return@runCatching
                val lexFile = File(dir, LEXICON_FILENAME)
                if (lexFile.isFile && lexFile.length() in 1..500_000L) {
                    personalLexicon.loadTsv(lexFile.readText(Charsets.UTF_8))
                }
            }
        }
    }

    /**
     * 在确认滑行上屏或点选紫边备选胶囊后，静默本地学习个人活词典与三桶滑行 6 参数偏置残差。
     */
    fun observeConfirmedSwipe(
        code: String,
        isOov: Boolean,
        isAltSelected: Boolean,
        bucket: TapBiasBucket,
        startX: Double,
        startY: Double,
        endX: Double,
        endY: Double,
        keyCenters: DoubleArray?
    ) {
        val shouldSaveLex = if (isAltSelected) {
            personalLexicon.observeAltSelected(code, isOov)
        } else {
            personalLexicon.observeAccepted(code, isOov)
        }
        val curTrie = trie
        val updatedBias = if (curTrie != null && keyCenters != null && keyCenters.size >= 52) {
            swipeBiasTracker.observeConfirmedSwipe(
                bucket = bucket,
                code = code,
                startX = startX,
                startY = startY,
                endX = endX,
                endY = endY,
                keyCenters = keyCenters,
                baseThumbWx = curTrie.thumbWx,
                baseThumbWy = curTrie.thumbWy
            )
        } else {
            null
        }

        if (shouldSaveLex || (updatedBias != null && updatedBias.sampleCount % 4 == 0)) {
            worker.execute {
                if (shouldSaveLex) {
                    runCatching {
                        val dir = externalSwipeDir()
                        if (dir != null) {
                            if (!dir.exists()) dir.mkdirs()
                            File(dir, LEXICON_FILENAME).writeText(personalLexicon.serializeTsv(), Charsets.UTF_8)
                            personalLexicon.markFlushed()
                        }
                    }
                }
                if (updatedBias != null && updatedBias.sampleCount % 4 == 0) {
                    val p = bucket.name.lowercase()
                    runCatching {
                        appContext.getSharedPreferences(SWIPE_BIAS_PREFS_NAME, Context.MODE_PRIVATE)
                            .edit()
                            .putFloat("${p}_wx0", updatedBias.wx0.toFloat())
                            .putFloat("${p}_wx1", updatedBias.wx1.toFloat())
                            .putFloat("${p}_wx2", updatedBias.wx2.toFloat())
                            .putFloat("${p}_wy0", updatedBias.wy0.toFloat())
                            .putFloat("${p}_wy1", updatedBias.wy1.toFloat())
                            .putFloat("${p}_wy2", updatedBias.wy2.toFloat())
                            .putInt("${p}_cnt", updatedBias.sampleCount)
                            .apply()
                    }
                }
            }
        }
    }

    /**
     * 滑行中途的轻量无积压实时预览解码：若后台正忙则覆盖旧帧，永远只解最新一帧轨迹。
     */
    fun decodePreviewAsync(
        xs: DoubleArray,
        ys: DoubleArray,
        tsMs: DoubleArray,
        keyCenters: DoubleArray,
        bucket: TapBiasBucket = TapBiasBucket.Full,
        usePersonalAdaptation: Boolean = true,
        enableOpenSyllable: Boolean = true,
        englishMode: Boolean = false,
        onPreview: (String?) -> Unit
    ) {
        if (!isReady || xs.size < 4) return
        pendingPreview.set(
            PreviewRequest(
                xs, ys, tsMs, keyCenters, bucket,
                usePersonalAdaptation, enableOpenSyllable, englishMode, onPreview
            )
        )
        if (!previewRunning.compareAndSet(false, true)) return
        worker.execute {
            try {
                while (true) {
                    val req = pendingPreview.getAndSet(null) ?: break
                    // 与松手正式解码保持完全同源的 beamWidth=64 与开放双拼开关，杜绝预览与松手首选不一致
                    val res = decodeBlocking(
                        xs = req.xs,
                        ys = req.ys,
                        tsMs = req.tsMs,
                        keyCenters = req.keyCenters,
                        topK = 1,
                        enableOpenSyllable = req.enableOpenSyllable,
                        beamWidth = 64,
                        bucket = req.bucket,
                        usePersonalAdaptation = req.usePersonalAdaptation,
                        englishMode = req.englishMode
                    )
                    val preview = res.candidates.firstOrNull()?.preview
                    req.onPreview(preview)
                }
            } finally {
                previewRunning.set(false)
                if (pendingPreview.get() != null) {
                    val retry = pendingPreview.getAndSet(null)
                    if (retry != null) {
                        decodePreviewAsync(
                            retry.xs, retry.ys, retry.tsMs, retry.keyCenters,
                            retry.bucket, retry.usePersonalAdaptation, retry.enableOpenSyllable,
                            retry.englishMode, retry.onPreview
                        )
                    }
                }
            }
        }
    }

    fun cancelPendingPreview() {
        pendingPreview.set(null)
    }

    private fun externalSwipeDir(): File? {
        return appContext.getExternalFilesDir(null)?.let { File(it, ASSET_DIR) }
    }

    /** 在后台线程预热加载模型与前缀树，不阻塞键盘首帧渲染。 */
    fun warmupAsync() {
        if (isReady && !hasExternalAssetUpdated()) return
        if (!loading.compareAndSet(false, true)) return
        worker.execute {
            try {
                loadCoreInternal()
            } catch (t: Throwable) {
                Timber.e(t, "MoranOnnxEngine warmup failed")
            } finally {
                loading.set(false)
            }
        }
    }

    private fun hasExternalAssetUpdated(checkEnTrie: Boolean = false): Boolean {
        val dir = externalSwipeDir() ?: return false
        val extModel = File(dir, MODEL_FILENAME)
        val extTrie = File(dir, TRIE_FILENAME)
        val mMtime = if (extModel.isFile && extModel.length() > 100_000L) extModel.lastModified() else 0L
        val tMtime = if (extTrie.isFile && extTrie.length() > 1024L) extTrie.lastModified() else 0L
        val coreChanged = (loadedModelMtime >= 0L && mMtime != loadedModelMtime) ||
            (loadedTrieMtime >= 0L && tMtime != loadedTrieMtime)
        if (coreChanged || !checkEnTrie) return coreChanged
        val extEnTrie = File(dir, EN_TRIE_FILENAME)
        val eMtime = if (extEnTrie.isFile && extEnTrie.length() > 1024L) extEnTrie.lastModified() else 0L
        return loadedEnTrieMtime >= 0L && eMtime != loadedEnTrieMtime
    }

    @Synchronized
    private fun ensureLoaded(needEnTrie: Boolean = false): Boolean {
        if (!isReady || hasExternalAssetUpdated(checkEnTrie = false)) {
            val ok = try {
                loadCoreInternal()
                isReady
            } catch (t: Throwable) {
                Timber.e(t, "MoranOnnxEngine load failed")
                false
            }
            if (!ok) return false
        }
        if (needEnTrie && (enTrie == null || hasExternalAssetUpdated(checkEnTrie = true))) {
            loadEnTrieInternal()
        }
        return isReady
    }

    @Synchronized
    private fun loadCoreInternal() {
        val t0 = SystemClock.elapsedRealtimeNanos()
        val extDir = externalSwipeDir()
        val extModel = extDir?.let { File(it, MODEL_FILENAME) }
        val extTrie = extDir?.let { File(it, TRIE_FILENAME) }

        val modelMtime = if (extModel != null && extModel.isFile && extModel.length() > 100_000L) {
            extModel.lastModified()
        } else 0L
        val trieMtime = if (extTrie != null && extTrie.isFile && extTrie.length() > 1024L) {
            extTrie.lastModified()
        } else 0L

        if (session == null || modelMtime != loadedModelMtime) {
            val env = ortEnv ?: OrtEnvironment.getEnvironment().also { ortEnv = it }
            val modelBytes = if (modelMtime > 0L && extModel != null) {
                Timber.i("MoranSwipe: loading external ONNX model ${extModel.absolutePath} (${extModel.length()} B)")
                extModel.readBytes()
            } else {
                Timber.i("MoranSwipe: loading bundled raw resource moran_swipe_model")
                appContext.resources.openRawResource(R.raw.moran_swipe_model).use { it.readBytes() }
            }
            val opts = OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(1)
                setInterOpNumThreads(1)
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            }
            val oldSess = session
            session = env.createSession(modelBytes, opts)
            oldSess?.close()
            loadedModelMtime = modelMtime
        }

        if (trie == null || trieMtime != loadedTrieMtime) {
            val loaded = if (trieMtime > 0L && extTrie != null) {
                Timber.i("MoranSwipe: loading external Trie ${extTrie.absolutePath} (${extTrie.length()} B)")
                extTrie.inputStream().use { MoranBinaryTrie.load(it) }
            } else {
                Timber.i("MoranSwipe: loading bundled raw resource moran_swipe_trie")
                appContext.resources.openRawResource(R.raw.moran_swipe_trie).use { MoranBinaryTrie.load(it) }
            }
            trie = loaded
            tapCorrector = MoranTapCorrector(MoranTapPriorProvider(loaded), tapBiasTracker)
            loadedTrieMtime = trieMtime
        }

        val elapsedMs = (SystemClock.elapsedRealtimeNanos() - t0) / 1_000_000.0
        Timber.i(
            "MoranSwipe core engine ready in %.1f ms (nodes=%d, codes=%d; enTrie lazy)",
            elapsedMs, trie?.numNodes ?: 0, trie?.numCodes ?: 0
        )
    }

    /** 英文前缀树按需懒加载：纯中文用户常驻零内存占用，首次英文滑行 ~18ms 自动拉起并缓存。 */
    @Synchronized
    private fun loadEnTrieInternal() {
        val extDir = externalSwipeDir()
        val extEnTrie = extDir?.let { File(it, EN_TRIE_FILENAME) }
        val enTrieMtime = if (extEnTrie != null && extEnTrie.isFile && extEnTrie.length() > 1024L) {
            extEnTrie.lastModified()
        } else 0L
        if (enTrie != null && enTrieMtime == loadedEnTrieMtime) return

        val t0 = SystemClock.elapsedRealtimeNanos()
        enTrie = runCatching {
            if (enTrieMtime > 0L && extEnTrie != null) {
                Timber.i("MoranSwipe: lazy-loading external English Trie ${extEnTrie.absolutePath} (${extEnTrie.length()} B)")
                extEnTrie.inputStream().use { MoranBinaryTrie.load(it) }
            } else {
                Timber.i("MoranSwipe: lazy-loading bundled raw resource moran_swipe_en_trie")
                appContext.resources.openRawResource(R.raw.moran_swipe_en_trie).use { MoranBinaryTrie.load(it) }
            }
        }.onFailure {
            Timber.w(it, "MoranSwipe: English trie unavailable, falling back to silent ASCII mode")
        }.getOrNull()
        loadedEnTrieMtime = enTrieMtime
        val elapsedMs = (SystemClock.elapsedRealtimeNanos() - t0) / 1_000_000.0
        Timber.i("MoranSwipe English trie ready in %.1f ms (enCodes=%d)", elapsedMs, enTrie?.numCodes ?: 0)
    }

    /**
     * 在后台线程异步解码整条归一化轨迹，完成后通过回调返回结果（不阻塞 UI 线程）。
     */
    fun decodeAsync(
        xs: DoubleArray,
        ys: DoubleArray,
        tsMs: DoubleArray,
        keyCenters: DoubleArray,
        topK: Int = 5,
        enableOpenSyllable: Boolean = true,
        bucket: TapBiasBucket = TapBiasBucket.Full,
        usePersonalAdaptation: Boolean = true,
        englishMode: Boolean = false,
        onResult: (MoranDecodeResult) -> Unit
    ) {
        pendingPreview.set(null)
        worker.execute {
            val res = decodeBlocking(
                xs = xs,
                ys = ys,
                tsMs = tsMs,
                keyCenters = keyCenters,
                topK = topK,
                enableOpenSyllable = enableOpenSyllable,
                beamWidth = 64,
                bucket = bucket,
                usePersonalAdaptation = usePersonalAdaptation,
                englishMode = englishMode
            )
            onResult(res)
        }
    }

    fun decodeBlocking(
        xs: DoubleArray,
        ys: DoubleArray,
        tsMs: DoubleArray,
        keyCenters: DoubleArray,
        topK: Int = 5,
        enableOpenSyllable: Boolean = true,
        beamWidth: Int = 64,
        bucket: TapBiasBucket = TapBiasBucket.Full,
        usePersonalAdaptation: Boolean = true,
        englishMode: Boolean = false
    ): MoranDecodeResult {
        if (xs.size < 2 || !ensureLoaded(needEnTrie = englishMode)) {
            return MoranDecodeResult(emptyList(), 0.0, 0.0, 0.0)
        }
        val env = ortEnv ?: return MoranDecodeResult(emptyList(), 0.0, 0.0, 0.0)
        val sess = session ?: return MoranDecodeResult(emptyList(), 0.0, 0.0, 0.0)
        val mainTrie = trie ?: return MoranDecodeResult(emptyList(), 0.0, 0.0, 0.0)
        val activeTrie = if (englishMode) {
            enTrie ?: return MoranDecodeResult(emptyList(), 0.0, 0.0, 0.0)
        } else {
            mainTrie
        }

        val tStart = SystemClock.elapsedRealtimeNanos()
        val feat = MoranSwipeFeatures.extract(xs, ys, tsMs, keyCenters)
        val straightness = feat[13].toDouble()

        val tInf0 = SystemClock.elapsedRealtimeNanos()
        val shape = longArrayOf(1L, MoranSwipeFeatures.SEQ_LEN.toLong(), MoranSwipeFeatures.FEATURE_DIM.toLong())
        val emissions: FloatArray = OnnxTensor.createTensor(env, FloatBuffer.wrap(feat), shape).use { tensor ->
            sess.run(mapOf("features" to tensor)).use { results ->
                val outTensor = results[0] as OnnxTensor
                val fb = outTensor.floatBuffer
                FloatArray(fb.remaining()).also { fb.get(it) }
            }
        }
        val tInf1 = SystemClock.elapsedRealtimeNanos()

        if (englishMode || !usePersonalAdaptation) {
            personalLexicon.resetContext()
        }
        val extraBias = if (usePersonalAdaptation) swipeBiasTracker.get(bucket) else null
        val effWx: DoubleArray?
        val effWy: DoubleArray?
        if (englishMode) {
            // 零偏置英文树运行时自动借用主魔然树基准拇指场 + 端侧三桶残差，跨语种贴合个人手感
            val bwx = extraBias?.toWxArray()
            val bwy = extraBias?.toWyArray()
            effWx = DoubleArray(3) { i -> mainTrie.thumbWx[i] + (bwx?.get(i) ?: 0.0) }
            effWy = DoubleArray(3) { i -> mainTrie.thumbWy[i] + (bwy?.get(i) ?: 0.0) }
        } else {
            effWx = extraBias?.toWxArray()
            effWy = extraBias?.toWyArray()
        }
        val cands = activeTrie.decode(
            logEmissions = emissions,
            seqLen = MoranSwipeFeatures.SEQ_LEN,
            vocabSize = 27,
            startX = xs.first(),
            startY = ys.first(),
            endX = xs.last(),
            endY = ys.last(),
            keyCenters = keyCenters,
            beamWidth = beamWidth,
            topK = topK,
            straightness = straightness,
            enableOpenSyllable = if (englishMode) false else enableOpenSyllable,
            personalLexicon = if (!englishMode && usePersonalAdaptation) personalLexicon else null,
            extraThumbWx = effWx,
            extraThumbWy = effWy,
            enableOpenEnglish = englishMode && enableOpenSyllable
        )
        val tEnd = SystemClock.elapsedRealtimeNanos()

        val inferMs = (tInf1 - tInf0) / 1_000_000.0
        val decodeMs = (tEnd - tInf1) / 1_000_000.0
        val totalMs = (tEnd - tStart) / 1_000_000.0
        Timber.d(
            "MoranSwipe decoded in %.1f ms (infer=%.1f, trie=%.1f) -> %s",
            totalMs, inferMs, decodeMs,
            cands.take(3).joinToString { "${it.code}(${it.preview})" }
        )
        return MoranDecodeResult(cands, inferMs, decodeMs, totalMs)
    }
}
