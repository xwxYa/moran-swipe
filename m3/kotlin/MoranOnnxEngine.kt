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
        private const val BIAS_PREFS_NAME = "moran_tap_online_bias"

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

    @Volatile
    private var ortEnv: OrtEnvironment? = null

    @Volatile
    private var session: OrtSession? = null

    @Volatile
    private var trie: MoranBinaryTrie? = null

    @Volatile
    var tapCorrector: MoranTapCorrector? = null
        private set

    @Volatile
    private var loadedModelMtime: Long = -1L

    @Volatile
    private var loadedTrieMtime: Long = -1L

    init {
        loadSavedTapBiases()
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

    fun resetAdaptiveTapBias() {
        tapBiasTracker.resetAll()
        worker.execute {
            runCatching {
                appContext.getSharedPreferences(BIAS_PREFS_NAME, Context.MODE_PRIVATE).edit().clear().apply()
            }
        }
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
                loadInternal()
            } catch (t: Throwable) {
                Timber.e(t, "MoranOnnxEngine warmup failed")
            } finally {
                loading.set(false)
            }
        }
    }

    private fun hasExternalAssetUpdated(): Boolean {
        val dir = externalSwipeDir() ?: return false
        val extModel = File(dir, MODEL_FILENAME)
        val extTrie = File(dir, TRIE_FILENAME)
        val mMtime = if (extModel.isFile && extModel.length() > 100_000L) extModel.lastModified() else 0L
        val tMtime = if (extTrie.isFile && extTrie.length() > 1024L) extTrie.lastModified() else 0L
        return (loadedModelMtime >= 0L && mMtime != loadedModelMtime) ||
            (loadedTrieMtime >= 0L && tMtime != loadedTrieMtime)
    }

    @Synchronized
    private fun ensureLoaded(): Boolean {
        if (isReady && !hasExternalAssetUpdated()) return true
        return try {
            loadInternal()
            isReady
        } catch (t: Throwable) {
            Timber.e(t, "MoranOnnxEngine load failed")
            false
        }
    }

    @Synchronized
    private fun loadInternal() {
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
            "MoranSwipe engine ready in %.1f ms (nodes=%d, codes=%d)",
            elapsedMs, trie?.numNodes ?: 0, trie?.numCodes ?: 0
        )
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
        onResult: (MoranDecodeResult) -> Unit
    ) {
        worker.execute {
            val res = decodeBlocking(xs, ys, tsMs, keyCenters, topK, enableOpenSyllable)
            onResult(res)
        }
    }

    fun decodeBlocking(
        xs: DoubleArray,
        ys: DoubleArray,
        tsMs: DoubleArray,
        keyCenters: DoubleArray,
        topK: Int = 5,
        enableOpenSyllable: Boolean = true
    ): MoranDecodeResult {
        if (xs.size < 2 || !ensureLoaded()) {
            return MoranDecodeResult(emptyList(), 0.0, 0.0, 0.0)
        }
        val env = ortEnv ?: return MoranDecodeResult(emptyList(), 0.0, 0.0, 0.0)
        val sess = session ?: return MoranDecodeResult(emptyList(), 0.0, 0.0, 0.0)
        val curTrie = trie ?: return MoranDecodeResult(emptyList(), 0.0, 0.0, 0.0)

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

        val cands = curTrie.decode(
            logEmissions = emissions,
            seqLen = MoranSwipeFeatures.SEQ_LEN,
            vocabSize = 27,
            startX = xs.first(),
            startY = ys.first(),
            endX = xs.last(),
            endY = ys.last(),
            keyCenters = keyCenters,
            beamWidth = 64,
            topK = topK,
            straightness = straightness,
            enableOpenSyllable = enableOpenSyllable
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
