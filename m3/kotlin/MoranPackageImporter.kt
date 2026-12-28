/*
 * SPDX-License-Identifier: LGPL-2.1-or-later
 * MoranSwipe — 零网络权限本地魔然方案包 (.zip) / 语法模型 (.gram) / 滑行热资产 (.onnx / .bin) 一键导入器
 *
 * 设计铁律：
 *   1. 纯 JVM 零 Android 依赖，支持 JUnit 完整单测闭环验证（含 Zip Slip 路径穿越防护）。
 *   2. 智能定位 moran.schema.yaml / *.schema.yaml 公共前缀目录并剥离，兼容官方 Release 包与电脑目录打包。
 *   3. 自动过滤 Windows 小狼毫专属文件与旧编译产物，不静默覆写用户原有 moran.custom.yaml（先备份 .bak）。
 */
package org.fcitx.fcitx5.android.input.moran

import java.io.BufferedInputStream
import java.io.File
import java.io.FileInputStream
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Locale
import java.util.zip.ZipInputStream

object MoranPackageImporter {

    enum class ImportKind {
        MORAN_ZIP,
        GRAM_MODEL,
        ONNX_MODEL,
        CN_TRIE,
        EN_TRIE
    }

    data class ImportResult(
        val kind: ImportKind,
        val importedFiles: Int,
        val skippedFiles: Int,
        val targetFileName: String,
        val wroteDefaultCustom: Boolean = false,
        val hasMoranSchema: Boolean = false
    )

    private val SKIP_DIRS = setOf("build", "sync", ".git", "__pycache__", "__macosx", ".idea", ".vscode")
    private val SKIP_EXACT = setOf("installation.yaml", "user.yaml", ".ds_store", "thumbs.db")
    private val SKIP_SUFFIXES = listOf(".bin", ".table.bin", ".prism.bin", ".reverse.bin", ".log", ".tmp")
    private val TRIE_MAGIC = "MRTRIE01".toByteArray(Charsets.US_ASCII)

    const val DEFAULT_MORAN_CUSTOM_SCHEMA_YAML: String =
        "# 由小企鹅 (魔然滑行) 自动生成，将魔然设为默认方案\n" +
            "patch:\n" +
            "  schema_list:\n" +
            "    - schema: moran\n"

    const val MOBILE_MORAN_CUSTOM_YAML: String =
        "# 手机端专属 moran.custom.yaml（由小企鹅魔然滑行生成）\n" +
            "patch:\n" +
            "  \"moran/enable_quick_code_hint\": false\n" +
            "  \"moran/quick_code_indicator\": \"\"\n" +
            "  \"moran/quick_code_hint_indicator\": \"\"\n" +
            "  \"moran/enable_aux_hint\": false\n" +
            "  \"moran/ijrq/show_hint\": false\n" +
            "  \"moran/enable_word_filter\": true\n" +
            "  \"moran/word_filter_match_indicator\": \"\"\n" +
            "  \"moran/ijrq/enable_word\": true\n" +
            "  \"moran/pin/panacea/freestyle\": true\n"

    /**
     * 按文件名自动分流导入：
     *   - `.zip`  -> 魔然 / Rime 方案压缩包，解压至 rimeDir
     *   - `.gram` -> 万象 / Rime 语法语言模型，拷入 rimeDir/<原名>
     *   - `.onnx` -> 端侧滑行模型，拷入 swipeDir/model.onnx
     *   - `.bin`  -> 校验 MRTRIE01 魔数，自动区分中文树 moran_trie.bin / 英文树 en_trie.bin
     */
    fun importFromTempFile(
        displayName: String,
        tempFile: File,
        rimeDir: File,
        swipeDir: File
    ): ImportResult {
        val cleanName = displayName.substringAfterLast('/').substringAfterLast('\\').trim()
        val lower = cleanName.lowercase(Locale.US)
        return when {
            lower.endsWith(".zip") -> importMoranZipFile(tempFile, rimeDir)
            lower.endsWith(".gram") -> importGramFile(cleanName, tempFile, rimeDir)
            lower.endsWith(".onnx") -> importOnnxFile(tempFile, swipeDir)
            lower.endsWith(".bin") -> importTrieFile(cleanName, tempFile, swipeDir)
            else -> throw IllegalArgumentException(
                "Unsupported file format: $cleanName (expected .zip / .gram / .onnx / .bin)"
            )
        }
    }

    fun copyStreamToTemp(input: InputStream, cacheDir: File, suffix: String = ".tmp"): File {
        cacheDir.mkdirs()
        val out = File.createTempFile("moran_import_", suffix, cacheDir)
        try {
            out.outputStream().use { os ->
                input.copyTo(os, bufferSize = 64 * 1024)
            }
            return out
        } catch (t: Throwable) {
            out.delete()
            throw t
        }
    }

    /**
     * 智能导入魔然 / Rime `.zip` 方案包（双遍扫描剥离多余顶层目录 + Zip Slip 路径防护 + 自动过滤小狼毫专属文件）。
     */
    fun importMoranZipFile(zipFile: File, rimeDir: File): ImportResult {
        rimeDir.mkdirs()
        val rimeCanonical = rimeDir.canonicalPath
        var imported = 0
        var skipped = 0
        var hasMoranSchema = false

        // 使用两遍纯流式 ZipInputStream：兼容 Android ART 下含重名条目或非标 CEN 头的第三方压缩包
        val rawNames = ArrayList<String>(128)
        ZipInputStream(BufferedInputStream(FileInputStream(zipFile), 64 * 1024)).use { zis ->
            while (true) {
                val e = zis.nextEntry ?: break
                if (!e.isDirectory) {
                    val norm = normalizeZipPath(e.name)
                    if (norm != null && !norm.startsWith("__MACOSX/", ignoreCase = true)) {
                        rawNames.add(norm)
                    }
                }
                zis.closeEntry()
            }
        }
        if (rawNames.isEmpty()) {
            throw IllegalArgumentException("Zip archive contains no valid files")
        }

        val stripPrefix = detectCommonRootPrefix(rawNames)

        ZipInputStream(BufferedInputStream(FileInputStream(zipFile), 64 * 1024)).use { zis ->
            while (true) {
                val e = zis.nextEntry ?: break
                try {
                    if (e.isDirectory) continue
                    val norm = normalizeZipPath(e.name)
                    if (norm == null) {
                        skipped++
                        continue
                    }
                    if (stripPrefix.isNotEmpty() && !norm.startsWith(stripPrefix)) {
                        skipped++
                        continue
                    }
                    val rel = if (stripPrefix.isNotEmpty()) norm.removePrefix(stripPrefix) else norm
                    if (rel.isEmpty() || !shouldIncludeRimeEntry(rel)) {
                        skipped++
                        continue
                    }

                    val outFile = File(rimeDir, rel)
                    val outCanonical = outFile.canonicalPath
                    if (outCanonical != rimeCanonical && !outCanonical.startsWith(rimeCanonical + File.separator)) {
                        skipped++
                        continue
                    }
                    outFile.parentFile?.mkdirs()
                    if (outFile.exists()) {
                        outFile.delete()
                    }
                    outFile.outputStream().use { os ->
                        zis.copyTo(os, bufferSize = 64 * 1024)
                    }
                    if (rel.equals("moran.schema.yaml", ignoreCase = true)) {
                        hasMoranSchema = true
                    }
                    imported++
                } finally {
                    zis.closeEntry()
                }
            }
        }

        if (imported == 0) {
            throw IllegalArgumentException("No valid Rime/Moran files found in zip archive")
        }

        val moranSchemaFile = File(rimeDir, "moran.schema.yaml")
        if (moranSchemaFile.isFile) {
            hasMoranSchema = true
        }
        var wroteDefaultCustom = false
        val defaultCustom = File(rimeDir, "default.custom.yaml")
        if (hasMoranSchema && !defaultCustom.isFile) {
            defaultCustom.writeText(DEFAULT_MORAN_CUSTOM_SCHEMA_YAML, Charsets.UTF_8)
            wroteDefaultCustom = true
        }
        clearRimeBuildCache(rimeDir)

        return ImportResult(
            kind = ImportKind.MORAN_ZIP,
            importedFiles = imported,
            skippedFiles = skipped,
            targetFileName = "data/rime/",
            wroteDefaultCustom = wroteDefaultCustom,
            hasMoranSchema = hasMoranSchema
        )
    }

    fun importGramFile(cleanName: String, srcFile: File, rimeDir: File): ImportResult {
        if (srcFile.length() < 1024L) {
            throw IllegalArgumentException("Grammar model file is too small: ${srcFile.length()} B")
        }
        if (cleanName.contains("..") || cleanName.contains('/') || cleanName.contains('\\')) {
            throw IllegalArgumentException("Invalid grammar file name: $cleanName")
        }
        rimeDir.mkdirs()
        val dst = File(rimeDir, cleanName)
        atomicCopyFile(srcFile, dst)
        clearRimeBuildCache(rimeDir)
        return ImportResult(
            kind = ImportKind.GRAM_MODEL,
            importedFiles = 1,
            skippedFiles = 0,
            targetFileName = cleanName
        )
    }

    fun importOnnxFile(srcFile: File, swipeDir: File): ImportResult {
        if (srcFile.length() < 100_000L) {
            throw IllegalArgumentException("ONNX model file is too small: ${srcFile.length()} B")
        }
        swipeDir.mkdirs()
        val dst = File(swipeDir, "model.onnx")
        atomicCopyFile(srcFile, dst)
        return ImportResult(
            kind = ImportKind.ONNX_MODEL,
            importedFiles = 1,
            skippedFiles = 0,
            targetFileName = "model.onnx"
        )
    }

    fun importTrieFile(cleanName: String, srcFile: File, swipeDir: File): ImportResult {
        if (srcFile.length() < 64L) {
            throw IllegalArgumentException("Trie file is too small: ${srcFile.length()} B")
        }
        val header = ByteArray(60)
        srcFile.inputStream().use { ins ->
            var read = 0
            while (read < header.size) {
                val n = ins.read(header, read, header.size - read)
                if (n < 0) break
                read += n
            }
            if (read < header.size) {
                throw IllegalArgumentException("Incomplete MRTRIE01 header")
            }
        }
        for (i in TRIE_MAGIC.indices) {
            if (header[i] != TRIE_MAGIC[i]) {
                throw IllegalArgumentException("Invalid trie magic (expected MRTRIE01)")
            }
        }
        // 通过加载检验文件完整性并区分中文魔然树（numSyllables > 0）与英文前缀树（numSyllables == 0）
        val bb = ByteBuffer.wrap(header).order(ByteOrder.LITTLE_ENDIAN)
        bb.position(8)
        val numNodes = bb.int
        val numEdges = bb.int
        val numCodes = bb.int
        if (numNodes <= 0 || numEdges <= 0 || numCodes <= 0) {
            throw IllegalArgumentException("Corrupted MRTRIE01 trie counts")
        }
        val isEnglish = runCatching {
            srcFile.inputStream().use { MoranBinaryTrie.load(it) }.numSyllables == 0
        }.getOrElse {
            cleanName.lowercase(Locale.US).contains("en")
        }
        swipeDir.mkdirs()
        val targetName = if (isEnglish) "en_trie.bin" else "moran_trie.bin"
        atomicCopyFile(srcFile, File(swipeDir, targetName))
        return ImportResult(
            kind = if (isEnglish) ImportKind.EN_TRIE else ImportKind.CN_TRIE,
            importedFiles = 1,
            skippedFiles = 0,
            targetFileName = targetName
        )
    }

    /**
     * 写入手机端推荐词辅与极简候选栏配置（若已有不同内容的 moran.custom.yaml，先自动备份为 moran.custom.yaml.bak）。
     * @return 若产生了备份文件则返回备份文件，否则返回 null。
     */
    fun applyMobileMoranCustomYaml(rimeDir: File): File? {
        rimeDir.mkdirs()
        val target = File(rimeDir, "moran.custom.yaml")
        var backup: File? = null
        if (target.isFile) {
            val existing = runCatching { target.readText(Charsets.UTF_8) }.getOrDefault("")
            if (existing.trim() != MOBILE_MORAN_CUSTOM_YAML.trim()) {
                val bak = File(rimeDir, "moran.custom.yaml.bak")
                target.copyTo(bak, overwrite = true)
                backup = bak
            }
        }
        target.writeText(MOBILE_MORAN_CUSTOM_YAML, Charsets.UTF_8)
        clearRimeBuildCache(rimeDir)
        return backup
    }

    fun clearRimeBuildCache(rimeDir: File) {
        val buildDir = File(rimeDir, "build")
        if (buildDir.isDirectory) {
            buildDir.deleteRecursively()
        }
    }

    internal fun detectCommonRootPrefix(paths: List<String>): String {
        // 优先定位 moran.schema.yaml 所在目录（兼容 rime-moran-main/、data/rime/、moran/ 等任意嵌套）
        val moranSchema = paths
            .filter { it.substringAfterLast('/').equals("moran.schema.yaml", ignoreCase = true) }
            .minByOrNull { it.count { ch -> ch == '/' } }
        if (moranSchema != null) {
            val idx = moranSchema.lastIndexOf('/')
            return if (idx >= 0) moranSchema.substring(0, idx + 1) else ""
        }
        // 其次定位任意 *.schema.yaml 或 default.custom.yaml 的最浅公共目录
        val schema = paths
            .filter {
                val fn = it.substringAfterLast('/').lowercase(Locale.US)
                fn.endsWith(".schema.yaml") || fn == "default.custom.yaml"
            }
            .minByOrNull { it.count { ch -> ch == '/' } }
        if (schema != null) {
            val idx = schema.lastIndexOf('/')
            return if (idx >= 0) schema.substring(0, idx + 1) else ""
        }
        // 否则若所有文件共用同一顶层目录，则剥离该单层顶目录
        val topDirs = paths.mapNotNull { p ->
            val slash = p.indexOf('/')
            if (slash > 0) p.substring(0, slash + 1) else null
        }.toSet()
        return if (topDirs.size == 1 && paths.all { it.startsWith(topDirs.first()) }) topDirs.first() else ""
    }

    internal fun shouldIncludeRimeEntry(relPath: String): Boolean {
        val parts = relPath.split('/').filter { it.isNotEmpty() }
        if (parts.isEmpty()) return false
        for (seg in parts) {
            if (seg == "." || seg == "..") return false
        }
        val top = parts[0].lowercase(Locale.US)
        if (top in SKIP_DIRS || top.endsWith(".userdb")) return false
        val name = parts.last().lowercase(Locale.US)
        if (name in SKIP_EXACT) return false
        if (name.startsWith("weasel")) return false
        if (name.contains(".202")) return false
        if (SKIP_SUFFIXES.any { name.endsWith(it) }) return false
        return true
    }

    private fun normalizeZipPath(raw: String): String? {
        val s = raw.replace('\\', '/').trimStart('/')
        if (s.isEmpty()) return null
        val parts = s.split('/')
        if (parts.any { it.isEmpty() || it == "." || it == ".." }) return null
        return parts.joinToString("/")
    }

    private fun atomicCopyFile(src: File, dst: File) {
        val tmp = File(dst.parentFile, "${dst.name}.tmp")
        src.inputStream().use { ins ->
            tmp.outputStream().use { os ->
                ins.copyTo(os, bufferSize = 64 * 1024)
            }
        }
        if (dst.exists() && !dst.delete()) {
            tmp.copyTo(dst, overwrite = true)
            tmp.delete()
        } else if (!tmp.renameTo(dst)) {
            tmp.copyTo(dst, overwrite = true)
            tmp.delete()
        }
    }
}
