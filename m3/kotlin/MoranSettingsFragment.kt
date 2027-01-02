/*
 * SPDX-License-Identifier: LGPL-2.1-or-later
 * MoranSwipe — 魔然滑行、单手布局、防误触、本地数据与说点啥联动独立分组设置页
 */
package org.fcitx.fcitx5.android.input.moran

import android.content.Intent
import android.content.SharedPreferences
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import androidx.appcompat.app.AlertDialog
import androidx.preference.Preference
import androidx.preference.PreferenceCategory
import androidx.preference.PreferenceManager
import androidx.preference.PreferenceScreen
import androidx.preference.SwitchPreferenceCompat
import org.fcitx.fcitx5.android.FcitxApplication
import org.fcitx.fcitx5.android.R
import org.fcitx.fcitx5.android.data.prefs.AppPrefs
import org.fcitx.fcitx5.android.data.prefs.ManagedPreferenceFragment
import org.fcitx.fcitx5.android.input.keyboard.SpaceLongPressBehavior
import org.fcitx.fcitx5.android.link.ASRKB_CLIPBOARD_SYNC_ENABLED_KEY
import org.fcitx.fcitx5.android.link.ASRKB_CLIPBOARD_SYNC_STATUS_KEY
import org.fcitx.fcitx5.android.link.AsrkbClipboardSyncPhase
import org.fcitx.fcitx5.android.link.AsrkbClipboardSyncStatus
import org.fcitx.fcitx5.android.utils.toast

class MoranSettingsFragment : ManagedPreferenceFragment(AppPrefs.getInstance().keyboard) {

    private var bibiAppPref: Preference? = null
    private var bibiVoiceShortcutPref: SwitchPreferenceCompat? = null
    private var bibiTapToStopPref: Preference? = null
    private var bibiDuckMediaPref: Preference? = null
    private var bibiClipboardStatusPref: Preference? = null

    private val bibiPrefsListener =
        SharedPreferences.OnSharedPreferenceChangeListener { _, key ->
            if (key == ASRKB_CLIPBOARD_SYNC_ENABLED_KEY || key == ASRKB_CLIPBOARD_SYNC_STATUS_KEY) {
                refreshBibiClipboardStatus()
            } else if (key == "space_long_press_behavior") {
                refreshBibiVoiceShortcut()
            }
        }

    companion object {
        private const val BIBI_GITHUB_URL = "https://github.com/BryceWG/BiBi-Keyboard"
        private val BIBI_PACKAGES = listOf(
            "com.brycewg.asrkb.pro" to "Pro",
            "com.brycewg.asrkb" to "OSS",
        )

        private val GLIDE_KEYS = listOf(
            "moran_swipe_enabled",
            "moran_live_preview_enabled",
            "moran_open_syllable_enabled",
            "moran_grammar_rerank_enabled",
            "moran_english_swipe_enabled",
            "moran_mixed_english_swipe_enabled",
            "moran_personal_adapt_enabled",
            "swipe_trail_style",
        )

        private val ONE_HANDED_KEYS = listOf(
            "one_handed_mode",
            "one_handed_width_percent",
            "one_handed_horizontal_bias",
            "one_handed_mode_landscape",
            "one_handed_width_percent_landscape",
            "one_handed_horizontal_bias_landscape",
        )

        private val TAP_KEYS = listOf(
            "tap_heatmap_mode",
            "broken_code_mode",
            "tap_adaptive_bias_enabled",
            "tap_debug_overlay_enabled",
        )

        private val DATA_SWITCH_KEYS = listOf(
            "moran_telemetry_enabled",
        )

        private val BIBI_SWITCH_KEYS = listOf(
            "voice_input_tap_to_stop",
            "asrkb_duck_media_on_record",
            ASRKB_CLIPBOARD_SYNC_ENABLED_KEY,
        )

        private val LEGACY_ACTION_SWITCH_KEYS = listOf(
            "moran_personal_lexicon_clear",
            "tap_adaptive_bias_reset",
            "moran_telemetry_clear",
        )

        /** 全部归属魔然专属设置页的偏好 key，供原版「虚拟键盘」页面剔除，避免重复与散落。 */
        val ALL_OWNED_KEYS: Set<String> = (
            GLIDE_KEYS + ONE_HANDED_KEYS + TAP_KEYS + DATA_SWITCH_KEYS + BIBI_SWITCH_KEYS + LEGACY_ACTION_SWITCH_KEYS
        ).toSet()
    }

    override fun onPreferenceUiCreated(screen: PreferenceScreen) {
        val ctx = requireContext()
        val byKey = LinkedHashMap<String, Preference>(screen.preferenceCount)
        for (i in 0 until screen.preferenceCount) {
            val pref = screen.getPreference(i)
            val key = pref.key
            if (!key.isNullOrEmpty()) {
                byKey[key] = pref
            }
        }
        screen.removeAll()

        fun addGroup(titleRes: Int, keys: List<String>): PreferenceCategory {
            val cat = PreferenceCategory(ctx).apply {
                setTitle(titleRes)
                isIconSpaceReserved = false
            }
            screen.addPreference(cat)
            var ord = 0
            for (k in keys) {
                byKey[k]?.let { pref ->
                    pref.order = ord++
                    pref.isIconSpaceReserved = false
                    cat.addPreference(pref)
                }
            }
            return cat
        }

        addGroup(R.string.moran_cat_glide, GLIDE_KEYS)
        addGroup(R.string.moran_cat_one_handed, ONE_HANDED_KEYS)
        addGroup(R.string.moran_cat_tap, TAP_KEYS)
        val dataCat = addGroup(R.string.moran_cat_data, DATA_SWITCH_KEYS)

        // 三个清理/重置项统一做成正经可点击条目 + 二次确认弹窗，彻底告别假开关
        var actionOrd = DATA_SWITCH_KEYS.size
        fun addConfirmAction(
            key: String,
            titleRes: Int,
            summaryRes: Int,
            confirmMsgRes: Int,
            onConfirmed: () -> Unit
        ) {
            val actionPref = Preference(ctx).apply {
                this.key = key
                this.order = actionOrd++
                setTitle(titleRes)
                setSummary(summaryRes)
                isIconSpaceReserved = false
                setOnPreferenceClickListener {
                    AlertDialog.Builder(ctx)
                        .setTitle(titleRes)
                        .setMessage(confirmMsgRes)
                        .setPositiveButton(android.R.string.ok) { _, _ -> onConfirmed() }
                        .setNegativeButton(android.R.string.cancel, null)
                        .show()
                    true
                }
            }
            dataCat.addPreference(actionPref)
        }

        addConfirmAction(
            key = "moran_action_clear_lexicon",
            titleRes = R.string.moran_personal_lexicon_clear,
            summaryRes = R.string.moran_personal_lexicon_clear_summary,
            confirmMsgRes = R.string.moran_personal_lexicon_clear_confirm
        ) {
            MoranOnnxEngine.getInstance(ctx).clearPersonalLexicon()
            ctx.toast(getString(R.string.moran_personal_lexicon_cleared_toast))
        }

        addConfirmAction(
            key = "moran_action_reset_thumb_offset",
            titleRes = R.string.tap_adaptive_bias_reset,
            summaryRes = R.string.tap_adaptive_bias_reset_summary,
            confirmMsgRes = R.string.tap_adaptive_bias_reset_confirm
        ) {
            MoranOnnxEngine.getInstance(ctx).resetAdaptiveTapBias()
            ctx.toast(getString(R.string.tap_adaptive_bias_reset_toast))
        }

        addConfirmAction(
            key = "moran_action_clear_telemetry",
            titleRes = R.string.moran_telemetry_clear,
            summaryRes = R.string.moran_telemetry_clear_summary,
            confirmMsgRes = R.string.moran_telemetry_clear_confirm
        ) {
            MoranTelemetryRecorder.getInstance(ctx).clearAllFilesAsync { deleted ->
                activity?.runOnUiThread {
                    ctx.toast(getString(R.string.moran_telemetry_cleared_toast, deleted))
                }
            }
        }

        // 第五分组：扩展联动（说点啥 BiBi Keyboard），出厂默认静默关闭
        val bibiCat = PreferenceCategory(ctx).apply {
            setTitle(R.string.moran_cat_bibi)
            isIconSpaceReserved = false
        }
        screen.addPreference(bibiCat)

        var bibiOrd = 0
        val appPref = Preference(ctx).apply {
            key = "moran_bibi_app_status"
            order = bibiOrd++
            setTitle(R.string.moran_bibi_app_title)
            isIconSpaceReserved = false
        }
        bibiCat.addPreference(appPref)
        bibiAppPref = appPref

        val voiceShortcut = SwitchPreferenceCompat(ctx).apply {
            key = "moran_bibi_voice_shortcut"
            order = bibiOrd++
            isPersistent = false
            setTitle(R.string.moran_bibi_voice_shortcut)
            setSummary(R.string.moran_bibi_voice_shortcut_summary)
            isIconSpaceReserved = false
            setOnPreferenceChangeListener { _, newValue ->
                val enable = newValue as? Boolean ?: false
                val pref = AppPrefs.getInstance().keyboard.spaceKeyLongPressBehavior
                if (enable) {
                    pref.setValue(SpaceLongPressBehavior.VoiceInput)
                } else if (pref.getValue() == SpaceLongPressBehavior.VoiceInput) {
                    pref.setValue(SpaceLongPressBehavior.None)
                }
                refreshBibiVoiceShortcut()
                true
            }
        }
        bibiCat.addPreference(voiceShortcut)
        bibiVoiceShortcutPref = voiceShortcut

        bibiTapToStopPref = byKey["voice_input_tap_to_stop"]?.also { pref ->
            pref.order = bibiOrd++
            pref.isIconSpaceReserved = false
            bibiCat.addPreference(pref)
        }
        bibiDuckMediaPref = byKey["asrkb_duck_media_on_record"]?.also { pref ->
            pref.order = bibiOrd++
            pref.isIconSpaceReserved = false
            bibiCat.addPreference(pref)
        }
        byKey[ASRKB_CLIPBOARD_SYNC_ENABLED_KEY]?.also { pref ->
            pref.order = bibiOrd++
            pref.isIconSpaceReserved = false
            bibiCat.addPreference(pref)
        }

        val clipStatusPref = Preference(ctx).apply {
            key = "moran_bibi_clipboard_status"
            order = bibiOrd++
            isIconSpaceReserved = false
            isSelectable = false
            setTitle(R.string.asrkb_clipboard_sync_status)
        }
        bibiCat.addPreference(clipStatusPref)
        bibiClipboardStatusPref = clipStatusPref

        refreshBibiAppStatus()
        refreshBibiVoiceShortcut()
        refreshBibiClipboardStatus()
    }

    override fun onStart() {
        super.onStart()
        directBootPrefs().registerOnSharedPreferenceChangeListener(bibiPrefsListener)
        refreshBibiAppStatus()
        refreshBibiVoiceShortcut()
        refreshBibiClipboardStatus()
    }

    override fun onResume() {
        super.onResume()
        refreshBibiAppStatus()
        refreshBibiVoiceShortcut()
        refreshBibiClipboardStatus()
    }

    override fun onStop() {
        directBootPrefs().unregisterOnSharedPreferenceChangeListener(bibiPrefsListener)
        super.onStop()
    }

    private fun directBootPrefs(): SharedPreferences {
        val ctx = runCatching { FcitxApplication.getInstance().directBootAwareContext }
            .getOrDefault(requireContext())
        return PreferenceManager.getDefaultSharedPreferences(ctx)
    }

    private fun findInstalledBibi(): Triple<String, String, String>? {
        val pm = requireContext().packageManager
        for ((pkg, label) in BIBI_PACKAGES) {
            val info = runCatching {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                    pm.getPackageInfo(pkg, PackageManager.PackageInfoFlags.of(0))
                } else {
                    @Suppress("DEPRECATION")
                    pm.getPackageInfo(pkg, 0)
                }
            }.getOrNull()
            if (info != null) {
                return Triple(pkg, label, info.versionName ?: "")
            }
        }
        return null
    }

    private fun refreshBibiAppStatus() {
        val pref = bibiAppPref ?: return
        val ctx = context ?: return
        val installed = findInstalledBibi()
        if (installed != null) {
            val (pkg, label, ver) = installed
            val displayLabel = if (label == "OSS") getString(R.string.moran_bibi_edition_oss) else label
            val verText = if (ver.isNotBlank()) "v$ver" else ""
            pref.summary = getString(R.string.moran_bibi_app_installed, displayLabel, verText)
            pref.setOnPreferenceClickListener {
                runCatching {
                    val launch = ctx.packageManager.getLaunchIntentForPackage(pkg)
                    if (launch != null) {
                        startActivity(launch)
                    } else {
                        startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(BIBI_GITHUB_URL)))
                    }
                }
                true
            }
        } else {
            pref.summary = getString(R.string.moran_bibi_app_not_installed)
            pref.setOnPreferenceClickListener {
                runCatching {
                    startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(BIBI_GITHUB_URL)))
                }
                true
            }
        }
    }

    private fun refreshBibiVoiceShortcut() {
        val voiceEnabled =
            AppPrefs.getInstance().keyboard.spaceKeyLongPressBehavior.getValue() == SpaceLongPressBehavior.VoiceInput
        bibiVoiceShortcutPref?.isChecked = voiceEnabled
        bibiTapToStopPref?.isEnabled = voiceEnabled
        bibiDuckMediaPref?.isEnabled = voiceEnabled
    }

    private fun refreshBibiClipboardStatus() {
        val pref = bibiClipboardStatusPref ?: return
        if (!isAdded) return
        val prefs = directBootPrefs()
        if (!prefs.getBoolean(ASRKB_CLIPBOARD_SYNC_ENABLED_KEY, false)) {
            pref.setSummary(R.string.asrkb_clipboard_sync_status_disabled)
            return
        }
        val status = AsrkbClipboardSyncStatus.decode(
            prefs.getString(ASRKB_CLIPBOARD_SYNC_STATUS_KEY, null)
        )
        val displayDetail = if (status.detail == "OSS") {
            getString(R.string.moran_bibi_edition_oss)
        } else {
            status.detail
        }
        pref.summary = when (status.phase) {
            AsrkbClipboardSyncPhase.STOPPED,
            AsrkbClipboardSyncPhase.DISABLED -> getString(R.string.asrkb_clipboard_sync_status_stopped)
            AsrkbClipboardSyncPhase.WAITING -> getString(R.string.asrkb_clipboard_sync_status_waiting)
            AsrkbClipboardSyncPhase.CONNECTING -> getString(R.string.asrkb_clipboard_sync_status_connecting)
            AsrkbClipboardSyncPhase.RECONNECTING -> getString(R.string.asrkb_clipboard_sync_status_reconnecting)
            AsrkbClipboardSyncPhase.CONNECTED ->
                getString(R.string.asrkb_clipboard_sync_status_connected, displayDetail)
            AsrkbClipboardSyncPhase.OBSERVING ->
                getString(R.string.asrkb_clipboard_sync_status_observing, displayDetail)
            AsrkbClipboardSyncPhase.ERROR ->
                getString(R.string.asrkb_clipboard_sync_status_error, status.detail)
        }
    }
}
