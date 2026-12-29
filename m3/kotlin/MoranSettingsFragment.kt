/*
 * SPDX-License-Identifier: LGPL-2.1-or-later
 * MoranSwipe — 魔然滑行、单手布局、防误触与本地数据独立分组设置页
 */
package org.fcitx.fcitx5.android.input.moran

import androidx.appcompat.app.AlertDialog
import androidx.preference.Preference
import androidx.preference.PreferenceCategory
import androidx.preference.PreferenceScreen
import org.fcitx.fcitx5.android.R
import org.fcitx.fcitx5.android.data.prefs.AppPrefs
import org.fcitx.fcitx5.android.data.prefs.ManagedPreferenceFragment
import org.fcitx.fcitx5.android.utils.toast

class MoranSettingsFragment : ManagedPreferenceFragment(AppPrefs.getInstance().keyboard) {

    companion object {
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

        private val LEGACY_ACTION_SWITCH_KEYS = listOf(
            "moran_personal_lexicon_clear",
            "tap_adaptive_bias_reset",
            "moran_telemetry_clear",
        )

        /** 全部归属魔然专属设置页的偏好 key，供原版「虚拟键盘」页面剔除，避免重复与散落。 */
        val ALL_OWNED_KEYS: Set<String> = (
            GLIDE_KEYS + ONE_HANDED_KEYS + TAP_KEYS + DATA_SWITCH_KEYS + LEGACY_ACTION_SWITCH_KEYS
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
    }
}
