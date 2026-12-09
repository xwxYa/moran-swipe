/*
 * SPDX-License-Identifier: LGPL-2.1-or-later
 * MoranSwipe M4-A — 动态按键热区强度偏好枚举
 */
package org.fcitx.fcitx5.android.input.keyboard

import org.fcitx.fcitx5.android.R
import org.fcitx.fcitx5.android.data.prefs.ManagedPreferenceEnum
import org.fcitx.fcitx5.android.input.moran.TapHeatmapStrength

enum class TapHeatmapMode(
    override val stringRes: Int,
    val strength: TapHeatmapStrength
) : ManagedPreferenceEnum {
    Off(R.string.tap_heatmap_off, TapHeatmapStrength.Off),
    Light(R.string.tap_heatmap_light, TapHeatmapStrength.Light),
    Standard(R.string.tap_heatmap_standard, TapHeatmapStrength.Standard),
    Strong(R.string.tap_heatmap_strong, TapHeatmapStrength.Strong)
}
