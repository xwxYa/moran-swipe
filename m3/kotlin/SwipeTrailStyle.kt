/*
 * SPDX-License-Identifier: LGPL-2.1-or-later
 * MoranSwipe M3 — 滑行轨迹视觉风格枚举
 */
package org.fcitx.fcitx5.android.input.keyboard

import org.fcitx.fcitx5.android.R
import org.fcitx.fcitx5.android.data.prefs.ManagedPreferenceEnum

enum class SwipeTrailStyle(override val stringRes: Int) : ManagedPreferenceEnum {
    ThemeRibbon(R.string.swipe_trail_theme_ribbon),
    Ink(R.string.swipe_trail_ink),
    Aurora(R.string.swipe_trail_aurora),
    Hidden(R.string.swipe_trail_hidden)
}
