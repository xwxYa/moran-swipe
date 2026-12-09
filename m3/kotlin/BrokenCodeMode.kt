/*
 * SPDX-License-Identifier: LGPL-2.1-or-later
 * MoranSwipe M4-A — 智能断码纠错模式偏好枚举
 */
package org.fcitx.fcitx5.android.input.keyboard

import org.fcitx.fcitx5.android.R
import org.fcitx.fcitx5.android.data.prefs.ManagedPreferenceEnum
import org.fcitx.fcitx5.android.input.moran.BrokenCodeCorrectionMode

enum class BrokenCodeMode(
    override val stringRes: Int,
    val mode: BrokenCodeCorrectionMode
) : ManagedPreferenceEnum {
    Off(R.string.broken_code_off, BrokenCodeCorrectionMode.Off),
    ChipOnly(R.string.broken_code_chip_only, BrokenCodeCorrectionMode.ChipOnly),
    AutoCorrect(R.string.broken_code_auto_correct, BrokenCodeCorrectionMode.AutoCorrect)
}
