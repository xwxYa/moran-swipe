/*
 * SPDX-License-Identifier: LGPL-2.1-or-later
 * MoranSwipe M3 — 非对称单手键盘布局模式
 */
package org.fcitx.fcitx5.android.input.keyboard

import org.fcitx.fcitx5.android.R
import org.fcitx.fcitx5.android.data.prefs.ManagedPreferenceEnum

enum class OneHandedMode(override val stringRes: Int) : ManagedPreferenceEnum {
    Off(R.string.one_handed_off),
    Right(R.string.one_handed_right),
    Left(R.string.one_handed_left)
}
