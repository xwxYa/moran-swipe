/*
 * SPDX-License-Identifier: LGPL-2.1-or-later
 * Regression tests ensuring streaming voice partial + final commit keeps CursorTracker
 * aligned so backspace swipe-to-delete never gets stuck past the real text end.
 */
package org.fcitx.fcitx5.android.link

import org.fcitx.fcitx5.android.input.cursor.CursorRange
import org.fcitx.fcitx5.android.input.cursor.CursorTracker
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.max

class AsrkbVoiceComposingSelectionTest {

    private class FakeVoiceEditor(initialText: String = "") {
        val text = StringBuilder(initialText)
        val selection = CursorTracker().apply { resetTo(initialText.length, initialText.length) }
        val composing = CursorRange()
        var realSelStart = initialText.length
        var realSelEnd = initialText.length
        var realCompStart = -1
        var realCompEnd = -1

        fun setExternalComposingText(partial: String) {
            val last = selection.latest
            if (partial.isEmpty()) {
                if (composing.isEmpty()) {
                    selection.predict(last.start)
                } else {
                    selection.predict(composing.start)
                    composing.clear()
                }
                applyRealComposing("")
            } else {
                val start = if (composing.isEmpty()) last.start else composing.start
                composing.update(start, start + partial.length)
                selection.predict(composing.end)
                applyRealComposing(partial)
            }
        }

        fun commitExternalComposingText(finalText: String) {
            if (finalText.isEmpty()) {
                setExternalComposingText("")
                return
            }
            val start = if (composing.isEmpty()) selection.latest.start else composing.start
            composing.clear()
            selection.predict(start + finalText.length)
            applyRealCommit(finalText)
        }

        fun applySelectionOffset(offsetStart: Int, offsetEnd: Int = 0) {
            val last = selection.latest
            val start = max(last.start + offsetStart, 0)
            val end = max(last.end + offsetEnd, 0)
            if (start > end) return
            selection.predict(start, end)
            val clampedStart = start.coerceIn(0, text.length)
            val clampedEnd = end.coerceIn(0, text.length)
            if (clampedStart != realSelStart || clampedEnd != realSelEnd) {
                realSelStart = clampedStart
                realSelEnd = clampedEnd
                selection.consume(realSelStart, realSelEnd)
            }
        }

        fun deleteSelection() {
            val last = selection.latest
            if (last.isEmpty()) return
            selection.predict(last.start)
            val s = realSelStart.coerceIn(0, text.length)
            val e = realSelEnd.coerceIn(s, text.length)
            text.delete(s, e)
            realSelStart = s
            realSelEnd = s
            selection.consume(realSelStart, realSelEnd)
        }

        private fun applyRealComposing(partial: String) {
            val replaceStart = if (realCompStart >= 0) realCompStart else realSelStart
            val replaceEnd = if (realCompEnd >= 0) realCompEnd else realSelEnd
            text.replace(replaceStart, replaceEnd, partial)
            val newCursor = replaceStart + partial.length
            if (partial.isEmpty()) {
                realCompStart = -1
                realCompEnd = -1
            } else {
                realCompStart = replaceStart
                realCompEnd = newCursor
            }
            val moved = newCursor != realSelStart || newCursor != realSelEnd
            realSelStart = newCursor
            realSelEnd = newCursor
            if (moved) {
                selection.consume(realSelStart, realSelEnd)
            }
        }

        private fun applyRealCommit(finalText: String) {
            val replaceStart = if (realCompStart >= 0) realCompStart else realSelStart
            val replaceEnd = if (realCompEnd >= 0) realCompEnd else realSelEnd
            text.replace(replaceStart, replaceEnd, finalText)
            realCompStart = -1
            realCompEnd = -1
            val newCursor = replaceStart + finalText.length
            val moved = newCursor != realSelStart || newCursor != realSelEnd
            realSelStart = newCursor
            realSelEnd = newCursor
            // Matches Android behavior: no selection change callback when cursor stays at same offset
            if (moved) {
                selection.consume(realSelStart, realSelEnd)
            }
        }
    }

    @Test
    fun sameLengthStreamingPartialThenFinalAllowsImmediateBackspaceSwipeDelete() {
        val editor = FakeVoiceEditor("前缀")
        editor.setExternalComposingText("今天")
        editor.setExternalComposingText("今天天气真好")
        editor.commitExternalComposingText("今天天气真好")

        assertEquals("前缀今天天气真好", editor.text.toString())
        assertEquals(8, editor.selection.latest.start)
        assertEquals(8, editor.selection.latest.end)

        editor.applySelectionOffset(-2, 0)
        assertEquals(6, editor.realSelStart)
        assertEquals(8, editor.realSelEnd)

        editor.deleteSelection()
        assertEquals("前缀今天天气", editor.text.toString())
        assertEquals(6, editor.selection.latest.start)
    }

    @Test
    fun llmPolishedShorterFinalKeepsCursorAlignedForBackspaceSwipe() {
        val editor = FakeVoiceEditor()
        editor.setExternalComposingText("嗯那个今天天气真的是特别好啊")
        editor.commitExternalComposingText("今天天气很好。")

        assertEquals("今天天气很好。", editor.text.toString())
        assertEquals(7, editor.selection.latest.start)
        assertEquals(7, editor.selection.latest.end)

        editor.applySelectionOffset(-3, 0)
        assertEquals(4, editor.realSelStart)
        assertEquals(7, editor.realSelEnd)

        editor.deleteSelection()
        assertEquals("今天天气", editor.text.toString())
    }

    @Test
    fun canceledPartialCleansComposingAndRestoresCursor() {
        val editor = FakeVoiceEditor("你好")
        editor.setExternalComposingText("测试一下")
        editor.setExternalComposingText("")

        assertEquals("你好", editor.text.toString())
        assertTrue(editor.composing.isEmpty())
        assertEquals(2, editor.selection.latest.start)

        editor.applySelectionOffset(-1, 0)
        editor.deleteSelection()
        assertEquals("你", editor.text.toString())
    }

    @Test
    fun nonStreamingFinalCommitAllowsImmediateBackspaceSwipeDelete() {
        val editor = FakeVoiceEditor("开头")
        editor.commitExternalComposingText("直接上屏")

        assertEquals("开头直接上屏", editor.text.toString())
        assertEquals(6, editor.selection.latest.start)

        editor.applySelectionOffset(-4, 0)
        editor.deleteSelection()
        assertEquals("开头", editor.text.toString())
    }
}
