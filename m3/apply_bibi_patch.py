#!/usr/bin/env python3
"""将 BiBi Keyboard（说点啥）跨进程语音输入与剪贴板同步桥接幂等合入 Fcitx5-Android。

设计边界：
1. 物理隔离：所有新增桥接源码与单测独立存放于 `m3/bibi/`，不污染 `m3/kotlin/`。
2. 零联网红线：绝不引入 `INTERNET` 权限，且完好保留原版 `directBootAware="true"`。
3. 默认静默：语音联动与剪贴板同步出厂默认关闭，未开启时零后台连接与剪贴板读取。
4. 单手与滑行适配：语音浮层挂载在 `keyboardView` 内自动继承单手缩放，录音态硬锁滑行手势。
"""

from __future__ import annotations

import pathlib
import re
import shutil


def _patch_once(path: pathlib.Path, marker: str, target: str, replacement: str) -> str:
    txt = path.read_text(encoding="utf-8")
    if marker in txt:
        return f"SKIP (already patched): {path.name}"
    if target not in txt:
        raise RuntimeError(f"BiBi patch anchor not found in {path}:\n{target[:220]}")
    new_txt = txt.replace(target, replacement, 1)
    path.write_text(new_txt, encoding="utf-8", newline="\n")
    return f"PATCHED (BiBi): {path.name}"


def _upsert_strings(xml_path: pathlib.Path, entries: dict[str, str]) -> str:
    if not xml_path.exists():
        return f"SKIP (missing): {xml_path.parent.name}/{xml_path.name}"
    txt = xml_path.read_text(encoding="utf-8")
    new_txt = txt
    updated = 0
    inserted: list[str] = []
    for key, val in entries.items():
        line = f'    <string name="{key}">{val}</string>'
        pat = re.compile(rf'^[ \t]*<string name="{re.escape(key)}">[^<]*</string>[ \t]*$', re.M)
        if pat.search(new_txt):
            replaced = pat.sub(lambda _: line, new_txt, count=1)
            if replaced != new_txt:
                new_txt = replaced
                updated += 1
        else:
            inserted.append(line)
    if inserted:
        anchor = "</resources>"
        if anchor not in new_txt:
            raise RuntimeError(f"Anchor {anchor} not found in {xml_path}")
        new_txt = new_txt.replace(anchor, "\n".join(inserted) + "\n" + anchor, 1)
    if new_txt != txt:
        xml_path.write_text(new_txt, encoding="utf-8", newline="\n")
        return f"UPSERTED (BiBi) {xml_path.parent.name}/{xml_path.name} (updated={updated}, added={len(inserted)})"
    return f"SKIP (up-to-date): {xml_path.parent.name}/{xml_path.name}"


def _copy_tree(src_root: pathlib.Path, dst_root: pathlib.Path) -> int:
    count = 0
    if not src_root.is_dir():
        return 0
    for src in sorted(src_root.rglob("*")):
        if not src.is_file():
            continue
        rel = src.relative_to(src_root)
        dst = dst_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        count += 1
    return count


def apply_bibi_linkage(repo_dir: pathlib.Path, m3_root: pathlib.Path) -> None:
    bibi_root = m3_root / "bibi"
    if not bibi_root.is_dir():
        raise RuntimeError(f"Missing BiBi linkage directory: {bibi_root}")

    app_java = repo_dir / "app/src/main/java/org/fcitx/fcitx5/android"
    app_res = repo_dir / "app/src/main/res"

    # 1) 复制 m3/bibi/{java,res,test}
    n_java = _copy_tree(bibi_root / "java", repo_dir / "app/src/main/java")
    n_res = _copy_tree(bibi_root / "res", app_res)
    n_test = _copy_tree(bibi_root / "test", repo_dir / "app/src/test/java")
    print(f"COPIED BiBi bridge files: java={n_java}, res={n_res}, test={n_test}")

    # 2) proguard-rules.pro: 防止 R8 裁剪波形自定义 View 与枚举
    proguard_path = repo_dir / "app/proguard-rules.pro"
    proguard_marker = "-keep class jaygoo.widget.wlv.**"
    proguard_txt = proguard_path.read_text(encoding="utf-8") if proguard_path.exists() else ""
    if proguard_marker not in proguard_txt:
        proguard_path.write_text(
            proguard_txt
            + "\n# Keep BiBi Keyboard linkage custom views & enums from R8 stripping\n"
            + "-keep class jaygoo.widget.wlv.** { *; }\n"
            + "-keep class org.fcitx.fcitx5.android.input.voice.** { *; }\n"
            + "-keep enum org.fcitx.fcitx5.android.input.keyboard.SpaceLongPressBehavior { *; }\n",
            encoding="utf-8",
            newline="\n",
        )
        print("PATCHED (BiBi): proguard-rules.pro")
    else:
        print("SKIP (already patched): proguard-rules.pro (BiBi)")

    # 3) AndroidManifest.xml: 零 INTERNET、不碰 directBootAware="true"
    manifest_path = repo_dir / "app/src/main/AndroidManifest.xml"
    print(
        _patch_once(
            manifest_path,
            'android:name="com.brycewg.asrkb.EXTERNAL_SPEECH"',
            '    <uses-permission android:name="android.permission.POST_NOTIFICATIONS" />\n',
            '    <uses-permission android:name="android.permission.POST_NOTIFICATIONS" />\n'
            '    <uses-permission android:name="android.permission.RECORD_AUDIO" />\n'
            '    <uses-permission android:name="com.brycewg.asrkb.EXTERNAL_SPEECH" />\n'
            '    <uses-permission android:name="com.brycewg.asrkb.pro.EXTERNAL_SPEECH" />\n',
        )
    )
    print(
        _patch_once(
            manifest_path,
            '<package android:name="com.brycewg.asrkb" />',
            '        <intent>\n'
            '            <action android:name="android.view.InputMethod" />\n'
            '        </intent>\n',
            '        <intent>\n'
            '            <action android:name="android.view.InputMethod" />\n'
            '        </intent>\n'
            '        <package android:name="com.brycewg.asrkb" />\n'
            '        <package android:name="com.brycewg.asrkb.pro" />\n',
        )
    )
    print(
        _patch_once(
            manifest_path,
            'android:name=".link.MicPermissionActivity"',
            '        <service\n'
            '            android:name=".input.FcitxInputMethodService"\n',
            '        <activity\n'
            '            android:name=".link.MicPermissionActivity"\n'
            '            android:exported="false"\n'
            '            android:excludeFromRecents="true"\n'
            '            android:theme="@android:style/Theme.Translucent.NoTitleBar" />\n\n'
            '        <service\n'
            '            android:name=".input.FcitxInputMethodService"\n',
        )
    )

    # 4) strings.xml (en / zh-rCN / zh-rTW): 直白克制，无旧名/无内部黑话
    en_strings = {
        "moran_cat_bibi": "Extensions (BiBi Keyboard)",
        "moran_bibi_app_title": "BiBi Keyboard",
        "moran_bibi_edition_oss": "OSS",
        "moran_bibi_app_installed": "Installed %1$s %2$s · Tap to open settings",
        "moran_bibi_app_not_installed": "Not installed · Tap to download on GitHub (this IME stays offline)",
        "moran_bibi_voice_shortcut": "Long-press space for BiBi voice input",
        "moran_bibi_voice_shortcut_summary": "Hold the space key to dictate via BiBi Keyboard",
        "space_behavior_voice_input": "BiBi Keyboard voice input",
        "voice_input_tap_to_stop": "Tap space to stop voice input",
        "asrkb_duck_media_on_record": "Pause other media while recording",
        "asrkb_duck_media_on_record_summary": "Ask other apps to lower volume or pause playback while recording",
        "asrkb_clipboard_sync_enabled": "Enable BiBi clipboard sync",
        "asrkb_clipboard_sync_enabled_summary": "Bridge clipboard changes to BiBi Keyboard when active (also enable sync in BiBi)",
        "asrkb_clipboard_sync_status": "Clipboard sync status",
        "asrkb_clipboard_sync_status_disabled": "Disabled",
        "asrkb_clipboard_sync_status_stopped": "Keyboard inactive; open keyboard to connect",
        "asrkb_clipboard_sync_status_waiting": "Waiting for keyboard window",
        "asrkb_clipboard_sync_status_connecting": "Connecting to BiBi Keyboard…",
        "asrkb_clipboard_sync_status_reconnecting": "Connection lost; reconnecting…",
        "asrkb_clipboard_sync_status_connected": "Connected to %1$s; waiting for subscription",
        "asrkb_clipboard_sync_status_observing": "Connected to %1$s; syncing clipboard",
        "asrkb_clipboard_sync_status_error": "Last connection failed: %1$s",
        "asrkb_err_busy": "Voice service is busy. Please try again.",
        "asrkb_err_feature_disabled": "Enable External IME link in BiBi Keyboard first.",
        "asrkb_client_need_mic_permission": "Microphone permission is required for voice input.",
        "asrkb_err_audio_record_failed": "Failed to start recording. Microphone may be in use.",
        "asrkb_err_start_failed_with_code": "Failed to start voice session (code %1$d)",
        "asrkb_err_service_error_with_code": "Voice service error (code %1$d)",
        "asrkb_err_connect_failed": "Unable to connect to BiBi Keyboard service",
        "asrkb_err_service_not_found": "BiBi Keyboard not installed or service unavailable",
    }
    zh_cn_strings = {
        "moran_cat_bibi": "扩展联动（说点啥）",
        "moran_bibi_app_title": "说点啥 (BiBi Keyboard)",
        "moran_bibi_edition_oss": "开源版",
        "moran_bibi_app_installed": "已安装 %1$s %2$s，点击打开配置语音与剪贴板",
        "moran_bibi_app_not_installed": "未安装，点击前往 GitHub 下载（离线输入法本体不联网）",
        "moran_bibi_voice_shortcut": "长按空格启用说点啥语音",
        "moran_bibi_voice_shortcut_summary": "开启后长按空格键呼出说点啥录音并实时上屏",
        "space_behavior_voice_input": "说点啥语音输入",
        "voice_input_tap_to_stop": "点按空格结束语音输入",
        "asrkb_duck_media_on_record": "录音时暂停其他媒体",
        "asrkb_duck_media_on_record_summary": "语音录音时请求其他应用降低音量或暂停播放",
        "asrkb_clipboard_sync_enabled": "启用说点啥跨端剪贴板同步",
        "asrkb_clipboard_sync_enabled_summary": "键盘打开时桥接说点啥同步剪贴板，需同时在说点啥中开启同步",
        "asrkb_clipboard_sync_status": "剪贴板同步状态",
        "asrkb_clipboard_sync_status_disabled": "未开启",
        "asrkb_clipboard_sync_status_stopped": "键盘未运行，呼出键盘后自动连接",
        "asrkb_clipboard_sync_status_waiting": "等待键盘窗口显示",
        "asrkb_clipboard_sync_status_connecting": "正在连接说点啥…",
        "asrkb_clipboard_sync_status_reconnecting": "连接已断开，正在重连…",
        "asrkb_clipboard_sync_status_connected": "已连接 %1$s，等待同步订阅",
        "asrkb_clipboard_sync_status_observing": "已连接 %1$s，正在同步剪贴板",
        "asrkb_clipboard_sync_status_error": "最近一次连接失败：%1$s",
        "asrkb_err_busy": "语音服务正忙，请稍后再试",
        "asrkb_err_feature_disabled": "请先在说点啥中开启「允许外部输入法联动」",
        "asrkb_client_need_mic_permission": "语音输入需要麦克风权限",
        "asrkb_err_audio_record_failed": "无法启动录音，麦克风可能正被其他应用占用",
        "asrkb_err_start_failed_with_code": "启动语音会话失败（错误码 %1$d）",
        "asrkb_err_service_error_with_code": "语音服务错误（错误码 %1$d）",
        "asrkb_err_connect_failed": "无法连接说点啥语音服务",
        "asrkb_err_service_not_found": "未检测到说点啥 (BiBi Keyboard)，请先安装",
    }
    zh_tw_strings = {
        "moran_cat_bibi": "擴展聯動（說點啥）",
        "moran_bibi_app_title": "說點啥 (BiBi Keyboard)",
        "moran_bibi_edition_oss": "開源版",
        "moran_bibi_app_installed": "已安裝 %1$s %2$s，點擊開啟設定語音與剪貼簿",
        "moran_bibi_app_not_installed": "未安裝，點擊前往 GitHub 下載（離線輸入法本體不連網）",
        "moran_bibi_voice_shortcut": "長按空白鍵啟用說點啥語音",
        "moran_bibi_voice_shortcut_summary": "開啟後長按空白鍵呼出說點啥錄音並即時上屏",
        "space_behavior_voice_input": "說點啥語音輸入",
        "voice_input_tap_to_stop": "點按空白鍵結束語音輸入",
        "asrkb_duck_media_on_record": "錄音時暫停其他媒體",
        "asrkb_duck_media_on_record_summary": "語音錄音時要求其他應用程式降低音量或暫停播放",
        "asrkb_clipboard_sync_enabled": "啟用說點啥跨端剪貼簿同步",
        "asrkb_clipboard_sync_enabled_summary": "鍵盤開啟時橋接說點啥同步剪貼簿，需同時在說點啥中開啟同步",
        "asrkb_clipboard_sync_status": "剪貼簿同步狀態",
        "asrkb_clipboard_sync_status_disabled": "未開啟",
        "asrkb_clipboard_sync_status_stopped": "鍵盤未執行，呼出鍵盤後自動連線",
        "asrkb_clipboard_sync_status_waiting": "等待鍵盤視窗顯示",
        "asrkb_clipboard_sync_status_connecting": "正在連線說點啥…",
        "asrkb_clipboard_sync_status_reconnecting": "連線已中斷，正在重新連線…",
        "asrkb_clipboard_sync_status_connected": "已連線 %1$s，等待同步訂閱",
        "asrkb_clipboard_sync_status_observing": "已連線 %1$s，正在同步剪貼簿",
        "asrkb_clipboard_sync_status_error": "最近一次連線失敗：%1$s",
        "asrkb_err_busy": "語音服務忙碌中，請稍後再試",
        "asrkb_err_feature_disabled": "請先在說點啥中開啟「允許外部輸入法聯動」",
        "asrkb_client_need_mic_permission": "語音輸入需要麥克風權限",
        "asrkb_err_audio_record_failed": "無法啟動錄音，麥克風可能正被其他應用程式占用",
        "asrkb_err_start_failed_with_code": "啟動語音會話失敗（錯誤碼 %1$d）",
        "asrkb_err_service_error_with_code": "語音服務錯誤（錯誤碼 %1$d）",
        "asrkb_err_connect_failed": "無法連線說點啥語音服務",
        "asrkb_err_service_not_found": "未偵測到說點啥 (BiBi Keyboard)，請先安裝",
    }
    print(_upsert_strings(app_res / "values/strings.xml", en_strings))
    print(_upsert_strings(app_res / "values-zh-rCN/strings.xml", zh_cn_strings))
    print(_upsert_strings(app_res / "values-zh-rTW/strings.xml", zh_tw_strings))

    # 5) SpaceLongPressBehavior.kt
    space_behavior = app_java / "input/keyboard/SpaceLongPressBehavior.kt"
    print(
        _patch_once(
            space_behavior,
            "VoiceInput(R.string.space_behavior_voice_input)",
            "    ShowPicker(R.string.space_behavior_picker);\n",
            "    ShowPicker(R.string.space_behavior_picker),\n"
            "    VoiceInput(R.string.space_behavior_voice_input);\n",
        )
    )

    # 6) KeyAction.kt
    key_action = app_java / "input/keyboard/KeyAction.kt"
    print(
        _patch_once(
            key_action,
            "data object StopVoiceInputAction : KeyAction()",
            "    data object SpaceLongPressAction : KeyAction()\n}",
            "    data object SpaceLongPressAction : KeyAction()\n\n"
            "    data object StopVoiceInputAction : KeyAction()\n}",
        )
    )

    # 7) AppPrefs.kt: 三个 BiBi 偏好归入 Keyboard 分类（出厂默认静默关闭）
    app_prefs = app_java / "data/prefs/AppPrefs.kt"
    print(
        _patch_once(
            app_prefs,
            "import org.fcitx.fcitx5.android.link.ASRKB_CLIPBOARD_SYNC_ENABLED_KEY",
            "import org.fcitx.fcitx5.android.input.keyboard.SpaceLongPressBehavior\n",
            "import org.fcitx.fcitx5.android.input.keyboard.SpaceLongPressBehavior\n"
            "import org.fcitx.fcitx5.android.link.ASRKB_CLIPBOARD_SYNC_ENABLED_KEY\n",
        )
    )
    print(
        _patch_once(
            app_prefs,
            "val asrkbClipboardSyncEnabled = switch(",
            '        val spaceKeyLongPressBehavior = enumList(\n'
            '            R.string.space_long_press_behavior,\n'
            '            "space_long_press_behavior",\n'
            '            SpaceLongPressBehavior.None\n'
            '        )\n',
            '        val spaceKeyLongPressBehavior = enumList(\n'
            '            R.string.space_long_press_behavior,\n'
            '            "space_long_press_behavior",\n'
            '            SpaceLongPressBehavior.None\n'
            '        )\n'
            '        val voiceInputTapToStop = switch(\n'
            '            R.string.voice_input_tap_to_stop,\n'
            '            "voice_input_tap_to_stop",\n'
            '            false\n'
            '        ) { spaceKeyLongPressBehavior.getValue() == SpaceLongPressBehavior.VoiceInput }\n'
            '        val asrkbDuckMediaOnRecord = switch(\n'
            '            R.string.asrkb_duck_media_on_record,\n'
            '            "asrkb_duck_media_on_record",\n'
            '            true,\n'
            '            R.string.asrkb_duck_media_on_record_summary\n'
            '        ) { spaceKeyLongPressBehavior.getValue() == SpaceLongPressBehavior.VoiceInput }\n'
            '        val asrkbClipboardSyncEnabled = switch(\n'
            '            R.string.asrkb_clipboard_sync_enabled,\n'
            '            ASRKB_CLIPBOARD_SYNC_ENABLED_KEY,\n'
            '            false,\n'
            '            R.string.asrkb_clipboard_sync_enabled_summary\n'
            '        )\n',
        )
    )

    # 8) FcitxInputMethodService.kt
    ims = app_java / "input/FcitxInputMethodService.kt"
    print(
        _patch_once(
            ims,
            "import org.fcitx.fcitx5.android.link.AsrkbClipboardSyncBridge",
            "import timber.log.Timber\n",
            "import org.fcitx.fcitx5.android.link.AsrkbClipboardSyncBridge\n"
            "import org.fcitx.fcitx5.android.link.AsrkbSpeechClient\n"
            "import timber.log.Timber\n",
        )
    )
    print(
        _patch_once(
            ims,
            "private val asrkbClipboardSyncBridge by lazy",
            "class FcitxInputMethodService : LifecycleInputMethodService() {\n",
            "class FcitxInputMethodService : LifecycleInputMethodService() {\n"
            "    private val asrkbClipboardSyncBridge by lazy { AsrkbClipboardSyncBridge(this) }\n",
        )
    )
    print(
        _patch_once(
            ims,
            "asrkbClipboardSyncBridge.create()",
            "        super.onCreate()\n"
            "        decorView = window.window!!.decorView\n",
            "        super.onCreate()\n"
            "        asrkbClipboardSyncBridge.create()\n"
            "        decorView = window.window!!.decorView\n",
        )
    )
    print(
        _patch_once(
            ims,
            "AsrkbSpeechClient.onEditorAction()",
            "            if (actionLabel?.isNotEmpty() == true && actionId != EditorInfo.IME_ACTION_UNSPECIFIED) {\n"
            "                currentInputConnection.performEditorAction(actionId)\n"
            "                return\n"
            "            }\n"
            "            when (val action = imeOptions and EditorInfo.IME_MASK_ACTION) {\n"
            "                EditorInfo.IME_ACTION_UNSPECIFIED,\n"
            "                EditorInfo.IME_ACTION_NONE -> sendDownUpKeyEvents(KeyEvent.KEYCODE_ENTER)\n"
            "                else -> currentInputConnection.performEditorAction(action)\n"
            "            }\n",
            "            if (actionLabel?.isNotEmpty() == true && actionId != EditorInfo.IME_ACTION_UNSPECIFIED) {\n"
            "                AsrkbSpeechClient.onEditorAction()\n"
            "                currentInputConnection.performEditorAction(actionId)\n"
            "                return\n"
            "            }\n"
            "            when (val action = imeOptions and EditorInfo.IME_MASK_ACTION) {\n"
            "                EditorInfo.IME_ACTION_UNSPECIFIED,\n"
            "                EditorInfo.IME_ACTION_NONE -> sendDownUpKeyEvents(KeyEvent.KEYCODE_ENTER)\n"
            "                else -> {\n"
            "                    AsrkbSpeechClient.onEditorAction()\n"
            "                    currentInputConnection.performEditorAction(action)\n"
            "                }\n"
            "            }\n",
        )
    )
    print(
        _patch_once(
            ims,
            "asrkbClipboardSyncBridge.windowShown()",
            "    override fun onWindowShown() {\n"
            "        super.onWindowShown()\n",
            "    override fun onWindowShown() {\n"
            "        super.onWindowShown()\n"
            "        asrkbClipboardSyncBridge.windowShown()\n",
        )
    )
    print(
        _patch_once(
            ims,
            "asrkbClipboardSyncBridge.windowHidden()",
            "        InputFeedbacks.syncSystemPrefs()\n"
            "    }\n",
            "        InputFeedbacks.syncSystemPrefs()\n"
            "    }\n\n"
            "    override fun onWindowHidden() {\n"
            "        asrkbClipboardSyncBridge.windowHidden()\n"
            "        super.onWindowHidden()\n"
            "    }\n",
        )
    )
    print(
        _patch_once(
            ims,
            "AsrkbSpeechClient.onStartInput(attribute, restarting)",
            "    override fun onStartInput(attribute: EditorInfo, restarting: Boolean) {\n",
            "    override fun onStartInput(attribute: EditorInfo, restarting: Boolean) {\n"
            "        AsrkbSpeechClient.onStartInput(attribute, restarting)\n",
        )
    )
    print(
        _patch_once(
            ims,
            "AsrkbSpeechClient.onEditorEvent(this)",
            "        inputView?.updateSelection(newSelStart, newSelEnd)\n"
            "    }\n",
            "        inputView?.updateSelection(newSelStart, newSelEnd)\n"
            "        AsrkbSpeechClient.onEditorEvent(this)\n"
            "    }\n",
        )
    )
    print(
        _patch_once(
            ims,
            "AsrkbSpeechClient.onFinishInput()",
            "    override fun onFinishInput() {\n"
            "        Timber.d(\"onFinishInput\")\n",
            "    override fun onFinishInput() {\n"
            "        Timber.d(\"onFinishInput\")\n"
            "        AsrkbSpeechClient.onFinishInput()\n",
        )
    )
    print(
        _patch_once(
            ims,
            "AsrkbSpeechClient.onServiceDestroyed(this)",
            "    override fun onDestroy() {\n"
            "        recreateInputViewPrefs.forEach {\n",
            "    override fun onDestroy() {\n"
            "        AsrkbSpeechClient.onServiceDestroyed(this)\n"
            "        asrkbClipboardSyncBridge.destroy()\n"
            "        recreateInputViewPrefs.forEach {\n",
        )
    )
    print(
        _patch_once(
            ims,
            "fun setExternalComposingText(",
            "    fun finishComposing() {\n"
            "        val ic = currentInputConnection ?: return\n"
            "        if (composing.isEmpty()) return\n"
            "        composing.clear()\n"
            "        composingText = FormattedText.Empty\n"
            "        ic.finishComposingText()\n"
            "    }\n",
            "    fun finishComposing() {\n"
            "        val ic = currentInputConnection ?: return\n"
            "        if (composing.isEmpty()) return\n"
            "        composing.clear()\n"
            "        composingText = FormattedText.Empty\n"
            "        ic.finishComposingText()\n"
            "    }\n\n"
            "    /**\n"
            "     * 外部语音流式预览：同步维护 composing 与 CursorTracker，防止提交后退格滑删光标越界卡死。\n"
            "     */\n"
            "    fun setExternalComposingText(text: String) {\n"
            "        val ic = currentInputConnection ?: return\n"
            "        val lastSelection = selection.latest\n"
            "        ic.beginBatchEdit()\n"
            "        if (text.isEmpty()) {\n"
            "            if (composing.isEmpty()) {\n"
            "                selection.predict(lastSelection.start)\n"
            "            } else {\n"
            "                selection.predict(composing.start)\n"
            "                composing.clear()\n"
            "            }\n"
            "            composingText = FormattedText.Empty\n"
            "            ic.setComposingText(\"\", 1)\n"
            "        } else {\n"
            "            val start = if (composing.isEmpty()) lastSelection.start else composing.start\n"
            "            composing.update(start, start + text.length)\n"
            "            composingText = FormattedText.Empty\n"
            "            selection.predict(composing.end)\n"
            "            ic.setComposingText(text, 1)\n"
            "        }\n"
            "        ic.endBatchEdit()\n"
            "    }\n\n"
            "    /**\n"
            "     * 外部语音最终上屏：原子替换外部 composing 区间并精准对齐 CursorTracker。\n"
            "     */\n"
            "    fun commitExternalComposingText(text: String) {\n"
            "        if (text.isEmpty()) {\n"
            "            setExternalComposingText(\"\")\n"
            "            return\n"
            "        }\n"
            "        commitText(text)\n"
            "    }\n",
        )
    )

    # 9) BaseKeyboard.kt: 加 AsrkbSpeechClient.isHolding() 短路，平时打字零开销
    base_kb = app_java / "input/keyboard/BaseKeyboard.kt"
    print(
        _patch_once(
            base_kb,
            "import org.fcitx.fcitx5.android.link.AsrkbSpeechClient",
            "import org.fcitx.fcitx5.android.input.popup.PopupActionListener\n",
            "import org.fcitx.fcitx5.android.input.popup.PopupActionListener\n"
            "import org.fcitx.fcitx5.android.link.AsrkbSpeechClient\n",
        )
    )
    print(
        _patch_once(
            base_kb,
            "private val voiceInputTapToStop = prefs.keyboard.voiceInputTapToStop",
            "    private val spaceSwipeMoveCursor = prefs.keyboard.spaceSwipeMoveCursor\n",
            "    private val spaceSwipeMoveCursor = prefs.keyboard.spaceSwipeMoveCursor\n"
            "    private val voiceInputTapToStop = prefs.keyboard.voiceInputTapToStop\n",
        )
    )
    print(
        _patch_once(
            base_kb,
            "if (AsrkbSpeechClient.isHolding() && !voiceInputTapToStop.getValue())",
            "                                true\n"
            "                            }\n"
            "                        }\n"
            "                        else -> false\n"
            "                    }\n"
            "                }\n"
            "            } else if (def is BackspaceKey) {\n",
            "                                true\n"
            "                            }\n"
            "                        }\n"
            "                        GestureType.Up -> {\n"
            "                            if (AsrkbSpeechClient.isHolding() && !voiceInputTapToStop.getValue()) {\n"
            "                                onAction(KeyAction.StopVoiceInputAction)\n"
            "                            }\n"
            "                            false\n"
            "                        }\n"
            "                        else -> false\n"
            "                    }\n"
            "                }\n"
            "            } else if (def is BackspaceKey) {\n",
        )
    )
    print(
        _patch_once(
            base_kb,
            "def is SpaceKey && voiceInputTapToStop.getValue() && AsrkbSpeechClient.isHolding()",
            "                    is KeyDef.Behavior.Press -> {\n"
            "                        setOnClickListener { _ ->\n"
            "                            onAction(it.action)\n"
            "                        }\n"
            "                    }\n",
            "                    is KeyDef.Behavior.Press -> {\n"
            "                        setOnClickListener { _ ->\n"
            "                            if (def is SpaceKey && voiceInputTapToStop.getValue() && AsrkbSpeechClient.isHolding()) {\n"
            "                                onAction(KeyAction.StopVoiceInputAction)\n"
            "                            } else {\n"
            "                                onAction(it.action)\n"
            "                            }\n"
            "                        }\n"
            "                    }\n",
        )
    )

    # 10) TextKeyboard.kt: 语音录音态硬锁滑行手势拦截，防误滑且保证松手/点按空格精准送达
    text_kb = app_java / "input/keyboard/TextKeyboard.kt"
    print(
        _patch_once(
            text_kb,
            "var moranSwipeSuspendedForVoice: Boolean = false",
            "    var moranSwipeSuspendedForPassword: Boolean = false\n",
            "    var moranSwipeSuspendedForPassword: Boolean = false\n"
            "    @Volatile\n"
            "    var moranSwipeSuspendedForVoice: Boolean = false\n\n"
            "    fun setVoiceInputActive(active: Boolean) {\n"
            "        moranSwipeSuspendedForVoice = active\n"
            "        if (active) {\n"
            "            swipeController.cancelActiveGesture()\n"
            "        }\n"
            "    }\n",
        )
    )
    print(
        _patch_once(
            text_kb,
            "moranSwipeSuspendedForVoice || org.fcitx.fcitx5.android.link.AsrkbSpeechClient.isHolding()",
            "    override fun dispatchTouchEvent(ev: MotionEvent): Boolean {\n",
            "    override fun dispatchTouchEvent(ev: MotionEvent): Boolean {\n"
            "        if (moranSwipeSuspendedForVoice || org.fcitx.fcitx5.android.link.AsrkbSpeechClient.isHolding()) {\n"
            "            return super.dispatchTouchEvent(ev)\n"
            "        }\n",
        )
    )

    # 11) KeyboardWindow.kt: 语音浮层挂载在 keyboardView 内（天然继承单手模式缩放与偏移）
    kb_win = app_java / "input/keyboard/KeyboardWindow.kt"
    print(
        _patch_once(
            kb_win,
            "import androidx.core.graphics.ColorUtils",
            "import androidx.core.content.ContextCompat\n",
            "import android.view.ViewGroup\n"
            "import androidx.core.content.ContextCompat\n"
            "import androidx.core.graphics.ColorUtils\n"
            "import androidx.transition.TransitionManager\n"
            "import androidx.transition.TransitionSet\n",
        )
    )
    print(
        _patch_once(
            kb_win,
            "private var voiceOverlay: View? = null",
            "    private lateinit var swipeOverlay: MoranSwipeOverlayView\n",
            "    private lateinit var swipeOverlay: MoranSwipeOverlayView\n"
            "    private var voiceOverlay: View? = null\n"
            "    private var voiceWave: org.fcitx.fcitx5.android.input.voice.WaveformView? = null\n",
        )
    )
    print(
        _patch_once(
            kb_win,
            "hideVoiceOverlay()\n        currentKeyboard?.let",
            "    override fun onDetached() {\n"
            "        currentKeyboard?.let {\n",
            "    override fun onDetached() {\n"
            "        hideVoiceOverlay()\n"
            "        currentKeyboard?.let {\n",
        )
    )
    print(
        _patch_once(
            kb_win,
            "fun showVoiceOverlay()",
            "    private fun notifyBarLayoutChanged() {\n"
            "        bar.onKeyboardLayoutSwitched(currentKeyboardName == NumberKeyboard.Name)\n"
            "    }\n"
            "}",
            "    private fun notifyBarLayoutChanged() {\n"
            "        bar.onKeyboardLayoutSwitched(currentKeyboardName == NumberKeyboard.Name)\n"
            "    }\n\n"
            "    fun showVoiceOverlay() {\n"
            "        (keyboards[TextKeyboard.Name] as? TextKeyboard)?.setVoiceInputActive(true)\n"
            "        swipeOverlay.clearTrail()\n"
            "        commonKeyActionListener.swipeCoordinator.emitLivePreview(null, false)\n"
            "        if (voiceOverlay != null) {\n"
            "            voiceOverlay?.bringToFront()\n"
            "            return\n"
            "        }\n"
            "        val bgColor = when (val t = theme) {\n"
            "            is org.fcitx.fcitx5.android.data.theme.Theme.Builtin -> t.keyboardColor\n"
            "            else -> theme.backgroundColor\n"
            "        }\n"
            "        val overlay = FrameLayout(context).apply {\n"
            "            layoutParams = ViewGroup.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT)\n"
            "            setBackgroundColor(bgColor)\n"
            "            isClickable = false\n"
            "            isFocusable = false\n"
            "            importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_NO\n"
            "        }\n"
            "        val wave = org.fcitx.fcitx5.android.input.voice.WaveformView(context).apply {\n"
            "            val candidateColors = listOf(\n"
            "                theme.genericActiveForegroundColor,\n"
            "                theme.accentKeyBackgroundColor,\n"
            "                theme.keyTextColor\n"
            "            )\n"
            "            val lineColor = candidateColors.firstOrNull {\n"
            "                ColorUtils.calculateContrast(it, bgColor) >= 2.5\n"
            "            } ?: theme.genericActiveForegroundColor\n"
            "            setWaveformColor(lineColor)\n"
            "            visibility = View.INVISIBLE\n"
            "        }\n"
            "        overlay.addView(wave, FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT))\n"
            "        val ts = TransitionSet().apply {\n"
            "            addTransition(Slide(Gravity.BOTTOM).apply { addTarget(overlay) })\n"
            "            duration = 100\n"
            "        }\n"
            "        TransitionManager.beginDelayedTransition(keyboardView, ts)\n"
            "        keyboardView.addView(overlay)\n"
            "        overlay.bringToFront()\n"
            "        voiceOverlay = overlay\n"
            "        voiceWave = wave\n"
            "    }\n\n"
            "    fun startVoiceOverlayWave() {\n"
            "        val wave = voiceWave ?: return\n"
            "        wave.visibility = View.VISIBLE\n"
            "        wave.start()\n"
            "    }\n\n"
            "    fun hideVoiceOverlay() {\n"
            "        (keyboards[TextKeyboard.Name] as? TextKeyboard)?.setVoiceInputActive(false)\n"
            "        val overlay = voiceOverlay ?: return\n"
            "        try { voiceWave?.stop() } catch (_: Throwable) {}\n"
            "        val ts = TransitionSet().apply {\n"
            "            addTransition(Slide(Gravity.BOTTOM).apply { addTarget(overlay) })\n"
            "            duration = 100\n"
            "        }\n"
            "        TransitionManager.beginDelayedTransition(keyboardView, ts)\n"
            "        keyboardView.removeView(overlay)\n"
            "        voiceOverlay = null\n"
            "        voiceWave = null\n"
            "        if (currentKeyboard is TextKeyboard) {\n"
            "            swipeOverlay.bringToFront()\n"
            "        }\n"
            "    }\n\n"
            "    fun updateVoiceOverlayAmplitude(amplitude: Float) {\n"
            "        voiceWave?.updateAmplitude(amplitude)\n"
            "    }\n"
            "}",
        )
    )

    # 12) CommonKeyActionListener.kt
    ckal = app_java / "input/keyboard/CommonKeyActionListener.kt"
    print(
        _patch_once(
            ckal,
            "SpaceLongPressBehavior.VoiceInput -> {",
            "                        SpaceLongPressBehavior.ShowPicker -> showInputMethodPicker()\n"
            "                    }\n"
            "                }\n",
            "                        SpaceLongPressBehavior.ShowPicker -> showInputMethodPicker()\n"
            "                        SpaceLongPressBehavior.VoiceInput -> {\n"
            "                            swipeCoordinator.clear()\n"
            "                            runCatching {\n"
            "                                val kw = windowManager.getEssentialWindow(KeyboardWindow) as KeyboardWindow\n"
            "                                ContextCompat.getMainExecutor(service).execute { kw.showVoiceOverlay() }\n"
            "                                org.fcitx.fcitx5.android.link.VoiceOverlayUiBridge.onRecordingStarted = {\n"
            "                                    ContextCompat.getMainExecutor(service).execute { kw.startVoiceOverlayWave() }\n"
            "                                }\n"
            "                                org.fcitx.fcitx5.android.link.VoiceOverlayUiBridge.onAmplitude = { amp ->\n"
            "                                    ContextCompat.getMainExecutor(service).execute { kw.updateVoiceOverlayAmplitude(amp) }\n"
            "                                }\n"
            "                                org.fcitx.fcitx5.android.link.VoiceOverlayUiBridge.onDone = {\n"
            "                                    ContextCompat.getMainExecutor(service).execute { kw.hideVoiceOverlay() }\n"
            "                                }\n"
            "                            }\n"
            "                            org.fcitx.fcitx5.android.link.AsrkbSpeechClient.startHoldSession(service)\n"
            "                        }\n"
            "                    }\n"
            "                }\n"
            "                is KeyAction.StopVoiceInputAction -> {\n"
            "                    runCatching {\n"
            "                        val kw = windowManager.getEssentialWindow(KeyboardWindow) as KeyboardWindow\n"
            "                        ContextCompat.getMainExecutor(service).execute { kw.hideVoiceOverlay() }\n"
            "                    }\n"
            "                    org.fcitx.fcitx5.android.link.VoiceOverlayUiBridge.clear()\n"
            "                    org.fcitx.fcitx5.android.link.AsrkbSpeechClient.stopHoldSession()\n"
            "                }\n",
        )
    )
    print(
        _patch_once(
            ckal,
            "if (!preeditState.isEmpty) service.postFcitxJob { reset() }",
            "                        SpaceLongPressBehavior.VoiceInput -> {\n"
            "                            swipeCoordinator.clear()\n",
            "                        SpaceLongPressBehavior.VoiceInput -> {\n"
            "                            swipeCoordinator.clear()\n"
            "                            if (!preeditState.isEmpty) service.postFcitxJob { reset() }\n",
        )
    )
    print("=== BIBI LINKAGE PATCHES APPLIED CLEANLY ===")
