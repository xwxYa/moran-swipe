#!/usr/bin/env python3
"""将 MoranSwipe M3 端侧神经滑行 + 非对称单手模式 + 备选胶囊精准合入 Fcitx5-Android 0.1.3 源码树。

特性：
1. 100% 幂等：重复执行安全无副作用，每个锚点均先校验再精确替换。
2. 外科手术式最小侵入：仅改动 7 个上游文件，全部核心算法与状态机隔离在 `input/moran/` 新包中。
3. 自动同步内置热备资产 `app/src/main/assets/moran-swipe/{model.onnx, moran_trie.bin}`
   （运行时优先读取手机外部目录热更新版本，APK 内置版做兜底）。
"""

from __future__ import annotations

import argparse
import pathlib
import re
import shutil
import sys

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent


def patch_once(path: pathlib.Path, marker: str, target: str, replacement: str) -> str:
    txt = path.read_text(encoding="utf-8")
    if marker in txt:
        return f"SKIP (already patched): {path.name}"
    if target not in txt:
        raise RuntimeError(f"Anchor not found in {path}:\n{target[:200]}")
    new_txt = txt.replace(target, replacement, 1)
    path.write_text(new_txt, encoding="utf-8", newline="\n")
    return f"PATCHED: {path.name}"


def upsert_strings(xml_path: pathlib.Path, entries: dict[str, str]) -> str:
    """幂等写入或原地更新 Android strings.xml 词条（新旧源码树统一一版真源）。"""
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
        return f"UPSERTED {xml_path.parent.name}/{xml_path.name} (updated={updated}, added={len(inserted)})"
    return f"SKIP (up-to-date): {xml_path.parent.name}/{xml_path.name}"


def apply_all(
    repo_dir: pathlib.Path,
    m3_root: pathlib.Path,
    trie_override: pathlib.Path | None = None,
    en_trie_override: pathlib.Path | None = None,
    model_override: pathlib.Path | None = None,
    package_id: str = "org.fcitx.fcitx5.android.moran",
) -> None:
    app_java = repo_dir / "app/src/main/java/org/fcitx/fcitx5/android"
    app_test = repo_dir / "app/src/test/java/org/fcitx/fcitx5/android"
    app_res = repo_dir / "app/src/main/res"
    app_raw = app_res / "raw"

    # 1) 复制全部 M3 纯新增 Kotlin 文件
    moran_pkg = app_java / "input/moran"
    moran_pkg.mkdir(parents=True, exist_ok=True)
    for fn in [
        "MoranSwipeFeatures.kt",
        "MoranBinaryTrie.kt",
        "MoranPersonalAdaptation.kt",
        "MoranOctagramScorer.kt",
        "MoranSettingsFragment.kt",
        "MoranPackageImporter.kt",
        "MoranOnnxEngine.kt",
        "MoranSwipeOverlayView.kt",
        "MoranSwipeCoordinator.kt",
        "MoranSwipeGestureController.kt",
        "MoranTelemetryRecorder.kt",
        "MoranTapCorrector.kt",
        "MoranTapDebugOverlayView.kt",
        "MoranOneHandedLayout.kt",
        "MoranOneHandedSideBar.kt",
        "MoranOneHandedResizeOverlayView.kt",
    ]:
        shutil.copy2(m3_root / "kotlin" / fn, moran_pkg / fn)

    shutil.copy2(m3_root / "kotlin/OneHandedMode.kt", app_java / "input/keyboard/OneHandedMode.kt")
    shutil.copy2(m3_root / "kotlin/SwipeTrailStyle.kt", app_java / "input/keyboard/SwipeTrailStyle.kt")
    shutil.copy2(m3_root / "kotlin/TapHeatmapMode.kt", app_java / "input/keyboard/TapHeatmapMode.kt")
    shutil.copy2(m3_root / "kotlin/BrokenCodeMode.kt", app_java / "input/keyboard/BrokenCodeMode.kt")

    test_pkg = app_test / "input/moran"
    test_pkg.mkdir(parents=True, exist_ok=True)
    shutil.copy2(m3_root / "kotlin/MoranSwipeAlignmentTest.kt", test_pkg / "MoranSwipeAlignmentTest.kt")

    # 2) 复制内置热备模型、全量中文魔然前缀树与离线英文副前缀树到 res/raw（规避 DataDescriptorPlugin 扫描）
    app_raw.mkdir(parents=True, exist_ok=True)
    model_src = model_override if model_override is not None else (m3_root.parent / "models/v3/moran_v3_tiny_deploy_int8.onnx")
    trie_src = trie_override if trie_override is not None else (m3_root / "assets/moran_trie.bin")
    en_trie_src = en_trie_override if en_trie_override is not None else (m3_root / "assets/moran_en_trie.bin")
    shutil.copy2(model_src, app_raw / "moran_swipe_model.onnx")
    shutil.copy2(trie_src, app_raw / "moran_swipe_trie.bin")
    en_msg = ""
    if en_trie_src.is_file():
        shutil.copy2(en_trie_src, app_raw / "moran_swipe_en_trie.bin")
        en_msg = f", moran_swipe_en_trie.bin ({en_trie_src.stat().st_size} B)"
    print(f"COPIED res/raw: moran_swipe_model.onnx ({model_src.stat().st_size} B), moran_swipe_trie.bin ({trie_src.stat().st_size} B){en_msg}")

    # 2.5) app/proguard-rules.pro: 防止 Release R8 瘦身误删 ONNX Runtime 的 JNI 回调类与枚举偏好反射
    proguard_path = repo_dir / "app/proguard-rules.pro"
    proguard_marker = "-keep class ai.onnxruntime.**"
    proguard_existing = proguard_path.read_text(encoding="utf-8") if proguard_path.exists() else ""
    if proguard_marker not in proguard_existing:
        addition = (
            "\n# Keep ONNX Runtime JNI classes & MoranSwipe preference enums from R8 stripping\n"
            "-keep class ai.onnxruntime.** { *; }\n"
            "-dontwarn ai.onnxruntime.**\n"
            "-keep enum org.fcitx.fcitx5.android.input.keyboard.OneHandedMode { *; }\n"
            "-keep enum org.fcitx.fcitx5.android.input.keyboard.SwipeTrailStyle { *; }\n"
            "-keep enum org.fcitx.fcitx5.android.input.keyboard.TapHeatmapMode { *; }\n"
            "-keep enum org.fcitx.fcitx5.android.input.keyboard.BrokenCodeMode { *; }\n"
        )
        proguard_path.write_text(proguard_existing + addition, encoding="utf-8", newline="\n")
        print("PATCHED: proguard-rules.pro")
    elif "TapHeatmapMode" not in proguard_existing:
        addition = (
            "-keep enum org.fcitx.fcitx5.android.input.keyboard.TapHeatmapMode { *; }\n"
            "-keep enum org.fcitx.fcitx5.android.input.keyboard.BrokenCodeMode { *; }\n"
        )
        proguard_path.write_text(proguard_existing + addition, encoding="utf-8", newline="\n")
        print("PATCHED: proguard-rules.pro (+M4-A enums)")
    else:
        print("SKIP (already patched): proguard-rules.pro")

    # 3) app/build.gradle.kts: 引入 onnxruntime-android:1.22.0、minSdk=24、设置包名（支持与原版共存）并去掉 debug 后缀
    gradle_path = repo_dir / "app/build.gradle.kts"
    print(
        patch_once(
            gradle_path,
            "minSdk = 24",
            '        applicationId = "org.fcitx.fcitx5.android"\n',
            '        applicationId = "org.fcitx.fcitx5.android"\n'
            '        minSdk = 24\n',
        )
    )
    gradle_txt = gradle_path.read_text(encoding="utf-8")
    new_gradle_txt, n_sub = re.subn(
        r'applicationId\s*=\s*"[^"]+"',
        f'applicationId = "{package_id}"',
        gradle_txt,
        count=1,
    )
    if n_sub == 0:
        raise RuntimeError("Failed to set applicationId in app/build.gradle.kts")
    if new_gradle_txt != gradle_txt:
        gradle_path.write_text(new_gradle_txt, encoding="utf-8", newline="\n")
        print(f"PATCHED: build.gradle.kts (applicationId={package_id})")
    else:
        print(f"SKIP (applicationId already {package_id}): build.gradle.kts")

    # 3.5) 官方 plugin.rime 共享兼容（即便改为共存包名也能直接发现并加载官方 org.fcitx.fcitx5.android.plugin.rime）
    manifest_path = repo_dir / "app/src/main/AndroidManifest.xml"
    print(
        patch_once(
            manifest_path,
            'android:name="org.fcitx.fcitx5.android.plugin.MANIFEST"',
            '        <intent>\n'
            '            <action android:name="${applicationId}.plugin.MANIFEST" />\n'
            '        </intent>\n',
            '        <intent>\n'
            '            <action android:name="${applicationId}.plugin.MANIFEST" />\n'
            '        </intent>\n'
            '        <intent>\n'
            '            <action android:name="org.fcitx.fcitx5.android.plugin.MANIFEST" />\n'
            '        </intent>\n',
        )
    )
    print(
        patch_once(
            app_java / "core/data/DataManager.kt",
            'const val PLUGIN_INTENT = "org.fcitx.fcitx5.android.plugin.MANIFEST"',
            '    const val PLUGIN_INTENT = "${BuildConfig.APPLICATION_ID}.plugin.MANIFEST"\n',
            '    const val PLUGIN_INTENT = "org.fcitx.fcitx5.android.plugin.MANIFEST"\n',
        )
    )
    print(
        patch_once(
            app_java / "core/FcitxPluginServices.kt",
            'const val PLUGIN_SERVICE_ACTION = "org.fcitx.fcitx5.android.plugin.SERVICE"',
            '    const val PLUGIN_SERVICE_ACTION = "${BuildConfig.APPLICATION_ID}.plugin.SERVICE"\n',
            '    const val PLUGIN_SERVICE_ACTION = "org.fcitx.fcitx5.android.plugin.SERVICE"\n',
        )
    )

    # 3.6) 共存包名时设置独立应用展示名，便于系统输入法列表中与原版小企鹅一眼区分
    is_coexist = package_id != "org.fcitx.fcitx5.android"
    app_names = {
        app_res / "values/strings.xml": ("Fcitx5 (Moran)" if is_coexist else "Fcitx5"),
        app_res / "values-zh-rCN/strings.xml": ("小企鹅 (魔然滑行)" if is_coexist else "小企鹅输入法"),
        app_res / "values-zh-rTW/strings.xml": ("小企鵝 (魔然滑行)" if is_coexist else "小企鵝輸入法"),
    }
    for sp, label in app_names.items():
        if not sp.exists():
            continue
        st = sp.read_text(encoding="utf-8")
        new_st, cnt = re.subn(
            r'<string name="app_name_release">[^<]*</string>',
            f'<string name="app_name_release">{label}</string>',
            st,
            count=1,
        )
        if cnt and new_st != st:
            sp.write_text(new_st, encoding="utf-8", newline="\n")
            print(f"PATCHED: {sp.parent.name}/strings.xml (app_name_release={label})")
    print(
        patch_once(
            repo_dir / "app/build.gradle.kts",
            "applicationIdSuffix = null",
            '        debug {\n'
            '            resValue("mipmap", "app_icon", "@mipmap/ic_launcher_debug")\n',
            '        debug {\n'
            '            applicationIdSuffix = null\n'
            '            resValue("mipmap", "app_icon", "@mipmap/ic_launcher_debug")\n',
        )
    )
    print(
        patch_once(
            repo_dir / "app/build.gradle.kts",
            "com.microsoft.onnxruntime:onnxruntime-android",
            "    implementation(libs.aboutlibraries.core)\n",
            '    implementation(libs.aboutlibraries.core)\n'
            '    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.22.0")\n',
        )
    )

    # 4) strings.xml（en / zh-rCN / zh-rTW 统一真源：直白人话、无黑话、无括号解释癖）
    en_strings = {
        "moran_swipe_enabled": "Moran glide typing",
        "one_handed_mode": "One-handed mode",
        "one_handed_off": "Off",
        "one_handed_right": "Right-handed",
        "one_handed_left": "Left-handed",
        "one_handed_width_percent": "One-handed keyboard width",
        "one_handed_horizontal_bias": "One-handed horizontal position",
        "one_handed_resize": "Resize keyboard",
        "one_handed_mode_landscape": "One-handed mode (landscape)",
        "one_handed_width_percent_landscape": "One-handed width (landscape)",
        "one_handed_horizontal_bias_landscape": "One-handed position (landscape)",
        "swipe_trail_style": "Glide trail style",
        "swipe_trail_theme_ribbon": "Theme ribbon",
        "swipe_trail_ink": "Minimal ink",
        "swipe_trail_aurora": "Slender aurora",
        "swipe_trail_hidden": "Hidden",
        "moran_open_syllable_enabled": "Free phrase glide",
        "moran_open_syllable_enabled_summary": "Glide words and phrases outside the built-in lexicon",
        "moran_live_preview_enabled": "Live glide preview",
        "moran_live_preview_enabled_summary": "Preview the current word in the top bar; drag outside letters to cancel",
        "moran_personal_adapt_enabled": "Learn words &amp; glide habits",
        "moran_personal_adapt_enabled_summary": "Adapt locally to frequent words and finger positions",
        "moran_personal_lexicon_clear": "Clear learned words",
        "moran_personal_lexicon_clear_summary": "Remove locally learned glide words",
        "moran_personal_lexicon_clear_confirm": "Clear all locally learned glide words?",
        "moran_personal_lexicon_cleared_toast": "Cleared learned words",
        "moran_english_swipe_enabled": "English glide typing",
        "moran_english_swipe_enabled_summary": "Glide English words in English mode",
        "moran_mixed_english_swipe_enabled": "Mixed English glide",
        "moran_mixed_english_swipe_enabled_summary": "Glide common English words in Chinese mode, e.g. github, python",
        "moran_grammar_rerank_enabled": "Context-aware prediction",
        "moran_grammar_rerank_enabled_summary": "Use preceding Chinese text to pick better matches",
        "moran_telemetry_enabled": "Local training logs",
        "moran_telemetry_enabled_summary": "Saved locally only; paused in password fields",
        "moran_telemetry_clear": "Clear local training logs",
        "moran_telemetry_clear_summary": "Delete all saved local training files",
        "moran_telemetry_clear_confirm": "Delete all saved local training log files?",
        "moran_telemetry_cleared_toast": "Cleared %d local log file(s)",
        "tap_heatmap_mode": "Tap accuracy boost",
        "tap_heatmap_off": "Off",
        "tap_heatmap_light": "Light",
        "tap_heatmap_standard": "Standard",
        "tap_heatmap_strong": "Strong",
        "broken_code_mode": "Typo recovery",
        "broken_code_off": "Off",
        "broken_code_chip_only": "Candidate bar suggestion",
        "broken_code_auto_correct": "Auto-correct",
        "tap_adaptive_bias_enabled": "Adapt to thumb offset",
        "tap_adaptive_bias_summary": "Adapt locally to full-width and one-handed tap offsets",
        "tap_adaptive_bias_reset": "Reset thumb offset",
        "tap_adaptive_bias_reset_summary": "Restore default key positions",
        "tap_adaptive_bias_reset_confirm": "Reset all locally learned tap and glide thumb offsets?",
        "tap_adaptive_bias_reset_toast": "Thumb offsets reset",
        "tap_debug_overlay_enabled": "Show tap hitbox overlay",
        "tap_debug_overlay_summary": "Draw predicted key hitboxes and raw tap points on the keyboard",
        "moran_settings_title": "Moran Glide &amp; One-Handed Settings",
        "moran_settings_summary": "Glide typing, mixed English, one-handed layout, tap accuracy, and local data",
        "moran_cat_glide": "Glide typing",
        "moran_cat_one_handed": "One-handed &amp; tablet layout",
        "moran_cat_tap": "Tap accuracy &amp; typo recovery",
        "moran_cat_data": "Local data &amp; reset",
        "moran_quick_setup_category": "Moran Glide &amp; Schema",
        "moran_import_package_title": "Import Moran package / model",
        "moran_import_package_summary": "Pick a .zip schema pack, .gram model, or .onnx / .bin glide file and deploy Rime",
        "moran_apply_mobile_custom_title": "Apply mobile word-aux preset",
        "moran_apply_mobile_custom_summary": "Enable mobile word-aux and clean candidate bar; backs up existing config",
        "moran_apply_mobile_custom_confirm": "Write mobile moran.custom.yaml into data/rime/ (existing file backed up to .bak) and redeploy Rime?",
        "moran_import_ask_mobile_custom_title": "Moran schema imported",
        "moran_import_ask_mobile_custom_msg": "Imported %1$d files and started Rime deployment. Apply the mobile word-aux preset too?",
        "moran_import_missing_rime_plugin": "Imported %1$d files, but official plugin.rime is missing. Install plugin.rime 0.1.3 and enable Rime.",
        "moran_import_done_rime": "Imported %1$d file(s) (%2$s), deploying Rime",
        "moran_import_done_asset": "Loaded %1$s",
        "moran_apply_mobile_custom_done": "Applied mobile moran.custom.yaml and redeployed Rime",
        "moran_import_failed": "Import failed: %1$s",
    }

    zh_cn_strings = {
        "moran_swipe_enabled": "魔然滑行输入",
        "one_handed_mode": "单手键盘模式",
        "one_handed_off": "关闭",
        "one_handed_right": "右手模式",
        "one_handed_left": "左手模式",
        "one_handed_width_percent": "单手键盘宽度",
        "one_handed_horizontal_bias": "单手水平偏移",
        "one_handed_resize": "自由调整键盘",
        "one_handed_mode_landscape": "横屏单手模式",
        "one_handed_width_percent_landscape": "横屏单手键盘宽度",
        "one_handed_horizontal_bias_landscape": "横屏单手水平位置",
        "swipe_trail_style": "滑行轨迹风格",
        "swipe_trail_theme_ribbon": "主题丝带",
        "swipe_trail_ink": "极简水墨",
        "swipe_trail_aurora": "纤细极光",
        "swipe_trail_hidden": "隐藏轨迹",
        "moran_open_syllable_enabled": "自由拼词",
        "moran_open_syllable_enabled_summary": "滑出词库外的新词与短语",
        "moran_live_preview_enabled": "滑行实时预览",
        "moran_live_preview_enabled_summary": "滑动时在顶栏预览当前词，划出字母区松手取消",
        "moran_personal_adapt_enabled": "记住常用词与习惯",
        "moran_personal_adapt_enabled_summary": "纯本地贴合你的常用词与手指落点",
        "moran_personal_lexicon_clear": "清空常用词记忆",
        "moran_personal_lexicon_clear_summary": "清除本地记住的常用滑行词",
        "moran_personal_lexicon_clear_confirm": "确定要清空本地记住的所有常用滑行词吗？",
        "moran_personal_lexicon_cleared_toast": "已清空常用词记忆",
        "moran_english_swipe_enabled": "英文滑行输入",
        "moran_english_swipe_enabled_summary": "英文模式下直接滑动输入单词",
        "moran_mixed_english_swipe_enabled": "中文下直接滑英文词",
        "moran_mixed_english_swipe_enabled_summary": "中文下直接滑 github、python 等常见词",
        "moran_grammar_rerank_enabled": "结合上文猜词",
        "moran_grammar_rerank_enabled_summary": "如打完「我不」后优先猜「在意」",
        "moran_telemetry_enabled": "记录本地训练数据",
        "moran_telemetry_enabled_summary": "仅存本机，密码框自动暂停",
        "moran_telemetry_clear": "清空本地训练数据",
        "moran_telemetry_clear_summary": "删除所有已保存的本地训练文件",
        "moran_telemetry_clear_confirm": "确定要删除所有本地训练数据文件吗？",
        "moran_telemetry_cleared_toast": "已清空 %d 个本地训练文件",
        "tap_heatmap_mode": "按键防误触强度",
        "tap_heatmap_off": "关闭",
        "tap_heatmap_light": "轻",
        "tap_heatmap_standard": "标准",
        "tap_heatmap_strong": "强",
        "broken_code_mode": "打错字纠正",
        "broken_code_off": "关闭",
        "broken_code_chip_only": "仅候选栏提示",
        "broken_code_auto_correct": "自动纠正",
        "tap_adaptive_bias_enabled": "自动适应手指偏移",
        "tap_adaptive_bias_summary": "纯本地适应全屏与单手时的按压偏差",
        "tap_adaptive_bias_reset": "重置手指偏移",
        "tap_adaptive_bias_reset_summary": "恢复默认按键位置",
        "tap_adaptive_bias_reset_confirm": "确定要重置本地记录的单点与滑行手指偏移吗？",
        "tap_adaptive_bias_reset_toast": "已重置手指偏移",
        "tap_debug_overlay_enabled": "显示防误触热区",
        "tap_debug_overlay_summary": "在键盘上显示按键感应范围与实际落点",
        "moran_settings_title": "魔然滑行与单手设置",
        "moran_settings_summary": "滑行输入、中英混滑、单手布局、防误触与数据清理",
        "moran_cat_glide": "滑行输入",
        "moran_cat_one_handed": "单手与平板布局",
        "moran_cat_tap": "点按防误触与纠错",
        "moran_cat_data": "本地数据与重置",
        "moran_quick_setup_category": "魔然滑行与方案",
        "moran_import_package_title": "一键导入魔然方案 / 模型",
        "moran_import_package_summary": "选取 .zip 方案包、.gram 语法模型或 .onnx / .bin 文件，自动部署中州韵",
        "moran_apply_mobile_custom_title": "应用手机端词辅推荐配置",
        "moran_apply_mobile_custom_summary": "开启词辅并隐藏占宽提示，原配置自动备份",
        "moran_apply_mobile_custom_confirm": "将在 data/rime/ 写入手机端 moran.custom.yaml 并重新部署中州韵，原文件自动备份为 .bak，是否继续？",
        "moran_import_ask_mobile_custom_title": "魔然方案导入完成",
        "moran_import_ask_mobile_custom_msg": "已导入 %1$d 个文件并触发中州韵部署，是否同时应用手机端词辅配置？",
        "moran_import_missing_rime_plugin": "已导入 %1$d 个文件，但未检测到官方 plugin.rime 插件；请先安装 plugin.rime 0.1.3 并启用中州韵。",
        "moran_import_done_rime": "已导入 %1$d 个文件（%2$s），正在部署中州韵",
        "moran_import_done_asset": "已加载 %1$s",
        "moran_apply_mobile_custom_done": "已应用手机端 moran.custom.yaml 并部署中州韵",
        "moran_import_failed": "导入失败：%1$s",
    }

    zh_tw_strings = {
        "moran_swipe_enabled": "魔然滑行輸入",
        "one_handed_mode": "單手鍵盤模式",
        "one_handed_off": "關閉",
        "one_handed_right": "右手模式",
        "one_handed_left": "左手模式",
        "one_handed_width_percent": "單手鍵盤寬度",
        "one_handed_horizontal_bias": "單手水平偏移",
        "one_handed_resize": "自由調整鍵盤",
        "one_handed_mode_landscape": "橫螢幕單手模式",
        "one_handed_width_percent_landscape": "橫螢幕單手鍵盤寬度",
        "one_handed_horizontal_bias_landscape": "橫螢幕單手水平位置",
        "swipe_trail_style": "滑行軌跡風格",
        "swipe_trail_theme_ribbon": "主題絲帶",
        "swipe_trail_ink": "極簡水墨",
        "swipe_trail_aurora": "纖細極光",
        "swipe_trail_hidden": "隱藏軌跡",
        "moran_open_syllable_enabled": "自由拼詞",
        "moran_open_syllable_enabled_summary": "滑出詞庫外的新詞與短語",
        "moran_live_preview_enabled": "滑行即時預覽",
        "moran_live_preview_enabled_summary": "滑動時在頂欄預覽目前詞，劃出字母區放手取消",
        "moran_personal_adapt_enabled": "記住常用詞與習慣",
        "moran_personal_adapt_enabled_summary": "純本機貼合你的常用詞與手指落點",
        "moran_personal_lexicon_clear": "清空常用詞記憶",
        "moran_personal_lexicon_clear_summary": "清除本機記住的常用滑行詞",
        "moran_personal_lexicon_clear_confirm": "確定要清空本機記住的所有常用滑行詞嗎？",
        "moran_personal_lexicon_cleared_toast": "已清空常用詞記憶",
        "moran_english_swipe_enabled": "英文滑行輸入",
        "moran_english_swipe_enabled_summary": "英文模式下直接滑動輸入單字",
        "moran_mixed_english_swipe_enabled": "中文下直接滑英文詞",
        "moran_mixed_english_swipe_enabled_summary": "中文下直接滑 github、python 等常見詞",
        "moran_grammar_rerank_enabled": "結合上文猜詞",
        "moran_grammar_rerank_enabled_summary": "如打完「我不」後優先猜「在意」",
        "moran_telemetry_enabled": "記錄本機訓練資料",
        "moran_telemetry_enabled_summary": "僅存本機，密碼框自動暫停",
        "moran_telemetry_clear": "清空本機訓練資料",
        "moran_telemetry_clear_summary": "刪除所有已儲存的本機訓練檔案",
        "moran_telemetry_clear_confirm": "確定要刪除所有本機訓練資料檔案嗎？",
        "moran_telemetry_cleared_toast": "已清空 %d 個本機訓練檔案",
        "tap_heatmap_mode": "按鍵防誤觸強度",
        "tap_heatmap_off": "關閉",
        "tap_heatmap_light": "輕",
        "tap_heatmap_standard": "標準",
        "tap_heatmap_strong": "強",
        "broken_code_mode": "打錯字糾正",
        "broken_code_off": "關閉",
        "broken_code_chip_only": "僅候選欄提示",
        "broken_code_auto_correct": "自動糾正",
        "tap_adaptive_bias_enabled": "自動適應手指偏移",
        "tap_adaptive_bias_summary": "純本機適應全螢幕與單手時的按壓偏差",
        "tap_adaptive_bias_reset": "重設手指偏移",
        "tap_adaptive_bias_reset_summary": "恢復預設按鍵位置",
        "tap_adaptive_bias_reset_confirm": "確定要重設本機記錄的單點與滑行手指偏移嗎？",
        "tap_adaptive_bias_reset_toast": "已重設手指偏移",
        "tap_debug_overlay_enabled": "顯示防誤觸熱區",
        "tap_debug_overlay_summary": "在鍵盤上顯示按鍵感應範圍與實際落點",
        "moran_settings_title": "魔然滑行與單手設定",
        "moran_settings_summary": "滑行輸入、中英混滑、單手版面、防誤觸與資料清理",
        "moran_cat_glide": "滑行輸入",
        "moran_cat_one_handed": "單手與平板版面",
        "moran_cat_tap": "點按防誤觸與糾錯",
        "moran_cat_data": "本機資料與重設",
        "moran_quick_setup_category": "魔然滑行與方案",
        "moran_import_package_title": "一鍵匯入魔然方案 / 模型",
        "moran_import_package_summary": "選取 .zip 方案包、.gram 語法模型或 .onnx / .bin 檔案，自動部署中州韻",
        "moran_apply_mobile_custom_title": "套用行動端詞輔推薦設定",
        "moran_apply_mobile_custom_summary": "開啟詞輔並隱藏佔寬提示，原設定自動備份",
        "moran_apply_mobile_custom_confirm": "將在 data/rime/ 寫入行動端 moran.custom.yaml 並重新部署中州韻，原檔自動備份為 .bak，是否繼續？",
        "moran_import_ask_mobile_custom_title": "魔然方案匯入完成",
        "moran_import_ask_mobile_custom_msg": "已匯入 %1$d 個檔案並觸發中州韻部署，是否同時套用行動端詞輔設定？",
        "moran_import_missing_rime_plugin": "已匯入 %1$d 個檔案，但未偵測到官方 plugin.rime 外掛；請先安裝 plugin.rime 0.1.3 並啟用中州韻。",
        "moran_import_done_rime": "已匯入 %1$d 個檔案（%2$s），正在部署中州韻",
        "moran_import_done_asset": "已載入 %1$s",
        "moran_apply_mobile_custom_done": "已套用行動端 moran.custom.yaml 並部署中州韻",
        "moran_import_failed": "匯入失敗：%1$s",
    }

    print(upsert_strings(app_res / "values/strings.xml", en_strings))
    print(upsert_strings(app_res / "values-zh-rCN/strings.xml", zh_cn_strings))
    print(upsert_strings(app_res / "values-zh-rTW/strings.xml", zh_tw_strings))

    # 5) AppPrefs.kt: 补齐滑行开关 + 轨迹风格四档 + 自由单手模式（宽 60..97% + 水平偏移 0..100%）
    app_prefs = app_java / "data/prefs/AppPrefs.kt"
    print(
        patch_once(
            app_prefs,
            "import org.fcitx.fcitx5.android.input.keyboard.SwipeTrailStyle",
            "import org.fcitx.fcitx5.android.input.keyboard.SwipeSymbolDirection\n",
            "import org.fcitx.fcitx5.android.input.keyboard.BrokenCodeMode\n"
            "import org.fcitx.fcitx5.android.input.keyboard.OneHandedMode\n"
            "import org.fcitx.fcitx5.android.input.keyboard.SwipeSymbolDirection\n"
            "import org.fcitx.fcitx5.android.input.keyboard.SwipeTrailStyle\n"
            "import org.fcitx.fcitx5.android.input.keyboard.TapHeatmapMode\n",
        )
    )
    print(
        patch_once(
            app_prefs,
            "import org.fcitx.fcitx5.android.input.keyboard.TapHeatmapMode",
            "import org.fcitx.fcitx5.android.input.keyboard.SwipeTrailStyle\n",
            "import org.fcitx.fcitx5.android.input.keyboard.BrokenCodeMode\n"
            "import org.fcitx.fcitx5.android.input.keyboard.SwipeTrailStyle\n"
            "import org.fcitx.fcitx5.android.input.keyboard.TapHeatmapMode\n",
        )
    )
    print(
        patch_once(
            app_prefs,
            'val swipeTrailStyle =',
            "            keyboardSidePadding = primary\n"
            "            keyboardSidePaddingLandscape = secondary\n"
            "        }\n",
            "            keyboardSidePadding = primary\n"
            "            keyboardSidePaddingLandscape = secondary\n"
            "        }\n\n"
            '        val moranSwipeEnabled = switch(\n'
            '            R.string.moran_swipe_enabled, "moran_swipe_enabled", true\n'
            "        )\n\n"
            "        val moranOpenSyllableEnabled = switch(\n"
            '            R.string.moran_open_syllable_enabled, "moran_open_syllable_enabled", true,\n'
            "            R.string.moran_open_syllable_enabled_summary\n"
            "        ) { moranSwipeEnabled.getValue() }\n\n"
            "        val moranLivePreviewEnabled = switch(\n"
            '            R.string.moran_live_preview_enabled, "moran_live_preview_enabled", true,\n'
            "            R.string.moran_live_preview_enabled_summary\n"
            "        ) { moranSwipeEnabled.getValue() }\n\n"
            "        val moranPersonalAdaptEnabled = switch(\n"
            '            R.string.moran_personal_adapt_enabled, "moran_personal_adapt_enabled", true,\n'
            "            R.string.moran_personal_adapt_enabled_summary\n"
            "        ) { moranSwipeEnabled.getValue() }\n\n"
            "        val moranTelemetryEnabled = switch(\n"
            '            R.string.moran_telemetry_enabled, "moran_telemetry_enabled", false,\n'
            "            R.string.moran_telemetry_enabled_summary\n"
            "        )\n\n"
            "        val moranTelemetryClear = switch(\n"
            '            R.string.moran_telemetry_clear, "moran_telemetry_clear", false,\n'
            "            R.string.moran_telemetry_clear_summary\n"
            "        )\n\n"
            "        val swipeTrailStyle = enumList(\n"
            '            R.string.swipe_trail_style, "swipe_trail_style", SwipeTrailStyle.ThemeRibbon\n'
            "        ) { moranSwipeEnabled.getValue() }\n\n"
            "        val oneHandedMode = enumList(\n"
            '            R.string.one_handed_mode, "one_handed_mode", OneHandedMode.Right\n'
            "        )\n\n"
            "        val oneHandedWidthPercent = int(\n"
            '            R.string.one_handed_width_percent, "one_handed_width_percent", 83, 60, 97, "%"\n'
            "        ) { oneHandedMode.getValue() != OneHandedMode.Off }\n\n"
            "        val oneHandedHorizontalBias = int(\n"
            '            R.string.one_handed_horizontal_bias, "one_handed_horizontal_bias", 100, 0, 100, "%"\n'
            "        ) { oneHandedMode.getValue() != OneHandedMode.Off }\n\n"
            "        val oneHandedModeLandscape = enumList(\n"
            '            R.string.one_handed_mode_landscape, "one_handed_mode_landscape", OneHandedMode.Off\n'
            "        )\n\n"
            "        val oneHandedWidthPercentLandscape = int(\n"
            '            R.string.one_handed_width_percent_landscape, "one_handed_width_percent_landscape", 52, 32, 97, "%"\n'
            "        ) { oneHandedModeLandscape.getValue() != OneHandedMode.Off }\n\n"
            "        val oneHandedHorizontalBiasLandscape = int(\n"
            '            R.string.one_handed_horizontal_bias_landscape, "one_handed_horizontal_bias_landscape", 100, 0, 100, "%"\n'
            "        ) { oneHandedModeLandscape.getValue() != OneHandedMode.Off }\n\n"
            "        val tapHeatmapMode = enumList(\n"
            '            R.string.tap_heatmap_mode, "tap_heatmap_mode", TapHeatmapMode.Standard\n'
            "        )\n\n"
            "        val brokenCodeMode = enumList(\n"
            '            R.string.broken_code_mode, "broken_code_mode", BrokenCodeMode.ChipOnly\n'
            "        )\n\n"
            "        val tapAdaptiveBiasEnabled = switch(\n"
            '            R.string.tap_adaptive_bias_enabled, "tap_adaptive_bias_enabled", true,\n'
            "            R.string.tap_adaptive_bias_summary\n"
            "        )\n\n"
            "        val tapAdaptiveBiasReset = switch(\n"
            '            R.string.tap_adaptive_bias_reset, "tap_adaptive_bias_reset", false,\n'
            "            R.string.tap_adaptive_bias_reset_summary\n"
            "        ) { tapAdaptiveBiasEnabled.getValue() }\n\n"
            "        val tapDebugOverlayEnabled = switch(\n"
            '            R.string.tap_debug_overlay_enabled, "tap_debug_overlay_enabled", false,\n'
            "            R.string.tap_debug_overlay_summary\n"
            "        )\n",
        )
    )
    # 兼容 v0.3.0 补丁树：增补 moranOpenSyllableEnabled 与 moranTelemetryClear
    print(
        patch_once(
            app_prefs,
            "val moranOpenSyllableEnabled =",
            '        val moranSwipeEnabled = switch(\n'
            '            R.string.moran_swipe_enabled, "moran_swipe_enabled", true\n'
            "        )\n\n"
            "        val moranTelemetryEnabled = switch(\n"
            '            R.string.moran_telemetry_enabled, "moran_telemetry_enabled", false,\n'
            "            R.string.moran_telemetry_enabled_summary\n"
            "        )\n",
            '        val moranSwipeEnabled = switch(\n'
            '            R.string.moran_swipe_enabled, "moran_swipe_enabled", true\n'
            "        )\n\n"
            "        val moranOpenSyllableEnabled = switch(\n"
            '            R.string.moran_open_syllable_enabled, "moran_open_syllable_enabled", true,\n'
            "            R.string.moran_open_syllable_enabled_summary\n"
            "        ) { moranSwipeEnabled.getValue() }\n\n"
            "        val moranLivePreviewEnabled = switch(\n"
            '            R.string.moran_live_preview_enabled, "moran_live_preview_enabled", true,\n'
            "            R.string.moran_live_preview_enabled_summary\n"
            "        ) { moranSwipeEnabled.getValue() }\n\n"
            "        val moranPersonalAdaptEnabled = switch(\n"
            '            R.string.moran_personal_adapt_enabled, "moran_personal_adapt_enabled", true,\n'
            "            R.string.moran_personal_adapt_enabled_summary\n"
            "        ) { moranSwipeEnabled.getValue() }\n\n"
            "        val moranTelemetryEnabled = switch(\n"
            '            R.string.moran_telemetry_enabled, "moran_telemetry_enabled", false,\n'
            "            R.string.moran_telemetry_enabled_summary\n"
            "        )\n\n"
            "        val moranTelemetryClear = switch(\n"
            '            R.string.moran_telemetry_clear, "moran_telemetry_clear", false,\n'
            "            R.string.moran_telemetry_clear_summary\n"
            "        )\n",
        )
    )
    # 兼容老版本补丁树：把旧 65..95 范围升到 60..97 并补 oneHandedHorizontalBias
    print(
        patch_once(
            app_prefs,
            "val oneHandedHorizontalBias =",
            '        val oneHandedWidthPercent = int(\n'
            '            R.string.one_handed_width_percent, "one_handed_width_percent", 83, 65, 95, "%"\n'
            "        ) { oneHandedMode.getValue() != OneHandedMode.Off }\n",
            '        val oneHandedWidthPercent = int(\n'
            '            R.string.one_handed_width_percent, "one_handed_width_percent", 83, 60, 97, "%"\n'
            "        ) { oneHandedMode.getValue() != OneHandedMode.Off }\n\n"
            "        val oneHandedHorizontalBias = int(\n"
            '            R.string.one_handed_horizontal_bias, "one_handed_horizontal_bias", 100, 0, 100, "%"\n'
            "        ) { oneHandedMode.getValue() != OneHandedMode.Off }\n\n"
            "        val oneHandedModeLandscape = enumList(\n"
            '            R.string.one_handed_mode_landscape, "one_handed_mode_landscape", OneHandedMode.Off\n'
            "        )\n\n"
            "        val oneHandedWidthPercentLandscape = int(\n"
            '            R.string.one_handed_width_percent_landscape, "one_handed_width_percent_landscape", 52, 32, 97, "%"\n'
            "        ) { oneHandedModeLandscape.getValue() != OneHandedMode.Off }\n\n"
            "        val oneHandedHorizontalBiasLandscape = int(\n"
            '            R.string.one_handed_horizontal_bias_landscape, "one_handed_horizontal_bias_landscape", 100, 0, 100, "%"\n'
            "        ) { oneHandedModeLandscape.getValue() != OneHandedMode.Off }\n\n"
            "        val tapHeatmapMode = enumList(\n"
            '            R.string.tap_heatmap_mode, "tap_heatmap_mode", TapHeatmapMode.Standard\n'
            "        )\n\n"
            "        val brokenCodeMode = enumList(\n"
            '            R.string.broken_code_mode, "broken_code_mode", BrokenCodeMode.ChipOnly\n'
            "        )\n\n"
            "        val tapAdaptiveBiasEnabled = switch(\n"
            '            R.string.tap_adaptive_bias_enabled, "tap_adaptive_bias_enabled", true,\n'
            "            R.string.tap_adaptive_bias_summary\n"
            "        )\n\n"
            "        val tapAdaptiveBiasReset = switch(\n"
            '            R.string.tap_adaptive_bias_reset, "tap_adaptive_bias_reset", false,\n'
            "            R.string.tap_adaptive_bias_reset_summary\n"
            "        ) { tapAdaptiveBiasEnabled.getValue() }\n\n"
            "        val tapDebugOverlayEnabled = switch(\n"
            '            R.string.tap_debug_overlay_enabled, "tap_debug_overlay_enabled", false,\n'
            "            R.string.tap_debug_overlay_summary\n"
            "        )\n",
        )
    )
    # 兼容 v0.3.0 补丁树：增补 moranOpenSyllableEnabled 与 moranTelemetryClear
    print(
        patch_once(
            app_prefs,
            "val moranOpenSyllableEnabled =",
            '        val moranSwipeEnabled = switch(\n'
            '            R.string.moran_swipe_enabled, "moran_swipe_enabled", true\n'
            "        )\n\n"
            "        val moranTelemetryEnabled = switch(\n"
            '            R.string.moran_telemetry_enabled, "moran_telemetry_enabled", false,\n'
            "            R.string.moran_telemetry_enabled_summary\n"
            "        )\n",
            '        val moranSwipeEnabled = switch(\n'
            '            R.string.moran_swipe_enabled, "moran_swipe_enabled", true\n'
            "        )\n\n"
            "        val moranOpenSyllableEnabled = switch(\n"
            '            R.string.moran_open_syllable_enabled, "moran_open_syllable_enabled", true,\n'
            "            R.string.moran_open_syllable_enabled_summary\n"
            "        ) { moranSwipeEnabled.getValue() }\n\n"
            "        val moranLivePreviewEnabled = switch(\n"
            '            R.string.moran_live_preview_enabled, "moran_live_preview_enabled", true,\n'
            "            R.string.moran_live_preview_enabled_summary\n"
            "        ) { moranSwipeEnabled.getValue() }\n\n"
            "        val moranPersonalAdaptEnabled = switch(\n"
            '            R.string.moran_personal_adapt_enabled, "moran_personal_adapt_enabled", true,\n'
            "            R.string.moran_personal_adapt_enabled_summary\n"
            "        ) { moranSwipeEnabled.getValue() }\n\n"
            "        val moranTelemetryEnabled = switch(\n"
            '            R.string.moran_telemetry_enabled, "moran_telemetry_enabled", false,\n'
            "            R.string.moran_telemetry_enabled_summary\n"
            "        )\n\n"
            "        val moranTelemetryClear = switch(\n"
            '            R.string.moran_telemetry_clear, "moran_telemetry_clear", false,\n'
            "            R.string.moran_telemetry_clear_summary\n"
            "        )\n",
        )
    )

    # 兼容 v0.4.0 / v0.5.0 补丁树：增补 moranLivePreviewEnabled 与 moranPersonalAdaptEnabled
    print(
        patch_once(
            app_prefs,
            "val moranLivePreviewEnabled =",
            "        val moranOpenSyllableEnabled = switch(\n"
            '            R.string.moran_open_syllable_enabled, "moran_open_syllable_enabled", true,\n'
            "            R.string.moran_open_syllable_enabled_summary\n"
            "        ) { moranSwipeEnabled.getValue() }\n",
            "        val moranOpenSyllableEnabled = switch(\n"
            '            R.string.moran_open_syllable_enabled, "moran_open_syllable_enabled", true,\n'
            "            R.string.moran_open_syllable_enabled_summary\n"
            "        ) { moranSwipeEnabled.getValue() }\n\n"
            "        val moranLivePreviewEnabled = switch(\n"
            '            R.string.moran_live_preview_enabled, "moran_live_preview_enabled", true,\n'
            "            R.string.moran_live_preview_enabled_summary\n"
            "        ) { moranSwipeEnabled.getValue() }\n\n"
            "        val moranPersonalAdaptEnabled = switch(\n"
            '            R.string.moran_personal_adapt_enabled, "moran_personal_adapt_enabled", true,\n'
            "            R.string.moran_personal_adapt_enabled_summary\n"
            "        ) { moranSwipeEnabled.getValue() }\n",
        )
    )
    # 兼容 v0.6.0 补丁树：增补 moranEnglishSwipeEnabled
    print(
        patch_once(
            app_prefs,
            "val moranEnglishSwipeEnabled =",
            "        val moranPersonalAdaptEnabled = switch(\n"
            '            R.string.moran_personal_adapt_enabled, "moran_personal_adapt_enabled", true,\n'
            "            R.string.moran_personal_adapt_enabled_summary\n"
            "        ) { moranSwipeEnabled.getValue() }\n",
            "        val moranPersonalAdaptEnabled = switch(\n"
            '            R.string.moran_personal_adapt_enabled, "moran_personal_adapt_enabled", true,\n'
            "            R.string.moran_personal_adapt_enabled_summary\n"
            "        ) { moranSwipeEnabled.getValue() }\n\n"
            "        val moranEnglishSwipeEnabled = switch(\n"
            '            R.string.moran_english_swipe_enabled, "moran_english_swipe_enabled", true,\n'
            "            R.string.moran_english_swipe_enabled_summary\n"
            "        ) { moranSwipeEnabled.getValue() }\n",
        )
    )
    # 兼容 v0.6.1 补丁树：增补独立清空个人活词典按钮 moranPersonalLexiconClear
    print(
        patch_once(
            app_prefs,
            "val moranPersonalLexiconClear =",
            "        val moranPersonalAdaptEnabled = switch(\n"
            '            R.string.moran_personal_adapt_enabled, "moran_personal_adapt_enabled", true,\n'
            "            R.string.moran_personal_adapt_enabled_summary\n"
            "        ) { moranSwipeEnabled.getValue() }\n",
            "        val moranPersonalAdaptEnabled = switch(\n"
            '            R.string.moran_personal_adapt_enabled, "moran_personal_adapt_enabled", true,\n'
            "            R.string.moran_personal_adapt_enabled_summary\n"
            "        ) { moranSwipeEnabled.getValue() }\n\n"
            "        val moranPersonalLexiconClear = switch(\n"
            '            R.string.moran_personal_lexicon_clear, "moran_personal_lexicon_clear", false,\n'
            "            R.string.moran_personal_lexicon_clear_summary\n"
            "        ) { moranSwipeEnabled.getValue() }\n",
        )
    )
    # 兼容 v0.7.2 补丁树：增补 M6-A 中文态中英混滑与 M6-B .gram 跨码语境重排开关
    print(
        patch_once(
            app_prefs,
            "val moranMixedEnglishSwipeEnabled =",
            "        val moranEnglishSwipeEnabled = switch(\n"
            '            R.string.moran_english_swipe_enabled, "moran_english_swipe_enabled", true,\n'
            "            R.string.moran_english_swipe_enabled_summary\n"
            "        ) { moranSwipeEnabled.getValue() }\n",
            "        val moranEnglishSwipeEnabled = switch(\n"
            '            R.string.moran_english_swipe_enabled, "moran_english_swipe_enabled", true,\n'
            "            R.string.moran_english_swipe_enabled_summary\n"
            "        ) { moranSwipeEnabled.getValue() }\n\n"
            "        val moranMixedEnglishSwipeEnabled = switch(\n"
            '            R.string.moran_mixed_english_swipe_enabled, "moran_mixed_english_swipe_enabled", true,\n'
            "            R.string.moran_mixed_english_swipe_enabled_summary\n"
            "        ) { moranSwipeEnabled.getValue() }\n\n"
            "        val moranGrammarRerankEnabled = switch(\n"
            '            R.string.moran_grammar_rerank_enabled, "moran_grammar_rerank_enabled", true,\n'
            "            R.string.moran_grammar_rerank_enabled_summary\n"
            "        ) { moranSwipeEnabled.getValue() }\n",
        )
    )

    # 5.5) FcitxInputMethodService.kt: 调整框激活时放开顶部 onComputeInsets，防拉高/抬升撞顶截断
    ims_file = app_java / "input/FcitxInputMethodService.kt"
    print(
        patch_once(
            ims_file,
            "isResizeModeActive == true",
            "        if (inputDeviceMgr.isVirtualKeyboard) {\n"
            "            inputView?.keyboardView?.getLocationInWindow(inputViewLocation)\n"
            "            outInsets.apply {\n"
            "                contentTopInsets = inputViewLocation[1]\n"
            "                visibleTopInsets = inputViewLocation[1]\n"
            "                touchableInsets = Insets.TOUCHABLE_INSETS_VISIBLE\n"
            "            }\n",
            "        if (inputDeviceMgr.isVirtualKeyboard) {\n"
            "            if (inputView?.isResizeModeActive == true) {\n"
            "                outInsets.apply {\n"
            "                    contentTopInsets = 0\n"
            "                    visibleTopInsets = 0\n"
            "                    touchableInsets = Insets.TOUCHABLE_INSETS_VISIBLE\n"
            "                }\n"
            "            } else {\n"
            "                inputView?.keyboardView?.getLocationInWindow(inputViewLocation)\n"
            "                outInsets.apply {\n"
            "                    contentTopInsets = inputViewLocation[1]\n"
            "                    visibleTopInsets = inputViewLocation[1]\n"
            "                    touchableInsets = Insets.TOUCHABLE_INSETS_VISIBLE\n"
            "                }\n"
            "            }\n",
        )
    )

    # 5.6) ToolButton.kt & ButtonsBarUi.kt: 顶部展开工具栏新增「自由调整键盘」入口按钮（全宽模式也能一键呼出）
    tool_btn = app_java / "input/bar/ui/ToolButton.kt"
    print(
        patch_once(
            tool_btn,
            "fun setIconDrawable(",
            "    fun setIcon(@DrawableRes icon: Int) {\n"
            "        image.imageResource = icon\n"
            "    }\n",
            "    fun setIcon(@DrawableRes icon: Int) {\n"
            "        image.imageResource = icon\n"
            "    }\n\n"
            "    fun setIconDrawable(drawable: android.graphics.drawable.Drawable) {\n"
            "        image.imageTintList = null\n"
            "        image.setImageDrawable(drawable)\n"
            "    }\n",
        )
    )
    btns_ui = app_java / "input/bar/ui/idle/ButtonsBarUi.kt"
    print(
        patch_once(
            btns_ui,
            "val oneHandedResizeButton =",
            "    val clipboardButton = toolButton(R.drawable.ic_clipboard).apply {\n"
            "        contentDescription = ctx.getString(R.string.clipboard)\n"
            "    }\n",
            "    val clipboardButton = toolButton(R.drawable.ic_clipboard).apply {\n"
            "        contentDescription = ctx.getString(R.string.clipboard)\n"
            "    }\n\n"
            "    val oneHandedResizeButton = toolButton(R.drawable.ic_baseline_more_horiz_24).apply {\n"
            "        contentDescription = ctx.getString(R.string.one_handed_mode)\n"
            "        setIconDrawable(\n"
            "            org.fcitx.fcitx5.android.input.moran.MoranVectorIconDrawable(\n"
            "                org.fcitx.fcitx5.android.input.moran.MoranSideIconKind.ONE_HANDED_QUICK,\n"
            "                theme.altKeyTextColor,\n"
            "                ctx.dp(1.65f),\n"
            "                ctx.dp(22),\n"
            "                0.42f\n"
            "            )\n"
            "        )\n"
            "    }\n",
        )
    )

    # 6) InputView.kt: 自由单手模式 + 留白侧边三快捷按钮 + 120Hz GPU 硬件矩阵可视化调整浮层
    input_view = app_java / "input/InputView.kt"
    print(
        patch_once(
            input_view,
            "import org.fcitx.fcitx5.android.input.moran.MoranOneHandedLayout",
            "import android.graphics.Point\n",
            "import android.graphics.Point\n"
            "import android.graphics.RectF\n"
            "import org.fcitx.fcitx5.android.input.moran.MoranOneHandedLayout\n"
            "import org.fcitx.fcitx5.android.input.moran.MoranOneHandedResizeOverlayView\n"
            "import org.fcitx.fcitx5.android.input.moran.MoranOneHandedSideBar\n"
            "import org.fcitx.fcitx5.android.input.moran.OneHandedGeometry\n",
        )
    )
    print(
        patch_once(
            input_view,
            "import org.fcitx.fcitx5.android.input.keyboard.OneHandedMode",
            "import org.fcitx.fcitx5.android.input.keyboard.KeyboardWindow\n",
            "import org.fcitx.fcitx5.android.input.keyboard.KeyboardWindow\n"
            "import org.fcitx.fcitx5.android.input.keyboard.OneHandedMode\n",
        )
    )
    print(
        patch_once(
            input_view,
            "MoranOneHandedSideBar(",
            "    // use clickable view as padding, so MotionEvent can be split to padding view and keyboard view\n"
            "    private val leftPaddingSpace = view(::View) {\n"
            "        setOnClickListener(placeholderOnClickListener)\n"
            "    }\n"
            "    private val rightPaddingSpace = view(::View) {\n"
            "        setOnClickListener(placeholderOnClickListener)\n"
            "    }\n",
            "    // MoranSwipe M4: single-handed blank-side quick action bars (Expand / Flip / Free Resize)\n"
            "    private val leftPaddingSpace = MoranOneHandedSideBar(\n"
            "        context = service,\n"
            "        theme = theme,\n"
            "        isLeftSide = true,\n"
            "        onExpandFull = { expandToFullWidth() },\n"
            "        onFlipHand = { flipOneHandedSide() },\n"
            "        onEnterResize = { enterResizeMode() }\n"
            "    )\n"
            "    private val rightPaddingSpace = MoranOneHandedSideBar(\n"
            "        context = service,\n"
            "        theme = theme,\n"
            "        isLeftSide = false,\n"
            "        onExpandFull = { expandToFullWidth() },\n"
            "        onFlipHand = { flipOneHandedSide() },\n"
            "        onEnterResize = { enterResizeMode() }\n"
            "    )\n\n"
            "    var isResizeModeActive: Boolean = false\n"
            "        private set\n\n"
            "    private var suppressSizeUpdate: Boolean = false\n",
        )
    )
    print(
        patch_once(
            input_view,
            "private val oneHandedHorizontalBias = keyboardPrefs.oneHandedHorizontalBias",
            "    private val keyboardBottomPaddingLandscape = keyboardPrefs.keyboardBottomPaddingLandscape\n\n"
            "    private val advancedPrefs = AppPrefs.getInstance().advanced\n"
            "    private val keyboardHeightPercentBase = advancedPrefs.keyboardHeightPercentBase\n\n"
            "    private val keyboardSizePrefs = listOf(\n"
            "        keyboardHeightPercent,\n"
            "        keyboardHeightPercentLandscape,\n"
            "        keyboardSidePadding,\n"
            "        keyboardSidePaddingLandscape,\n"
            "        keyboardBottomPadding,\n"
            "        keyboardBottomPaddingLandscape,\n"
            "        keyboardHeightPercentBase,\n"
            "    )\n",
            "    private val keyboardBottomPaddingLandscape = keyboardPrefs.keyboardBottomPaddingLandscape\n"
            "    private val oneHandedMode = keyboardPrefs.oneHandedMode\n"
            "    private val oneHandedWidthPercent = keyboardPrefs.oneHandedWidthPercent\n"
            "    private val oneHandedHorizontalBias = keyboardPrefs.oneHandedHorizontalBias\n"
            "    private val oneHandedModeLandscape = keyboardPrefs.oneHandedModeLandscape\n"
            "    private val oneHandedWidthPercentLandscape = keyboardPrefs.oneHandedWidthPercentLandscape\n"
            "    private val oneHandedHorizontalBiasLandscape = keyboardPrefs.oneHandedHorizontalBiasLandscape\n\n"
            "    private val advancedPrefs = AppPrefs.getInstance().advanced\n"
            "    private val keyboardHeightPercentBase = advancedPrefs.keyboardHeightPercentBase\n\n"
            "    private val keyboardSizePrefs = listOf(\n"
            "        keyboardHeightPercent,\n"
            "        keyboardHeightPercentLandscape,\n"
            "        keyboardSidePadding,\n"
            "        keyboardSidePaddingLandscape,\n"
            "        keyboardBottomPadding,\n"
            "        keyboardBottomPaddingLandscape,\n"
            "        oneHandedMode,\n"
            "        oneHandedWidthPercent,\n"
            "        oneHandedHorizontalBias,\n"
            "        oneHandedModeLandscape,\n"
            "        oneHandedWidthPercentLandscape,\n"
            "        oneHandedHorizontalBiasLandscape,\n"
            "        keyboardHeightPercentBase,\n"
            "    )\n",
        )
    )
    print(
        patch_once(
            input_view,
            "private val keyboardHeightBasePx: Int",
            "    private val keyboardHeightPx: Int\n"
            "        get() {\n"
            "            val baseType = keyboardHeightPercentBase.getValue()\n"
            "            val base = when (baseType) {\n"
            "                DisplayMetrics -> resources.displayMetrics.heightPixels\n"
            "                RealSize -> Point().also {\n"
            "                    @Suppress(\"DEPRECATION\")\n"
            "                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {\n"
            "                        context.display\n"
            "                    } else {\n"
            "                        context.windowManager.defaultDisplay\n"
            "                    }.getRealSize(it)\n"
            "                }.y\n"
            "            }\n"
            "            val percent = when (resources.configuration.orientation) {\n"
            "                Configuration.ORIENTATION_LANDSCAPE -> keyboardHeightPercentLandscape\n"
            "                else -> keyboardHeightPercent\n"
            "            }.getValue()\n"
            "            Timber.d(\"keyboardHeightPx get(): baseType=${baseType}, base=${base}, percent=${percent}\")\n"
            "            return base * percent / 100\n"
            "        }\n",
            "    private val keyboardHeightBasePx: Int\n"
            "        get() {\n"
            "            val baseType = keyboardHeightPercentBase.getValue()\n"
            "            return when (baseType) {\n"
            "                DisplayMetrics -> resources.displayMetrics.heightPixels\n"
            "                RealSize -> Point().also {\n"
            "                    @Suppress(\"DEPRECATION\")\n"
            "                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {\n"
            "                        context.display\n"
            "                    } else {\n"
            "                        context.windowManager.defaultDisplay\n"
            "                    }.getRealSize(it)\n"
            "                }.y\n"
            "            }\n"
            "        }\n\n"
            "    private val keyboardHeightPx: Int\n"
            "        get() {\n"
            "            val base = keyboardHeightBasePx\n"
            "            val percent = when (resources.configuration.orientation) {\n"
            "                Configuration.ORIENTATION_LANDSCAPE -> keyboardHeightPercentLandscape\n"
            "                else -> keyboardHeightPercent\n"
            "            }.getValue()\n"
            "            return base * percent / 100\n"
            "        }\n",
        )
    )
    print(
        patch_once(
            input_view,
            "if (suppressSizeUpdate) return@OnChangeListener",
            "    @Keep\n"
            "    private val onKeyboardSizeChangeListener = ManagedPreferenceProvider.OnChangeListener { key ->\n"
            "        if (keyboardSizePrefs.any { it.key == key }) {\n"
            "            updateKeyboardSize()\n"
            "        }\n"
            "    }\n",
            "    @Keep\n"
            "    private val onKeyboardSizeChangeListener = ManagedPreferenceProvider.OnChangeListener { key ->\n"
            "        if (suppressSizeUpdate) return@OnChangeListener\n"
            "        if (key == oneHandedMode.key) {\n"
            "            val m = oneHandedMode.getValue()\n"
            "            val b = oneHandedHorizontalBias.getValue()\n"
            "            if (m == OneHandedMode.Left && b > 50) {\n"
            "                suppressSizeUpdate = true\n"
            "                oneHandedHorizontalBias.setValue(100 - b)\n"
            "                suppressSizeUpdate = false\n"
            "            } else if (m == OneHandedMode.Right && b < 50) {\n"
            "                suppressSizeUpdate = true\n"
            "                oneHandedHorizontalBias.setValue(100 - b)\n"
            "                suppressSizeUpdate = false\n"
            "            }\n"
            "        } else if (key == oneHandedModeLandscape.key) {\n"
            "            val m = oneHandedModeLandscape.getValue()\n"
            "            val b = oneHandedHorizontalBiasLandscape.getValue()\n"
            "            if (m == OneHandedMode.Left && b > 50) {\n"
            "                suppressSizeUpdate = true\n"
            "                oneHandedHorizontalBiasLandscape.setValue(100 - b)\n"
            "                suppressSizeUpdate = false\n"
            "            } else if (m == OneHandedMode.Right && b < 50) {\n"
            "                suppressSizeUpdate = true\n"
            "                oneHandedHorizontalBiasLandscape.setValue(100 - b)\n"
            "                suppressSizeUpdate = false\n"
            "            }\n"
            "        }\n"
            "        if (keyboardSizePrefs.any { it.key == key }) {\n"
            "            updateKeyboardSize()\n"
            "        }\n"
            "    }\n\n"
            "    private val resizeOverlay = MoranOneHandedResizeOverlayView(\n"
            "        context = service,\n"
            "        theme = theme,\n"
            "        getHeightBasePx = { keyboardHeightBasePx },\n"
            "        getBarHeightPx = { kawaiiBar.view.height.takeIf { it > 0 } ?: dp(KawaiiBarComponent.HEIGHT) },\n"
            "        getBottomAnchorY = {\n"
            "            val navMargin = (bottomPaddingSpace.layoutParams as? MarginLayoutParams)?.bottomMargin ?: 0\n"
            "            (height - navMargin).toFloat()\n"
            "        },\n"
            "        onPreviewTransform = { baseRect, curRect -> applyResizePreviewTransform(baseRect, curRect) },\n"
            "        onClearPreviewTransform = { clearResizePreviewTransform() },\n"
            "        onCommitGeometry = { geom -> commitOneHandedGeometry(geom) },\n"
            "        onResetGeometry = { resetOneHandedGeometry() },\n"
            "        onFinishResize = { exitResizeMode() },\n"
            "        isLandscapeProvider = { isLandscapeOrientation() }\n"
            "    )\n",
        )
    )
    print(
        patch_once(
            input_view,
            "// MoranSwipe M4 sidebar vertically centered with keyboard body",
            "            add(leftPaddingSpace, lParams {\n"
            "                below(kawaiiBar.view)\n"
            "                startOfParent()\n"
            "                bottomOfParent()\n"
            "            })\n"
            "            add(rightPaddingSpace, lParams {\n"
            "                below(kawaiiBar.view)\n"
            "                endOfParent()\n"
            "                bottomOfParent()\n"
            "            })\n"
            "            add(windowManager.view, lParams {\n"
            "                below(kawaiiBar.view)\n"
            "                above(bottomPaddingSpace)\n"
            "                /**\n"
            "                 * set start and end constrain in [updateKeyboardSize]\n"
            "                 */\n"
            "            })\n"
            "            add(bottomPaddingSpace, lParams {\n"
            "                startToEndOf(leftPaddingSpace)\n"
            "                endToStartOf(rightPaddingSpace)\n"
            "                bottomOfParent()\n"
            "            })\n",
            "            // MoranSwipe M4 sidebar vertically centered with keyboard body\n"
            "            add(leftPaddingSpace, lParams {\n"
            "                below(kawaiiBar.view)\n"
            "                above(bottomPaddingSpace)\n"
            "                startOfParent()\n"
            "            })\n"
            "            add(rightPaddingSpace, lParams {\n"
            "                below(kawaiiBar.view)\n"
            "                above(bottomPaddingSpace)\n"
            "                endOfParent()\n"
            "            })\n"
            "            add(windowManager.view, lParams {\n"
            "                below(kawaiiBar.view)\n"
            "                above(bottomPaddingSpace)\n"
            "                /**\n"
            "                 * set start and end constrain in [updateKeyboardSize]\n"
            "                 */\n"
            "            })\n"
            "            add(bottomPaddingSpace, lParams {\n"
            "                startOfParent()\n"
            "                endOfParent()\n"
            "                bottomOfParent()\n"
            "            })\n",
        )
    )
    print(
        patch_once(
            input_view,
            "add(resizeOverlay, lParams(matchParent, matchParent)",
            "        add(popup.root, lParams(matchParent, matchParent) {\n"
            "            centerVertically()\n"
            "            centerHorizontally()\n"
            "        })\n",
            "        add(popup.root, lParams(matchParent, matchParent) {\n"
            "            centerVertically()\n"
            "            centerHorizontally()\n"
            "        })\n"
            "        add(resizeOverlay, lParams(matchParent, matchParent) {\n"
            "            centerVertically()\n"
            "            centerHorizontally()\n"
            "        })\n"
            "        kawaiiBar.onRequestOneHandedQuickToggle = { quickEnterOneHandedOrResize() }\n"
            "        kawaiiBar.onRequestOneHandedResize = { enterResizeMode() }\n",
        )
    )
    print(
        patch_once(
            input_view,
            "// MoranSwipe M4 free one-handed layout & sidebars",
            "        val sidePadding = keyboardSidePaddingPx\n"
            "        if (sidePadding == 0) {\n"
            "            // hide side padding space views when unnecessary\n"
            "            leftPaddingSpace.visibility = GONE\n"
            "            rightPaddingSpace.visibility = GONE\n"
            "            windowManager.view.updateLayoutParams<LayoutParams> {\n"
            "                startToEnd = unset\n"
            "                endToStart = unset\n"
            "                startOfParent()\n"
            "                endOfParent()\n"
            "            }\n"
            "        } else {\n"
            "            leftPaddingSpace.visibility = VISIBLE\n"
            "            rightPaddingSpace.visibility = VISIBLE\n"
            "            leftPaddingSpace.updateLayoutParams {\n"
            "                width = sidePadding\n"
            "            }\n"
            "            rightPaddingSpace.updateLayoutParams {\n"
            "                width = sidePadding\n"
            "            }\n"
            "            windowManager.view.updateLayoutParams<LayoutParams> {\n"
            "                startToStart = unset\n"
            "                endToEnd = unset\n"
            "                startToEndOf(leftPaddingSpace)\n"
            "                endToStartOf(rightPaddingSpace)\n"
            "            }\n"
            "        }\n"
            "        preedit.ui.root.setPadding(sidePadding, 0, sidePadding, 0)\n"
            "        kawaiiBar.view.setPadding(sidePadding, 0, sidePadding, 0)\n"
            "    }\n",
            "        // MoranSwipe M4 free one-handed layout & sidebars (portrait & landscape/tablet independent)\n"
            "        val isLandscape = isLandscapeOrientation()\n"
            "        val mode = activeOneHandedModePref().getValue()\n"
            "        val screenW = resources.displayMetrics.widthPixels\n"
            "        val pad = MoranOneHandedLayout.computePaddingPx(\n"
            "            screenWidthPx = screenW,\n"
            "            mode = mode,\n"
            "            widthPercent = activeOneHandedWidthPref().getValue(),\n"
            "            horizontalBiasPercent = activeOneHandedBiasPref().getValue(),\n"
            "            defaultSidePaddingPx = keyboardSidePaddingPx,\n"
            "            minSideBarWidthPx = dp(44),\n"
            "            isLandscape = isLandscape\n"
            "        )\n"
            "        val leftPad = pad.leftPadPx\n"
            "        val rightPad = pad.rightPadPx\n"
            "        if (leftPad > 0) {\n"
            "            leftPaddingSpace.visibility = VISIBLE\n"
            "            leftPaddingSpace.updateLayoutParams { width = leftPad }\n"
            "            leftPaddingSpace.setButtonsVisible(pad.showLeftSideBar && !isResizeModeActive)\n"
            "        } else {\n"
            "            leftPaddingSpace.setButtonsVisible(false)\n"
            "            leftPaddingSpace.visibility = GONE\n"
            "        }\n"
            "        if (rightPad > 0) {\n"
            "            rightPaddingSpace.visibility = VISIBLE\n"
            "            rightPaddingSpace.updateLayoutParams { width = rightPad }\n"
            "            rightPaddingSpace.setButtonsVisible(pad.showRightSideBar && !isResizeModeActive)\n"
            "        } else {\n"
            "            rightPaddingSpace.setButtonsVisible(false)\n"
            "            rightPaddingSpace.visibility = GONE\n"
            "        }\n"
            "        windowManager.view.updateLayoutParams<LayoutParams> {\n"
            "            if (leftPad > 0) {\n"
            "                startToStart = unset\n"
            "                startToEndOf(leftPaddingSpace)\n"
            "            } else {\n"
            "                startToEnd = unset\n"
            "                startOfParent()\n"
            "            }\n"
            "            if (rightPad > 0) {\n"
            "                endToEnd = unset\n"
            "                endToStartOf(rightPaddingSpace)\n"
            "            } else {\n"
            "                endToStart = unset\n"
            "                endOfParent()\n"
            "            }\n"
            "        }\n"
            "        preedit.ui.root.setPadding(leftPad, 0, rightPad, 0)\n"
            "        kawaiiBar.view.setPadding(leftPad, 0, rightPad, 0)\n"
            "    }\n\n"
            "    private fun isLandscapeOrientation(): Boolean =\n"
            "        resources.configuration.orientation == Configuration.ORIENTATION_LANDSCAPE\n\n"
            "    private fun activeOneHandedModePref() =\n"
            "        if (isLandscapeOrientation()) oneHandedModeLandscape else oneHandedMode\n\n"
            "    private fun activeOneHandedWidthPref() =\n"
            "        if (isLandscapeOrientation()) oneHandedWidthPercentLandscape else oneHandedWidthPercent\n\n"
            "    private fun activeOneHandedBiasPref() =\n"
            "        if (isLandscapeOrientation()) oneHandedHorizontalBiasLandscape else oneHandedHorizontalBias\n\n"
            "    private fun activeHeightPercentPref() =\n"
            "        if (isLandscapeOrientation()) keyboardHeightPercentLandscape else keyboardHeightPercent\n\n"
            "    private fun activeBottomPaddingPref() =\n"
            "        if (isLandscapeOrientation()) keyboardBottomPaddingLandscape else keyboardBottomPadding\n\n"
            "    private fun currentGeometry(): OneHandedGeometry = OneHandedGeometry(\n"
            "        mode = activeOneHandedModePref().getValue(),\n"
            "        widthPercent = activeOneHandedWidthPref().getValue(),\n"
            "        heightPercent = activeHeightPercentPref().getValue(),\n"
            "        horizontalBiasPercent = activeOneHandedBiasPref().getValue(),\n"
            "        bottomPaddingDp = activeBottomPaddingPref().getValue()\n"
            "    )\n\n"
            "    private fun expandToFullWidth() {\n"
            "        activeOneHandedModePref().setValue(OneHandedMode.Off)\n"
            "    }\n\n"
            "    /** 工具栏一键按钮（横竖屏独立记忆）：全宽态一步恢复上次单手模式；已在单手态则进入自由调整框。 */\n"
            "    fun quickEnterOneHandedOrResize() {\n"
            "        val modePref = activeOneHandedModePref()\n"
            "        if (modePref.getValue() == OneHandedMode.Off) {\n"
            "            val targetMode = MoranOneHandedLayout.restoreOneHandedMode(activeOneHandedBiasPref().getValue())\n"
            "            modePref.setValue(targetMode)\n"
            "        } else {\n"
            "            enterResizeMode()\n"
            "        }\n"
            "    }\n\n"
            "    private fun flipOneHandedSide() {\n"
            "        val modePref = activeOneHandedModePref()\n"
            "        val biasPref = activeOneHandedBiasPref()\n"
            "        val (newMode, newBias) = MoranOneHandedLayout.flipHand(\n"
            "            modePref.getValue(),\n"
            "            biasPref.getValue()\n"
            "        )\n"
            "        suppressSizeUpdate = true\n"
            "        modePref.setValue(newMode)\n"
            "        biasPref.setValue(newBias)\n"
            "        suppressSizeUpdate = false\n"
            "        updateKeyboardSize()\n"
            "    }\n\n"
            "    fun enterResizeMode() {\n"
            "        if (isResizeModeActive) return\n"
            "        isResizeModeActive = true\n"
            "        leftPaddingSpace.setButtonsVisible(false)\n"
            "        rightPaddingSpace.setButtonsVisible(false)\n"
            "        (keyboardView as? android.view.ViewGroup)?.apply {\n"
            "            clipChildren = false\n"
            "            clipToPadding = false\n"
            "        }\n"
            "        clipChildren = false\n"
            "        windowManager.view.alpha = 0.52f\n"
            "        kawaiiBar.view.alpha = 0.52f\n"
            "        customBackground.alpha = 0.35f\n"
            "        resizeOverlay.visibility = VISIBLE\n"
            "        resizeOverlay.bringToFront()\n"
            "        service.window?.window?.decorView?.requestLayout()\n"
            "        post { syncResizeOverlayToCurrentBounds() }\n"
            "    }\n\n"
            "    fun exitResizeMode() {\n"
            "        if (!isResizeModeActive) return\n"
            "        isResizeModeActive = false\n"
            "        clearResizePreviewTransform()\n"
            "        windowManager.view.alpha = 1f\n"
            "        kawaiiBar.view.alpha = 1f\n"
            "        customBackground.alpha = 1f\n"
            "        (keyboardView as? android.view.ViewGroup)?.apply {\n"
            "            clipChildren = true\n"
            "            clipToPadding = true\n"
            "        }\n"
            "        clipChildren = true\n"
            "        resizeOverlay.visibility = GONE\n"
            "        updateKeyboardSize()\n"
            "        service.window?.window?.decorView?.requestLayout()\n"
            "    }\n\n"
            "    private fun syncResizeOverlayToCurrentBounds() {\n"
            "        if (!isResizeModeActive) return\n"
            "        val kvTop = keyboardView.top.toFloat()\n"
            "        val left = windowManager.view.left.toFloat()\n"
            "        val right = windowManager.view.right.toFloat()\n"
            "        val bottom = kvTop + windowManager.view.bottom.toFloat()\n"
            "        if (right > left && bottom > kvTop) {\n"
            "            resizeOverlay.syncToTargetRect(RectF(left, kvTop, right, bottom), currentGeometry())\n"
            "        }\n"
            "    }\n\n"
            "    private fun applyResizePreviewTransform(baseRect: RectF, curRect: RectF) {\n"
            "        if (baseRect.width() <= 1f || baseRect.height() <= 1f) return\n"
            "        val sx = curRect.width() / baseRect.width()\n"
            "        val sy = curRect.height() / baseRect.height()\n"
            "        val tx = curRect.left - baseRect.left\n"
            "        val ty = curRect.top - baseRect.top\n"
            "        val barH = kawaiiBar.view.height.toFloat()\n\n"
            "        windowManager.view.pivotX = 0f\n"
            "        windowManager.view.pivotY = 0f\n"
            "        windowManager.view.scaleX = sx\n"
            "        windowManager.view.scaleY = sy\n"
            "        windowManager.view.translationX = tx\n"
            "        windowManager.view.translationY = ty + barH * (sy - 1f)\n\n"
            "        kawaiiBar.view.pivotX = baseRect.left\n"
            "        kawaiiBar.view.pivotY = 0f\n"
            "        kawaiiBar.view.scaleX = sx\n"
            "        kawaiiBar.view.scaleY = sy\n"
            "        kawaiiBar.view.translationX = tx\n"
            "        kawaiiBar.view.translationY = ty\n"
            "    }\n\n"
            "    private fun clearResizePreviewTransform() {\n"
            "        for (v in arrayOf(windowManager.view, kawaiiBar.view)) {\n"
            "            v.scaleX = 1f\n"
            "            v.scaleY = 1f\n"
            "            v.translationX = 0f\n"
            "            v.translationY = 0f\n"
            "        }\n"
            "    }\n\n"
            "    private fun commitOneHandedGeometry(geom: OneHandedGeometry) {\n"
            "        val isLand = isLandscapeOrientation()\n"
            "        suppressSizeUpdate = true\n"
            "        activeOneHandedModePref().setValue(geom.mode)\n"
            "        if (geom.mode != OneHandedMode.Off) {\n"
            "            activeOneHandedWidthPref().setValue(\n"
            "                geom.widthPercent.coerceIn(\n"
            "                    MoranOneHandedLayout.minWidthPercent(isLand),\n"
            "                    MoranOneHandedLayout.MAX_ONE_HANDED_WIDTH_PERCENT\n"
            "                )\n"
            "            )\n"
            "            activeOneHandedBiasPref().setValue(geom.horizontalBiasPercent.coerceIn(0, 100))\n"
            "        }\n"
            "        activeHeightPercentPref().setValue(\n"
            "            geom.heightPercent.coerceIn(\n"
            "                MoranOneHandedLayout.minHeightPercent(isLand),\n"
            "                MoranOneHandedLayout.maxHeightPercent(isLand)\n"
            "            )\n"
            "        )\n"
            "        activeBottomPaddingPref().setValue(\n"
            "            geom.bottomPaddingDp.coerceIn(\n"
            "                MoranOneHandedLayout.MIN_BOTTOM_PADDING_DP,\n"
            "                MoranOneHandedLayout.MAX_BOTTOM_PADDING_DP\n"
            "            )\n"
            "        )\n"
            "        suppressSizeUpdate = false\n"
            "        updateKeyboardSize()\n"
            "        post { syncResizeOverlayToCurrentBounds() }\n"
            "    }\n\n"
            "    private fun resetOneHandedGeometry() {\n"
            "        commitOneHandedGeometry(MoranOneHandedLayout.defaultGeometry(isLandscapeOrientation()))\n"
            "    }\n",
        )
    )
    print(
        patch_once(
            input_view,
            "if (isResizeModeActive) exitResizeMode()",
            "    fun startInput(info: EditorInfo, capFlags: CapabilityFlags, restarting: Boolean = false) {\n",
            "    fun startInput(info: EditorInfo, capFlags: CapabilityFlags, restarting: Boolean = false) {\n"
            "        if (isResizeModeActive) exitResizeMode()\n",
        )
    )
    # 兼容 v0.6.1 补丁树：在 InputView 顶栏 KawaiiBar 上方叠放居中防遮挡预览药丸与英文 Top-4 多候选替换条
    print(
        patch_once(
            input_view,
            "import org.fcitx.fcitx5.android.input.moran.MoranSwipePreviewBannerView",
            "import org.fcitx.fcitx5.android.input.moran.MoranOneHandedSideBar\n",
            "import org.fcitx.fcitx5.android.input.moran.MoranOneHandedSideBar\n"
            "import org.fcitx.fcitx5.android.input.moran.MoranSwipePreviewBannerView\n",
        )
    )
    print(
        patch_once(
            input_view,
            "import org.fcitx.fcitx5.android.input.moran.MoranEnglishCandidateBarView",
            "import org.fcitx.fcitx5.android.input.moran.MoranSwipePreviewBannerView\n",
            "import org.fcitx.fcitx5.android.input.moran.MoranEnglishCandidateBarView\n"
            "import org.fcitx.fcitx5.android.input.moran.MoranSwipePreviewBannerView\n",
        )
    )
    print(
        patch_once(
            input_view,
            "private val swipePreviewBanner =",
            "    private var suppressSizeUpdate: Boolean = false\n",
            "    private var suppressSizeUpdate: Boolean = false\n\n"
            "    private val swipePreviewBanner = MoranSwipePreviewBannerView(service, theme)\n",
        )
    )
    print(
        patch_once(
            input_view,
            "private val englishCandidateBar =",
            "    private val swipePreviewBanner = MoranSwipePreviewBannerView(service, theme)\n",
            "    private val swipePreviewBanner = MoranSwipePreviewBannerView(service, theme)\n"
            "    private val englishCandidateBar = MoranEnglishCandidateBarView(\n"
            "        service,\n"
            "        theme,\n"
            "        onSelectCandidate = { idx -> kawaiiBar.selectEnglishSwipeCandidate(idx) },\n"
            "        onDismiss = { kawaiiBar.dismissEnglishSwipeCandidates() }\n"
            "    )\n",
        )
    )
    print(
        patch_once(
            input_view,
            "add(swipePreviewBanner,",
            "            add(bottomPaddingSpace, lParams {\n"
            "                startOfParent()\n"
            "                endOfParent()\n"
            "                bottomOfParent()\n"
            "            })\n",
            "            add(bottomPaddingSpace, lParams {\n"
            "                startOfParent()\n"
            "                endOfParent()\n"
            "                bottomOfParent()\n"
            "            })\n"
            "            add(swipePreviewBanner, lParams(matchParent, dp(KawaiiBarComponent.HEIGHT)) {\n"
            "                topOfParent()\n"
            "                centerHorizontally()\n"
            "            })\n",
        )
    )
    print(
        patch_once(
            input_view,
            "add(englishCandidateBar,",
            "            add(swipePreviewBanner, lParams(matchParent, dp(KawaiiBarComponent.HEIGHT)) {\n",
            "            add(englishCandidateBar, lParams(matchParent, dp(KawaiiBarComponent.HEIGHT)) {\n"
            "                topOfParent()\n"
            "                centerHorizontally()\n"
            "            })\n"
            "            add(swipePreviewBanner, lParams(matchParent, dp(KawaiiBarComponent.HEIGHT)) {\n",
        )
    )
    print(
        patch_once(
            input_view,
            "kawaiiBar.onSwipePreviewChanged =",
            "        kawaiiBar.onRequestOneHandedResize = { enterResizeMode() }\n",
            "        kawaiiBar.onRequestOneHandedResize = { enterResizeMode() }\n"
            "        kawaiiBar.onSwipePreviewChanged = { text, cancelArmed ->\n"
            "            if (text != null || cancelArmed) {\n"
            "                kawaiiBar.dismissEnglishSwipeCandidates()\n"
            "            }\n"
            "            swipePreviewBanner.updateState(text, cancelArmed)\n"
            "        }\n"
            "        kawaiiBar.onEnglishCandidatesChanged = { state -> englishCandidateBar.updateState(state) }\n",
        )
    )
    if "kawaiiBar.onEnglishCandidatesChanged =" not in input_view.read_text(encoding="utf-8"):
        iv_txt = input_view.read_text(encoding="utf-8")
        old_single = "        kawaiiBar.onSwipePreviewChanged = { text, cancelArmed -> swipePreviewBanner.updateState(text, cancelArmed) }\n"
        if old_single in iv_txt:
            print(
                patch_once(
                    input_view,
                    "kawaiiBar.onEnglishCandidatesChanged =",
                    old_single,
                    "        kawaiiBar.onSwipePreviewChanged = { text, cancelArmed ->\n"
                    "            if (text != null || cancelArmed) {\n"
                    "                kawaiiBar.dismissEnglishSwipeCandidates()\n"
                    "            }\n"
                    "            swipePreviewBanner.updateState(text, cancelArmed)\n"
                    "        }\n"
                    "        kawaiiBar.onEnglishCandidatesChanged = { state -> englishCandidateBar.updateState(state) }\n",
                )
            )
        else:
            print(
                patch_once(
                    input_view,
                    "kawaiiBar.onEnglishCandidatesChanged =",
                    "            swipePreviewBanner.updateState(text, cancelArmed)\n"
                    "        }\n",
                    "            swipePreviewBanner.updateState(text, cancelArmed)\n"
                    "        }\n"
                    "        kawaiiBar.onEnglishCandidatesChanged = { state -> englishCandidateBar.updateState(state) }\n",
                )
            )
    print(
        patch_once(
            input_view,
            "swipePreviewBanner.setPadding(leftPad, 0, rightPad, 0)",
            "        kawaiiBar.view.setPadding(leftPad, 0, rightPad, 0)\n",
            "        kawaiiBar.view.setPadding(leftPad, 0, rightPad, 0)\n"
            "        swipePreviewBanner.setPadding(leftPad, 0, rightPad, 0)\n",
        )
    )
    print(
        patch_once(
            input_view,
            "englishCandidateBar.setPadding(leftPad, 0, rightPad, 0)",
            "        swipePreviewBanner.setPadding(leftPad, 0, rightPad, 0)\n",
            "        swipePreviewBanner.setPadding(leftPad, 0, rightPad, 0)\n"
            "        englishCandidateBar.setPadding(leftPad, 0, rightPad, 0)\n",
        )
    )
    print(
        patch_once(
            input_view,
            "swipePreviewBanner.updateState(null, false)",
            "        if (isResizeModeActive) exitResizeMode()\n",
            "        if (isResizeModeActive) exitResizeMode()\n"
            "        swipePreviewBanner.updateState(null, false)\n",
        )
    )
    print(
        patch_once(
            input_view,
            "kawaiiBar.dismissEnglishSwipeCandidates()",
            "        swipePreviewBanner.updateState(null, false)\n",
            "        swipePreviewBanner.updateState(null, false)\n"
            "        kawaiiBar.dismissEnglishSwipeCandidates()\n",
        )
    )

    # 7) KeyAction.kt: 新增滑行与备选编码切换 Action
    key_action = app_java / "input/keyboard/KeyAction.kt"
    print(
        patch_once(
            key_action,
            "data class MoranSwipeAction",
            "import org.fcitx.fcitx5.android.input.picker.PickerWindow\n\n"
            "sealed class KeyAction {\n",
            "import org.fcitx.fcitx5.android.input.moran.MoranSwipeCandidate\n"
            "import org.fcitx.fcitx5.android.input.moran.MoranSwipeCoordinator\n"
            "import org.fcitx.fcitx5.android.input.moran.MoranSwipeTrace\n"
            "import org.fcitx.fcitx5.android.input.picker.PickerWindow\n\n"
            "sealed class KeyAction {\n\n"
            "    data class MoranSwipeAction(\n"
            "        val candidates: List<MoranSwipeCandidate>,\n"
            "        val trace: MoranSwipeTrace? = null,\n"
            "        val adaptMeta: MoranSwipeCoordinator.PendingAdaptMeta? = null\n"
            "    ) : KeyAction()\n\n"
            "    data class MoranSwipeSelectAltAction(val candidateIndex: Int) : KeyAction()\n\n"
            "    data class MoranBrokenCodeAutoFixAction(\n"
            "        val rawCode: String,\n"
            "        val fixedCode: String,\n"
            "        val fixedPreview: String\n"
            "    ) : KeyAction()\n",
        )
    )
    # 兼容 v0.6.0 补丁树：新增 MoranEnglishSwipeAction 与 MoranEnglishSelectAltAction
    print(
        patch_once(
            key_action,
            "data class MoranEnglishSwipeAction",
            "    data class MoranSwipeSelectAltAction(val candidateIndex: Int) : KeyAction()\n",
            "    data class MoranSwipeSelectAltAction(val candidateIndex: Int) : KeyAction()\n\n"
            "    data class MoranEnglishSwipeAction(\n"
            "        val words: List<String>,\n"
            "        val autoSpace: Boolean = true\n"
            "    ) : KeyAction()\n\n"
            "    data class MoranEnglishSelectAltAction(val candidateIndex: Int) : KeyAction()\n",
        )
    )
    # 兼容 v0.6.1 初版补丁树：将单英文词 Action 升级为多候选列表并补 MoranEnglishSelectAltAction
    print(
        patch_once(
            key_action,
            "data class MoranEnglishSelectAltAction",
            "    data class MoranEnglishSwipeAction(\n"
            "        val word: String,\n"
            "        val autoSpace: Boolean = true\n"
            "    ) : KeyAction()\n",
            "    data class MoranEnglishSwipeAction(\n"
            "        val words: List<String>,\n"
            "        val autoSpace: Boolean = true\n"
            "    ) : KeyAction()\n\n"
            "    data class MoranEnglishSelectAltAction(val candidateIndex: Int) : KeyAction()\n",
        )
    )
    # 兼容 v0.4.0 / v0.5.0 补丁树：给 MoranSwipeAction 增补 adaptMeta 字段
    print(
        patch_once(
            key_action,
            "val adaptMeta: MoranSwipeCoordinator.PendingAdaptMeta?",
            "import org.fcitx.fcitx5.android.input.moran.MoranSwipeCandidate\n"
            "import org.fcitx.fcitx5.android.input.moran.MoranSwipeTrace\n"
            "import org.fcitx.fcitx5.android.input.picker.PickerWindow\n\n"
            "sealed class KeyAction {\n\n"
            "    data class MoranSwipeAction(\n"
            "        val candidates: List<MoranSwipeCandidate>,\n"
            "        val trace: MoranSwipeTrace? = null\n"
            "    ) : KeyAction()\n",
            "import org.fcitx.fcitx5.android.input.moran.MoranSwipeCandidate\n"
            "import org.fcitx.fcitx5.android.input.moran.MoranSwipeCoordinator\n"
            "import org.fcitx.fcitx5.android.input.moran.MoranSwipeTrace\n"
            "import org.fcitx.fcitx5.android.input.picker.PickerWindow\n\n"
            "sealed class KeyAction {\n\n"
            "    data class MoranSwipeAction(\n"
            "        val candidates: List<MoranSwipeCandidate>,\n"
            "        val trace: MoranSwipeTrace? = null,\n"
            "        val adaptMeta: MoranSwipeCoordinator.PendingAdaptMeta? = null\n"
            "    ) : KeyAction()\n",
        )
    )

    # 8) TextKeyboard.kt: 挂载 MoranSwipeGestureController 并覆写 dispatchTouchEvent
    text_kb = app_java / "input/keyboard/TextKeyboard.kt"
    print(
        patch_once(
            text_kb,
            "import org.fcitx.fcitx5.android.input.moran.MoranSwipeGestureController",
            "import android.view.View\n",
            "import android.view.MotionEvent\n"
            "import android.view.View\n"
            "import org.fcitx.fcitx5.android.input.moran.BrokenCodeCorrectionMode\n"
            "import org.fcitx.fcitx5.android.input.moran.MoranInputContextGuard\n"
            "import org.fcitx.fcitx5.android.input.moran.MoranKeyboardContext\n"
            "import org.fcitx.fcitx5.android.input.moran.MoranSwipeGestureController\n"
            "import org.fcitx.fcitx5.android.input.moran.MoranSwipeOverlayView\n"
            "import org.fcitx.fcitx5.android.input.moran.MoranTapDebugOverlayView\n"
            "import org.fcitx.fcitx5.android.input.moran.MoranTelemetryRecorder\n"
            "import org.fcitx.fcitx5.android.input.moran.RecordedTapPoint\n"
            "import org.fcitx.fcitx5.android.input.moran.TapBiasBucket\n",
        )
    )
    print(
        patch_once(
            text_kb,
            "private val swipeController",
            "    private val keepLettersUppercase by AppPrefs.getInstance().keyboard.keepLettersUppercase\n",
            "    private val keepLettersUppercase by AppPrefs.getInstance().keyboard.keepLettersUppercase\n"
            "    private val moranSwipeEnabled by AppPrefs.getInstance().keyboard.moranSwipeEnabled\n"
            "    private val moranOpenSyllableEnabled by AppPrefs.getInstance().keyboard.moranOpenSyllableEnabled\n"
            "    private val moranLivePreviewEnabled by AppPrefs.getInstance().keyboard.moranLivePreviewEnabled\n"
            "    private val moranPersonalAdaptEnabled by AppPrefs.getInstance().keyboard.moranPersonalAdaptEnabled\n"
            "    private val moranTelemetryEnabledPref = AppPrefs.getInstance().keyboard.moranTelemetryEnabled\n"
            "    private val moranTelemetryEnabled by moranTelemetryEnabledPref\n"
            "    private val moranTelemetryClear = AppPrefs.getInstance().keyboard.moranTelemetryClear\n"
            "    private val tapHeatmapMode by AppPrefs.getInstance().keyboard.tapHeatmapMode\n"
            "    private val brokenCodeMode by AppPrefs.getInstance().keyboard.brokenCodeMode\n"
            "    private val tapAdaptiveBiasEnabled by AppPrefs.getInstance().keyboard.tapAdaptiveBiasEnabled\n"
            "    private val tapAdaptiveBiasReset = AppPrefs.getInstance().keyboard.tapAdaptiveBiasReset\n"
            "    private val tapDebugOverlayEnabled by AppPrefs.getInstance().keyboard.tapDebugOverlayEnabled\n"
            "    private val telemetryRecorder = MoranTelemetryRecorder.getInstance(context)\n\n"
            "    private fun triggerClearTelemetryFiles() {\n"
            "        moranTelemetryClear.setValue(false)\n"
            "        telemetryRecorder.clearAllFilesAsync { deleted ->\n"
            "            post {\n"
            "                android.widget.Toast.makeText(\n"
            "                    context.applicationContext,\n"
            "                    context.getString(R.string.moran_telemetry_cleared_toast, deleted),\n"
            "                    android.widget.Toast.LENGTH_SHORT\n"
            "                ).show()\n"
            "            }\n"
            "        }\n"
            "    }\n\n"
            "    @Keep\n"
            "    private val moranTelemetryEnabledListener = ManagedPreference.OnChangeListener<Boolean> { _, enabled ->\n"
            "        telemetryRecorder.setEnabled(enabled)\n"
            "        swipeController.captureTrace = enabled && !moranSwipeSuspendedForPassword\n"
            "    }\n\n"
            "    @Keep\n"
            "    private val moranTelemetryClearListener = ManagedPreference.OnChangeListener<Boolean> { _, trigger ->\n"
            "        if (trigger) triggerClearTelemetryFiles()\n"
            "    }\n\n"
            "    var moranSwipeSuspendedForPassword: Boolean = false\n"
            "    var onBrokenCodeSuggestionChip: ((rawCode: String, fixedCode: String, fixedPreview: String) -> Unit)? = null\n\n"
            "    private val tapStrokeBuffer = ArrayList<RecordedTapPoint>(12)\n"
            "    private var tapSessionHadBackspace = false\n"
            "    private var tapSessionHadBrokenFix = false\n"
            "    private var lastBrokenEvalCode = \"\"\n\n"
            "    private val swipeController = MoranSwipeGestureController(\n"
            "        context = context,\n"
            "        keyboardRoot = this,\n"
            "        onDispatchNativeTouch = { nativeEv -> super.dispatchTouchEvent(nativeEv) },\n"
            "        onSwipeDecoded = { candidates, trace, adaptMeta ->\n"
            "            clearTapStrokeSession()\n"
            "            onAction(KeyAction.MoranSwipeAction(candidates, trace, adaptMeta), KeyActionListener.Source.Keyboard)\n"
            "        }\n"
            "    ).apply {\n"
            "        layoutContextProvider = { alphaW, alphaH ->\n"
            "            val dm = context.resources.displayMetrics\n"
            "            val kp = AppPrefs.getInstance().keyboard\n"
            "            val isLand = context.resources.configuration.orientation == android.content.res.Configuration.ORIENTATION_LANDSCAPE\n"
            "            MoranKeyboardContext(\n"
            "                screenW = dm.widthPixels,\n"
            "                screenH = dm.heightPixels,\n"
            "                density = dm.density,\n"
            "                alphaW = alphaW,\n"
            "                alphaH = alphaH,\n"
            "                oneHandedMode = (if (isLand) kp.oneHandedModeLandscape else kp.oneHandedMode).getValue().name,\n"
            "                widthPercent = (if (isLand) kp.oneHandedWidthPercentLandscape else kp.oneHandedWidthPercent).getValue(),\n"
            "                heightPercent = (if (isLand) kp.keyboardHeightPercentLandscape else kp.keyboardHeightPercent).getValue(),\n"
            "                horizontalBias = (if (isLand) kp.oneHandedHorizontalBiasLandscape else kp.oneHandedHorizontalBias).getValue(),\n"
            "                bottomPaddingDp = (if (isLand) kp.keyboardBottomPaddingLandscape else kp.keyboardBottomPadding).getValue()\n"
            "            )\n"
            "        }\n"
            "        oneHandedBucketProvider = {\n"
            "            val kp = AppPrefs.getInstance().keyboard\n"
            "            val isLand = context.resources.configuration.orientation == android.content.res.Configuration.ORIENTATION_LANDSCAPE\n"
            "            TapBiasBucket.fromOneHandedModeName((if (isLand) kp.oneHandedModeLandscape else kp.oneHandedMode).getValue().name)\n"
            "        }\n"
            "        onLetterTapSample = { sample ->\n"
            "            telemetryRecorder.onLetterTapSample(sample)\n"
            "        }\n"
            "        onLetterTapCommitted = { pt ->\n"
            "            if (tapStrokeBuffer.size < 12) {\n"
            "                tapStrokeBuffer.add(pt)\n"
            "            }\n"
            "        }\n"
            "    }\n\n"
            "    fun bindSwipeOverlay(overlay: MoranSwipeOverlayView?, debugOverlay: MoranTapDebugOverlayView? = null) {\n"
            "        swipeController.overlayView = overlay\n"
            "        swipeController.debugOverlayView = debugOverlay\n"
            "        swipeController.tapDebugOverlayEnabled = tapDebugOverlayEnabled\n"
            "        swipeController.refreshDebugHeatmap()\n"
            "    }\n\n"
            "    fun onTapBackspacePressed() {\n"
            "        tapSessionHadBackspace = true\n"
            "        telemetryRecorder.onTapBackspace()\n"
            "        if (tapStrokeBuffer.isNotEmpty()) {\n"
            "            tapStrokeBuffer.removeAt(tapStrokeBuffer.size - 1)\n"
            "        }\n"
            "    }\n\n"
            "    fun clearTapStrokeSession() {\n"
            "        tapStrokeBuffer.clear()\n"
            "        tapSessionHadBackspace = false\n"
            "        tapSessionHadBrokenFix = false\n"
            "        lastBrokenEvalCode = \"\"\n"
            "    }\n\n"
            "    fun updateFcitxTapContext(\n"
            "        rawPreedit: String,\n"
            "        isAsciiMode: Boolean,\n"
            "        isAuxGuarded: Boolean,\n"
            "        rimeHasValidWordCand: Boolean\n"
            "    ) {\n"
            "        swipeController.isPasswordSuspended = moranSwipeSuspendedForPassword\n"
            "        swipeController.isAsciiMode = isAsciiMode\n"
            "        swipeController.currentRawPreedit = rawPreedit\n"
            "        swipeController.isAuxGuardedAfterSwipe = isAuxGuarded\n"
            "        swipeController.tapHeatmapStrength = tapHeatmapMode.strength\n"
            "        swipeController.brokenCodeMode = brokenCodeMode.mode\n"
            "        swipeController.tapAdaptiveBiasEnabled = tapAdaptiveBiasEnabled\n"
            "        swipeController.tapDebugOverlayEnabled = tapDebugOverlayEnabled\n"
            "        swipeController.refreshDebugHeatmap()\n\n"
            "        val (ctxActive, prefix) = MoranInputContextGuard.extractMoranPrefix(\n"
            "            rawPreedit, isAsciiMode, moranSwipeSuspendedForPassword\n"
            "        )\n"
            "        if (!ctxActive || prefix.isEmpty()) return\n"
            "        val bcMode = brokenCodeMode.mode\n"
            "        if (bcMode == BrokenCodeCorrectionMode.Off || isAuxGuarded) return\n"
            "        if (prefix.length !in 4..10 || prefix == lastBrokenEvalCode) return\n"
            "        if (tapStrokeBuffer.size != prefix.length || !swipeController.hasGeometryReady()) return\n"
            "        val corrector = swipeController.engine.tapCorrector ?: return\n\n"
            "        lastBrokenEvalCode = prefix\n"
            "        val xs = DoubleArray(prefix.length) { tapStrokeBuffer[it].normX }\n"
            "        val ys = DoubleArray(prefix.length) { tapStrokeBuffer[it].normY }\n"
            "        val isLandBroken = context.resources.configuration.orientation == android.content.res.Configuration.ORIENTATION_LANDSCAPE\n"
            "        val bucket = TapBiasBucket.fromOneHandedModeName(\n"
            "            (if (isLandBroken) AppPrefs.getInstance().keyboard.oneHandedModeLandscape else AppPrefs.getInstance().keyboard.oneHandedMode).getValue().name\n"
            "        )\n"
            "        val best = corrector.redecodeBrokenCode(\n"
            "            tapXsNorm = xs,\n"
            "            tapYsNorm = ys,\n"
            "            rawCode = prefix,\n"
            "            keyCentersNorm = swipeController.copyNormalizedKeyCenters(),\n"
            "            keyWidthNorm = swipeController.currentKeyWidthNorm(),\n"
            "            keyHeightNorm = swipeController.currentKeyHeightNorm(),\n"
            "            keyWidthPx = swipeController.currentKeyWidthPx(),\n"
            "            keyHeightPx = swipeController.currentKeyHeightPx(),\n"
            "            density = context.resources.displayMetrics.density.toDouble(),\n"
            "            bucket = bucket,\n"
            "            useAdaptiveBias = tapAdaptiveBiasEnabled,\n"
            "            rimeHasValidWordCand = rimeHasValidWordCand\n"
            "        ) ?: return\n\n"
            "        tapSessionHadBrokenFix = true\n"
            "        if (bcMode == BrokenCodeCorrectionMode.AutoCorrect) {\n"
            "            onAction(\n"
            "                KeyAction.MoranBrokenCodeAutoFixAction(prefix, best.code, best.preview),\n"
            "                KeyActionListener.Source.Keyboard\n"
            "            )\n"
            "        } else {\n"
            "            onBrokenCodeSuggestionChip?.invoke(prefix, best.code, best.preview)\n"
            "        }\n"
            "    }\n\n"
            "    fun onFcitxPreeditBecameEmpty() {\n"
            "        if (\n"
            "            tapAdaptiveBiasEnabled &&\n"
            "            !moranSwipeSuspendedForPassword &&\n"
            "            !swipeController.isAsciiMode &&\n"
            "            !tapSessionHadBackspace &&\n"
            "            !tapSessionHadBrokenFix &&\n"
            "            tapStrokeBuffer.size >= 2\n"
            "        ) {\n"
            "            for (pt in tapStrokeBuffer) {\n"
            "                if (!pt.absorbed) {\n"
            "                    swipeController.engine.observeCleanTapBias(pt.bucket, pt.dxKw, pt.dyKh)\n"
            "                }\n"
            "            }\n"
            "        }\n"
            "        clearTapStrokeSession()\n"
            "        swipeController.currentRawPreedit = \"\"\n"
            "        swipeController.isAuxGuardedAfterSwipe = false\n"
            "        swipeController.refreshDebugHeatmap()\n"
            "    }\n\n"
            "    override fun dispatchTouchEvent(ev: MotionEvent): Boolean {\n"
            "        if (tapAdaptiveBiasReset.getValue()) {\n"
            "            swipeController.engine.resetAdaptiveTapBias()\n"
            "            tapAdaptiveBiasReset.setValue(false)\n"
            "        }\n"
            "        if (moranTelemetryClear.getValue()) {\n"
            "            triggerClearTelemetryFiles()\n"
            "        }\n"
            "        telemetryRecorder.setEnabled(moranTelemetryEnabled)\n"
            "        swipeController.isPasswordSuspended = moranSwipeSuspendedForPassword\n"
            "        swipeController.enabled = moranSwipeEnabled && !moranSwipeSuspendedForPassword\n"
            "        swipeController.openSyllableEnabled = moranOpenSyllableEnabled\n"
            "        swipeController.livePreviewEnabled = moranLivePreviewEnabled\n"
            "        swipeController.personalAdaptEnabled = moranPersonalAdaptEnabled\n"
            "        swipeController.captureTrace = moranTelemetryEnabled && !moranSwipeSuspendedForPassword\n"
            "        swipeController.tapHeatmapStrength = tapHeatmapMode.strength\n"
            "        swipeController.brokenCodeMode = brokenCodeMode.mode\n"
            "        swipeController.tapAdaptiveBiasEnabled = tapAdaptiveBiasEnabled\n"
            "        swipeController.tapDebugOverlayEnabled = tapDebugOverlayEnabled\n"
            "        if (swipeController.onDispatchTouchEvent(ev)) {\n"
            "            return true\n"
            "        }\n"
            "        return super.dispatchTouchEvent(ev)\n"
            "    }\n",
        )
    )
    print(
        patch_once(
            text_kb,
            "swipeController.warmup()",
            "    override fun onAttach() {\n"
            "        capsState = CapsState.None\n"
            "        updateCapsButtonIcon()\n"
            "        updateAlphabetKeys()\n"
            "    }\n",
            "    override fun onAttach() {\n"
            "        capsState = CapsState.None\n"
            "        updateCapsButtonIcon()\n"
            "        updateAlphabetKeys()\n"
            "        swipeController.warmup()\n"
            "    }\n",
        )
    )
    # 兼容 v0.3.0 补丁树：TextKeyboard 增补开放双拼开关、即时采样监听、一键清空采样与退格反悔联动
    print(
        patch_once(
            text_kb,
            "private val moranOpenSyllableEnabled",
            "    private val moranSwipeEnabled by AppPrefs.getInstance().keyboard.moranSwipeEnabled\n"
            "    private val moranTelemetryEnabled by AppPrefs.getInstance().keyboard.moranTelemetryEnabled\n"
            "    private val tapHeatmapMode by AppPrefs.getInstance().keyboard.tapHeatmapMode\n"
            "    private val brokenCodeMode by AppPrefs.getInstance().keyboard.brokenCodeMode\n"
            "    private val tapAdaptiveBiasEnabled by AppPrefs.getInstance().keyboard.tapAdaptiveBiasEnabled\n"
            "    private val tapAdaptiveBiasReset = AppPrefs.getInstance().keyboard.tapAdaptiveBiasReset\n"
            "    private val tapDebugOverlayEnabled by AppPrefs.getInstance().keyboard.tapDebugOverlayEnabled\n"
            "    private val telemetryRecorder = MoranTelemetryRecorder.getInstance(context)\n",
            "    private val moranSwipeEnabled by AppPrefs.getInstance().keyboard.moranSwipeEnabled\n"
            "    private val moranOpenSyllableEnabled by AppPrefs.getInstance().keyboard.moranOpenSyllableEnabled\n"
            "    private val moranLivePreviewEnabled by AppPrefs.getInstance().keyboard.moranLivePreviewEnabled\n"
            "    private val moranPersonalAdaptEnabled by AppPrefs.getInstance().keyboard.moranPersonalAdaptEnabled\n"
            "    private val moranTelemetryEnabledPref = AppPrefs.getInstance().keyboard.moranTelemetryEnabled\n"
            "    private val moranTelemetryEnabled by moranTelemetryEnabledPref\n"
            "    private val moranTelemetryClear = AppPrefs.getInstance().keyboard.moranTelemetryClear\n"
            "    private val tapHeatmapMode by AppPrefs.getInstance().keyboard.tapHeatmapMode\n"
            "    private val brokenCodeMode by AppPrefs.getInstance().keyboard.brokenCodeMode\n"
            "    private val tapAdaptiveBiasEnabled by AppPrefs.getInstance().keyboard.tapAdaptiveBiasEnabled\n"
            "    private val tapAdaptiveBiasReset = AppPrefs.getInstance().keyboard.tapAdaptiveBiasReset\n"
            "    private val tapDebugOverlayEnabled by AppPrefs.getInstance().keyboard.tapDebugOverlayEnabled\n"
            "    private val telemetryRecorder = MoranTelemetryRecorder.getInstance(context)\n\n"
            "    private fun triggerClearTelemetryFiles() {\n"
            "        moranTelemetryClear.setValue(false)\n"
            "        telemetryRecorder.clearAllFilesAsync { deleted ->\n"
            "            post {\n"
            "                android.widget.Toast.makeText(\n"
            "                    context.applicationContext,\n"
            "                    context.getString(R.string.moran_telemetry_cleared_toast, deleted),\n"
            "                    android.widget.Toast.LENGTH_SHORT\n"
            "                ).show()\n"
            "            }\n"
            "        }\n"
            "    }\n\n"
            "    @Keep\n"
            "    private val moranTelemetryEnabledListener = ManagedPreference.OnChangeListener<Boolean> { _, enabled ->\n"
            "        telemetryRecorder.setEnabled(enabled)\n"
            "        swipeController.captureTrace = enabled && !moranSwipeSuspendedForPassword\n"
            "    }\n\n"
            "    @Keep\n"
            "    private val moranTelemetryClearListener = ManagedPreference.OnChangeListener<Boolean> { _, trigger ->\n"
            "        if (trigger) triggerClearTelemetryFiles()\n"
            "    }\n",
        )
    )
    print(
        patch_once(
            text_kb,
            "telemetryRecorder.onTapBackspace()",
            "    fun onTapBackspacePressed() {\n"
            "        tapSessionHadBackspace = true\n",
            "    fun onTapBackspacePressed() {\n"
            "        tapSessionHadBackspace = true\n"
            "        telemetryRecorder.onTapBackspace()\n",
        )
    )
    print(
        patch_once(
            text_kb,
            "swipeController.openSyllableEnabled = moranOpenSyllableEnabled",
            "        if (tapAdaptiveBiasReset.getValue()) {\n"
            "            swipeController.engine.resetAdaptiveTapBias()\n"
            "            tapAdaptiveBiasReset.setValue(false)\n"
            "        }\n"
            "        telemetryRecorder.setEnabled(moranTelemetryEnabled)\n"
            "        swipeController.isPasswordSuspended = moranSwipeSuspendedForPassword\n"
            "        swipeController.enabled = moranSwipeEnabled && !moranSwipeSuspendedForPassword\n",
            "        if (tapAdaptiveBiasReset.getValue()) {\n"
            "            swipeController.engine.resetAdaptiveTapBias()\n"
            "            tapAdaptiveBiasReset.setValue(false)\n"
            "        }\n"
            "        if (moranTelemetryClear.getValue()) {\n"
            "            triggerClearTelemetryFiles()\n"
            "        }\n"
            "        telemetryRecorder.setEnabled(moranTelemetryEnabled)\n"
            "        swipeController.isPasswordSuspended = moranSwipeSuspendedForPassword\n"
            "        swipeController.enabled = moranSwipeEnabled && !moranSwipeSuspendedForPassword\n"
            "        swipeController.openSyllableEnabled = moranOpenSyllableEnabled\n"
            "        swipeController.livePreviewEnabled = moranLivePreviewEnabled\n"
            "        swipeController.personalAdaptEnabled = moranPersonalAdaptEnabled\n",
        )
    )
    print(
        patch_once(
            text_kb,
            "moranTelemetryEnabledPref.registerOnChangeListener(moranTelemetryEnabledListener)",
            "        showLangSwitchKey.registerOnChangeListener(showLangSwitchKeyListener)\n",
            "        showLangSwitchKey.registerOnChangeListener(showLangSwitchKeyListener)\n"
            "        moranTelemetryEnabledPref.registerOnChangeListener(moranTelemetryEnabledListener)\n"
            "        moranTelemetryClear.registerOnChangeListener(moranTelemetryClearListener)\n"
            "        if (moranTelemetryClear.getValue()) {\n"
            "            triggerClearTelemetryFiles()\n"
            "        }\n",
        )
    )

    # 兼容 v0.4.0 / v0.5.0 补丁树：TextKeyboard 增补实时预览与端侧个性自适应透传
    print(
        patch_once(
            text_kb,
            "private val moranLivePreviewEnabled",
            "    private val moranOpenSyllableEnabled by AppPrefs.getInstance().keyboard.moranOpenSyllableEnabled\n",
            "    private val moranOpenSyllableEnabled by AppPrefs.getInstance().keyboard.moranOpenSyllableEnabled\n"
            "    private val moranLivePreviewEnabled by AppPrefs.getInstance().keyboard.moranLivePreviewEnabled\n"
            "    private val moranPersonalAdaptEnabled by AppPrefs.getInstance().keyboard.moranPersonalAdaptEnabled\n",
        )
    )
    print(
        patch_once(
            text_kb,
            "onSwipeDecoded = { candidates, trace, adaptMeta ->",
            "        onSwipeDecoded = { candidates, trace ->\n"
            "            clearTapStrokeSession()\n"
            "            onAction(KeyAction.MoranSwipeAction(candidates, trace), KeyActionListener.Source.Keyboard)\n"
            "        }\n",
            "        onSwipeDecoded = { candidates, trace, adaptMeta ->\n"
            "            clearTapStrokeSession()\n"
            "            onAction(KeyAction.MoranSwipeAction(candidates, trace, adaptMeta), KeyActionListener.Source.Keyboard)\n"
            "        }\n",
        )
    )
    print(
        patch_once(
            text_kb,
            "swipeController.livePreviewEnabled = moranLivePreviewEnabled",
            "        swipeController.openSyllableEnabled = moranOpenSyllableEnabled\n",
            "        swipeController.openSyllableEnabled = moranOpenSyllableEnabled\n"
            "        swipeController.livePreviewEnabled = moranLivePreviewEnabled\n"
            "        swipeController.personalAdaptEnabled = moranPersonalAdaptEnabled\n",
        )
    )
    # 兼容 v0.6.0 补丁树：TextKeyboard 接入英文模式离线滑行开关、Shift/CapsState 联动与自动空格开关
    print(
        patch_once(
            text_kb,
            "import org.fcitx.fcitx5.android.input.moran.MoranEnglishSwipeHelper",
            "import org.fcitx.fcitx5.android.input.moran.MoranInputContextGuard\n",
            "import org.fcitx.fcitx5.android.input.moran.MoranEnglishSwipeHelper\n"
            "import org.fcitx.fcitx5.android.input.moran.MoranInputContextGuard\n",
        )
    )
    print(
        patch_once(
            text_kb,
            "private val moranEnglishSwipeEnabled",
            "    private val moranPersonalAdaptEnabled by AppPrefs.getInstance().keyboard.moranPersonalAdaptEnabled\n",
            "    private val moranPersonalAdaptEnabled by AppPrefs.getInstance().keyboard.moranPersonalAdaptEnabled\n"
            "    private val moranEnglishSwipeEnabled by AppPrefs.getInstance().keyboard.moranEnglishSwipeEnabled\n",
        )
    )
    print(
        patch_once(
            text_kb,
            "var moranAutoSpaceInEnglish: Boolean = true",
            "    var moranSwipeSuspendedForPassword: Boolean = false\n",
            "    var moranSwipeSuspendedForPassword: Boolean = false\n"
            "    var moranAutoSpaceInEnglish: Boolean = true\n",
        )
    )
    print(
        patch_once(
            text_kb,
            "onEnglishSwipeDecoded =",
            "        onLetterTapSample = { sample ->\n",
            "        capsModeProvider = {\n"
            "            when (capsState) {\n"
            "                CapsState.Once -> MoranEnglishSwipeHelper.CAPS_ONCE\n"
            "                CapsState.Lock -> MoranEnglishSwipeHelper.CAPS_LOCK\n"
            "                else -> MoranEnglishSwipeHelper.CAPS_NONE\n"
            "            }\n"
            "        }\n"
            "        onEnglishSwipeDecoded = { candidates, capsMode ->\n"
            "            val formattedWords = candidates\n"
            "                .mapNotNull { cand ->\n"
            "                    cand.preview.takeIf { it.isNotEmpty() }?.let {\n"
            "                        MoranEnglishSwipeHelper.applyCaps(it, capsMode)\n"
            "                    }\n"
            "                }\n"
            "                .distinct()\n"
            "                .take(4)\n"
            "            if (formattedWords.isNotEmpty()) {\n"
            "                if (capsMode == MoranEnglishSwipeHelper.CAPS_ONCE && capsState == CapsState.Once) {\n"
            "                    switchCapsState()\n"
            "                }\n"
            "                clearTapStrokeSession()\n"
            "                onAction(\n"
            "                    KeyAction.MoranEnglishSwipeAction(formattedWords, moranAutoSpaceInEnglish),\n"
            "                    KeyActionListener.Source.Keyboard\n"
            "                )\n"
            "            }\n"
            "        }\n"
            "        onLetterTapSample = { sample ->\n",
        )
    )
    # 兼容 v0.6.1 初版补丁树：将单英文词回调升级为 Top-4 去重多候选列表
    print(
        patch_once(
            text_kb,
            "val formattedWords = candidates",
            "        onEnglishSwipeDecoded = { candidates, capsMode ->\n"
            "            val rawWord = candidates.firstOrNull()?.preview\n"
            "            if (!rawWord.isNullOrEmpty()) {\n"
            "                val formatted = MoranEnglishSwipeHelper.applyCaps(rawWord, capsMode)\n"
            "                if (capsMode == MoranEnglishSwipeHelper.CAPS_ONCE && capsState == CapsState.Once) {\n"
            "                    switchCapsState()\n"
            "                }\n"
            "                clearTapStrokeSession()\n"
            "                onAction(\n"
            "                    KeyAction.MoranEnglishSwipeAction(formatted, moranAutoSpaceInEnglish),\n"
            "                    KeyActionListener.Source.Keyboard\n"
            "                )\n"
            "            }\n"
            "        }\n",
            "        onEnglishSwipeDecoded = { candidates, capsMode ->\n"
            "            val formattedWords = candidates\n"
            "                .mapNotNull { cand ->\n"
            "                    cand.preview.takeIf { it.isNotEmpty() }?.let {\n"
            "                        MoranEnglishSwipeHelper.applyCaps(it, capsMode)\n"
            "                    }\n"
            "                }\n"
            "                .distinct()\n"
            "                .take(4)\n"
            "            if (formattedWords.isNotEmpty()) {\n"
            "                if (capsMode == MoranEnglishSwipeHelper.CAPS_ONCE && capsState == CapsState.Once) {\n"
            "                    switchCapsState()\n"
            "                }\n"
            "                clearTapStrokeSession()\n"
            "                onAction(\n"
            "                    KeyAction.MoranEnglishSwipeAction(formattedWords, moranAutoSpaceInEnglish),\n"
            "                    KeyActionListener.Source.Keyboard\n"
            "                )\n"
            "            }\n"
            "        }\n",
        )
    )
    print(
        patch_once(
            text_kb,
            "swipeController.englishSwipeEnabled = moranEnglishSwipeEnabled",
            "        swipeController.personalAdaptEnabled = moranPersonalAdaptEnabled\n",
            "        swipeController.personalAdaptEnabled = moranPersonalAdaptEnabled\n"
            "        swipeController.englishSwipeEnabled = moranEnglishSwipeEnabled\n",
        )
    )
    # 兼容 v0.6.1 补丁树：TextKeyboard 注入 longPressDelay、顶栏预览回调与独立清空活词典开关
    print(
        patch_once(
            text_kb,
            "private val moranPersonalLexiconClear",
            "    private val tapAdaptiveBiasReset = AppPrefs.getInstance().keyboard.tapAdaptiveBiasReset\n",
            "    private val tapAdaptiveBiasReset = AppPrefs.getInstance().keyboard.tapAdaptiveBiasReset\n"
            "    private val moranPersonalLexiconClear = AppPrefs.getInstance().keyboard.moranPersonalLexiconClear\n",
        )
    )
    print(
        patch_once(
            text_kb,
            "private fun triggerClearPersonalLexicon()",
            "    @Keep\n"
            "    private val moranTelemetryClearListener = ManagedPreference.OnChangeListener<Boolean> { _, trigger ->\n"
            "        if (trigger) triggerClearTelemetryFiles()\n"
            "    }\n",
            "    private fun triggerClearPersonalLexicon() {\n"
            "        moranPersonalLexiconClear.setValue(false)\n"
            "        swipeController.engine.clearPersonalLexicon()\n"
            "        post {\n"
            "            android.widget.Toast.makeText(\n"
            "                context.applicationContext,\n"
            "                context.getString(R.string.moran_personal_lexicon_cleared_toast),\n"
            "                android.widget.Toast.LENGTH_SHORT\n"
            "            ).show()\n"
            "        }\n"
            "    }\n\n"
            "    private fun triggerResetThumbOffsets() {\n"
            "        tapAdaptiveBiasReset.setValue(false)\n"
            "        swipeController.engine.resetAdaptiveTapBias()\n"
            "        post {\n"
            "            android.widget.Toast.makeText(\n"
            "                context.applicationContext,\n"
            "                context.getString(R.string.tap_adaptive_bias_reset_toast),\n"
            "                android.widget.Toast.LENGTH_SHORT\n"
            "            ).show()\n"
            "        }\n"
            "    }\n\n"
            "    @Keep\n"
            "    private val moranTelemetryClearListener = ManagedPreference.OnChangeListener<Boolean> { _, trigger ->\n"
            "        if (trigger) triggerClearTelemetryFiles()\n"
            "    }\n\n"
            "    @Keep\n"
            "    private val moranPersonalLexiconClearListener = ManagedPreference.OnChangeListener<Boolean> { _, trigger ->\n"
            "        if (trigger) triggerClearPersonalLexicon()\n"
            "    }\n\n"
            "    @Keep\n"
            "    private val tapAdaptiveBiasResetListener = ManagedPreference.OnChangeListener<Boolean> { _, trigger ->\n"
            "        if (trigger) triggerResetThumbOffsets()\n"
            "    }\n",
        )
    )
    print(
        patch_once(
            text_kb,
            "var onLivePreviewChanged:",
            "    var onBrokenCodeSuggestionChip: ((rawCode: String, fixedCode: String, fixedPreview: String) -> Unit)? = null\n",
            "    var onBrokenCodeSuggestionChip: ((rawCode: String, fixedCode: String, fixedPreview: String) -> Unit)? = null\n"
            "    var onLivePreviewChanged: ((text: String?, cancelArmed: Boolean) -> Unit)? = null\n",
        )
    )
    print(
        patch_once(
            text_kb,
            "longPressDelayProvider =",
            "        capsModeProvider = {\n",
            "        longPressDelayProvider = {\n"
            "            AppPrefs.getInstance().keyboard.longPressDelay.getValue().toLong()\n"
            "        }\n"
            "        onLivePreviewChanged = { text, cancelArmed ->\n"
            "            this@TextKeyboard.onLivePreviewChanged?.invoke(text, cancelArmed)\n"
            "        }\n"
            "        capsModeProvider = {\n",
        )
    )
    print(
        patch_once(
            text_kb,
            "triggerResetThumbOffsets()",
            "        if (tapAdaptiveBiasReset.getValue()) {\n"
            "            swipeController.engine.resetAdaptiveTapBias()\n"
            "            tapAdaptiveBiasReset.setValue(false)\n"
            "        }\n",
            "        if (tapAdaptiveBiasReset.getValue()) {\n"
            "            triggerResetThumbOffsets()\n"
            "        }\n"
            "        if (moranPersonalLexiconClear.getValue()) {\n"
            "            triggerClearPersonalLexicon()\n"
            "        }\n",
        )
    )
    print(
        patch_once(
            text_kb,
            "moranPersonalLexiconClear.registerOnChangeListener",
            "        moranTelemetryClear.registerOnChangeListener(moranTelemetryClearListener)\n",
            "        moranTelemetryClear.registerOnChangeListener(moranTelemetryClearListener)\n"
            "        moranPersonalLexiconClear.registerOnChangeListener(moranPersonalLexiconClearListener)\n"
            "        tapAdaptiveBiasReset.registerOnChangeListener(tapAdaptiveBiasResetListener)\n"
            "        if (moranPersonalLexiconClear.getValue()) {\n"
            "            triggerClearPersonalLexicon()\n"
            "        }\n"
            "        if (tapAdaptiveBiasReset.getValue()) {\n"
            "            triggerResetThumbOffsets()\n"
            "        }\n",
        )
    )
    # v0.7.3 M6-A/B: TextKeyboard 接入中英混滑、.gram 跨码语境重排开关与光标前上文桥接
    print(
        patch_once(
            text_kb,
            "private val moranMixedEnglishSwipeEnabled",
            "    private val moranEnglishSwipeEnabled by AppPrefs.getInstance().keyboard.moranEnglishSwipeEnabled\n",
            "    private val moranEnglishSwipeEnabled by AppPrefs.getInstance().keyboard.moranEnglishSwipeEnabled\n"
            "    private val moranMixedEnglishSwipeEnabled by AppPrefs.getInstance().keyboard.moranMixedEnglishSwipeEnabled\n"
            "    private val moranGrammarRerankEnabled by AppPrefs.getInstance().keyboard.moranGrammarRerankEnabled\n",
        )
    )
    print(
        patch_once(
            text_kb,
            "var moranTextBeforeCursorProvider:",
            "    var onLivePreviewChanged: ((text: String?, cancelArmed: Boolean) -> Unit)? = null\n",
            "    var onLivePreviewChanged: ((text: String?, cancelArmed: Boolean) -> Unit)? = null\n"
            "    var moranTextBeforeCursorProvider: (() -> CharSequence?)? = null\n",
        )
    )
    print(
        patch_once(
            text_kb,
            "textBeforeCursorProvider =",
            "        capsModeProvider = {\n",
            "        textBeforeCursorProvider = {\n"
            "            this@TextKeyboard.moranTextBeforeCursorProvider?.invoke()\n"
            "        }\n"
            "        capsModeProvider = {\n",
        )
    )
    print(
        patch_once(
            text_kb,
            "swipeController.mixedEnglishSwipeEnabled = moranMixedEnglishSwipeEnabled",
            "        swipeController.englishSwipeEnabled = moranEnglishSwipeEnabled\n",
            "        swipeController.englishSwipeEnabled = moranEnglishSwipeEnabled\n"
            "        swipeController.mixedEnglishSwipeEnabled = moranMixedEnglishSwipeEnabled\n"
            "        swipeController.grammarRerankEnabled = moranGrammarRerankEnabled\n",
        )
    )

    # 9) KeyboardWindow.kt: 叠加 MoranSwipeOverlayView + MoranTapDebugOverlayView、订阅真实 preedit/ascii/candidate 流
    kb_win = app_java / "input/keyboard/KeyboardWindow.kt"
    print(
        patch_once(
            kb_win,
            "import org.fcitx.fcitx5.android.input.moran.MoranSwipeOverlayView",
            "import org.fcitx.fcitx5.android.core.CapabilityFlags\n",
            "import org.fcitx.fcitx5.android.core.Action\n"
            "import org.fcitx.fcitx5.android.core.CapabilityFlag\n"
            "import org.fcitx.fcitx5.android.core.CapabilityFlags\n"
            "import org.fcitx.fcitx5.android.core.FcitxEvent\n"
            "import org.fcitx.fcitx5.android.core.FormattedText\n"
            "import org.fcitx.fcitx5.android.input.moran.MoranInputContextGuard\n"
            "import org.fcitx.fcitx5.android.input.moran.MoranSwipeOverlayView\n"
            "import org.fcitx.fcitx5.android.input.moran.MoranTapDebugOverlayView\n"
            "import org.fcitx.fcitx5.android.input.moran.MoranTelemetryRecorder\n",
        )
    )
    print(
        patch_once(
            kb_win,
            "private lateinit var swipeOverlay: MoranSwipeOverlayView",
            "    private lateinit var keyboardView: FrameLayout\n",
            "    private lateinit var keyboardView: FrameLayout\n"
            "    private lateinit var swipeOverlay: MoranSwipeOverlayView\n"
            "    private lateinit var tapDebugOverlay: MoranTapDebugOverlayView\n"
            "    private var latestRawPreedit: String = \"\"\n"
            "    private var latestAsciiMode: Boolean = false\n"
            "    private var latestAsciiStatusChecked: Boolean? = null\n"
            "    private var latestImeEntry: InputMethodEntry? = null\n"
            "    private var latestRimeHasValidWordCand: Boolean = true\n",
        )
    )
    print(
        patch_once(
            kb_win,
            "swipeOverlay = MoranSwipeOverlayView(context, theme)",
            "    override fun onCreateView(): View {\n"
            "        keyboardView = context.frameLayout(R.id.keyboard_view)\n"
            "        attachLayout(TextKeyboard.Name)\n"
            "        return keyboardView\n"
            "    }\n",
            "    override fun onCreateView(): View {\n"
            "        keyboardView = context.frameLayout(R.id.keyboard_view)\n"
            "        swipeOverlay = MoranSwipeOverlayView(context, theme)\n"
            "        tapDebugOverlay = MoranTapDebugOverlayView(context)\n"
            "        keyboardView.apply {\n"
            "            add(tapDebugOverlay, lParams(matchParent, matchParent))\n"
            "            add(swipeOverlay, lParams(matchParent, matchParent))\n"
            "        }\n"
            "        attachLayout(TextKeyboard.Name)\n"
            "        return keyboardView\n"
            "    }\n",
        )
    )
    print(
        patch_once(
            kb_win,
            "swipeOverlay.bringToFront()",
            "        currentKeyboard?.let {\n"
            "            it.keyActionListener = keyActionListener\n"
            "            it.popupActionListener = popupActionListener\n"
            "            keyboardView.apply { add(it, lParams(matchParent, matchParent)) }\n"
            "            it.onAttach()\n",
            "        currentKeyboard?.let {\n"
            "            it.keyActionListener = keyActionListener\n"
            "            it.popupActionListener = popupActionListener\n"
            "            keyboardView.apply { add(it, lParams(matchParent, matchParent)) }\n"
            "            if (it is TextKeyboard) {\n"
            "                it.onBrokenCodeSuggestionChip = { rawCode, fixedCode, fixedPreview ->\n"
            "                    commonKeyActionListener.swipeCoordinator.showBrokenCodeAlternative(\n"
            "                        activeCode = rawCode,\n"
            "                        activePreview = rawCode,\n"
            "                        altCode = fixedCode,\n"
            "                        altPreview = fixedPreview\n"
            "                    )\n"
            "                }\n"
            "                commonKeyActionListener.onTapBackspaceHook = { it.onTapBackspacePressed() }\n"
            "                it.bindSwipeOverlay(swipeOverlay, tapDebugOverlay)\n"
            "                tapDebugOverlay.bringToFront()\n"
            "                swipeOverlay.visibility = View.VISIBLE\n"
            "                swipeOverlay.bringToFront()\n"
            "            } else {\n"
            "                swipeOverlay.clearTrail()\n"
            "                swipeOverlay.visibility = View.GONE\n"
            "                tapDebugOverlay.setDebugEnabled(false)\n"
            "            }\n"
            "            it.onAttach()\n",
        )
    )
    print(
        patch_once(
            kb_win,
            "moranSwipeSuspendedForPassword",
            "    override fun onStartInput(info: EditorInfo, capFlags: CapabilityFlags) {\n"
            "        val targetLayout = when (info.inputType and InputType.TYPE_MASK_CLASS) {\n"
            "            InputType.TYPE_CLASS_NUMBER -> NumberKeyboard.Name\n"
            "            InputType.TYPE_CLASS_PHONE -> NumberKeyboard.Name\n"
            "            else -> TextKeyboard.Name\n"
            "        }\n"
            "        switchLayout(targetLayout, remember = false)\n"
            "    }\n",
            "    private fun pushTapContextToTextKeyboard() {\n"
            "        val tk = keyboards[TextKeyboard.Name] as? TextKeyboard ?: return\n"
            "        val auxGuarded = commonKeyActionListener.swipeCoordinator.activeCode() != null\n"
            "        ContextCompat.getMainExecutor(service).execute {\n"
            "            tk.updateFcitxTapContext(\n"
            "                rawPreedit = latestRawPreedit,\n"
            "                isAsciiMode = latestAsciiMode,\n"
            "                isAuxGuarded = auxGuarded,\n"
            "                rimeHasValidWordCand = latestRimeHasValidWordCand\n"
            "            )\n"
            "        }\n"
            "    }\n\n"
            "    private fun recomputeAsciiMode() {\n"
            "        val ime = latestImeEntry\n"
            "        latestAsciiMode = MoranInputContextGuard.isEnglishOrAsciiState(\n"
            "            imeUniqueName = ime?.uniqueName ?: \"\",\n"
            "            imeLanguageCode = ime?.languageCode ?: \"\",\n"
            "            imeSubModeLabel = ime?.subMode?.label ?: \"\",\n"
            "            imeLabel = ime?.label ?: \"\",\n"
            "            asciiStatusChecked = latestAsciiStatusChecked\n"
            "        )\n"
            "    }\n\n"
            "    override fun onStartInput(info: EditorInfo, capFlags: CapabilityFlags) {\n"
            "        val capPwd = capFlags.has(CapabilityFlag.Password)\n"
            "        val isPwd = MoranTelemetryRecorder.isPasswordInput(info, capPwd)\n"
            "        val tk = keyboards[TextKeyboard.Name] as? TextKeyboard\n"
            "        tk?.moranSwipeSuspendedForPassword = isPwd\n"
            "        tk?.moranAutoSpaceInEnglish = !org.fcitx.fcitx5.android.input.moran.MoranEnglishSwipeHelper.isNoAutoSpaceInputType(info.inputType)\n"
            "        tk?.clearTapStrokeSession()\n"
            "        latestRawPreedit = \"\"\n"
            "        commonKeyActionListener.telemetryRecorder.setEnabled(\n"
            "            AppPrefs.getInstance().keyboard.moranTelemetryEnabled.getValue()\n"
            "        )\n"
            "        commonKeyActionListener.telemetryRecorder.onInputSessionStarted(info, capPwd)\n"
            "        commonKeyActionListener.swipeCoordinator.clear()\n"
            "        val targetLayout = when (info.inputType and InputType.TYPE_MASK_CLASS) {\n"
            "            InputType.TYPE_CLASS_NUMBER -> NumberKeyboard.Name\n"
            "            InputType.TYPE_CLASS_PHONE -> NumberKeyboard.Name\n"
            "            else -> TextKeyboard.Name\n"
            "        }\n"
            "        switchLayout(targetLayout, remember = false)\n"
            "        pushTapContextToTextKeyboard()\n"
            "    }\n\n"
            "    override fun onInputPanelUpdate(data: FcitxEvent.InputPanelEvent.Data) {\n"
            "        val s = data.preedit.toString()\n"
            "        if (s.isNotEmpty() || latestRawPreedit.isNotEmpty()) {\n"
            "            latestRawPreedit = s\n"
            "            pushTapContextToTextKeyboard()\n"
            "        }\n"
            "    }\n\n"
            "    override fun onClientPreeditUpdate(data: FormattedText) {\n"
            "        val s = data.toString()\n"
            "        if (s.isNotEmpty()) {\n"
            "            latestRawPreedit = s\n"
            "            pushTapContextToTextKeyboard()\n"
            "        }\n"
            "    }\n\n"
            "    override fun onStatusAreaUpdate(actions: Array<Action>) {\n"
            "        var asciiChecked: Boolean? = null\n"
            "        for (a in actions) {\n"
            "            val nm = a.name.lowercase()\n"
            "            if (nm.contains(\"ascii\") || nm.contains(\"latin\")) {\n"
            "                asciiChecked = a.isChecked || a.shortText == \"A\" || a.shortText == \"西\" || a.shortText.equals(\"En\", true)\n"
            "                break\n"
            "            }\n"
            "        }\n"
            "        latestAsciiStatusChecked = asciiChecked\n"
            "        recomputeAsciiMode()\n"
            "        pushTapContextToTextKeyboard()\n"
            "    }\n\n"
            "    override fun onCandidateUpdate(data: FcitxEvent.CandidateListEvent.Data) {\n"
            "        latestRimeHasValidWordCand = data.candidates.isNotEmpty() && data.candidates[0].text.any { it.code >= 0x4E00 }\n"
            "        if (latestRawPreedit.isNotEmpty()) {\n"
            "            pushTapContextToTextKeyboard()\n"
            "        }\n"
            "    }\n\n"
            "    override fun onPreeditEmptyStateUpdate(empty: Boolean) {\n"
            "        if (empty) {\n"
            "            latestRawPreedit = \"\"\n"
            "            val tk = keyboards[TextKeyboard.Name] as? TextKeyboard\n"
            "            ContextCompat.getMainExecutor(service).execute {\n"
            "                tk?.onFcitxPreeditBecameEmpty()\n"
            "            }\n"
            "        }\n"
            "    }\n",
        )
    )
    print(
        patch_once(
            kb_win,
            "tk?.moranAutoSpaceInEnglish =",
            "        val tk = keyboards[TextKeyboard.Name] as? TextKeyboard\n"
            "        tk?.moranSwipeSuspendedForPassword = isPwd\n",
            "        val tk = keyboards[TextKeyboard.Name] as? TextKeyboard\n"
            "        tk?.moranSwipeSuspendedForPassword = isPwd\n"
            "        tk?.moranAutoSpaceInEnglish = !org.fcitx.fcitx5.android.input.moran.MoranEnglishSwipeHelper.isNoAutoSpaceInputType(info.inputType)\n",
        )
    )
    # 兼容 v0.6.1 补丁树：KeyboardWindow 转发 TextKeyboard 实时预览到顶栏并切键盘时自动清空
    print(
        patch_once(
            kb_win,
            "it.onLivePreviewChanged =",
            "                commonKeyActionListener.onTapBackspaceHook = { it.onTapBackspacePressed() }\n",
            "                it.onLivePreviewChanged = { text, cancelArmed ->\n"
            "                    commonKeyActionListener.swipeCoordinator.emitLivePreview(text, cancelArmed)\n"
            "                }\n"
            "                commonKeyActionListener.onTapBackspaceHook = { it.onTapBackspacePressed() }\n",
        )
    )
    print(
        patch_once(
            kb_win,
            "it.moranTextBeforeCursorProvider =",
            "                it.onLivePreviewChanged = { text, cancelArmed ->\n",
            "                it.moranTextBeforeCursorProvider = {\n"
            "                    runCatching { service.currentInputConnection?.getTextBeforeCursor(8, 0) }.getOrNull()\n"
            "                }\n"
            "                it.onLivePreviewChanged = { text, cancelArmed ->\n",
        )
    )
    print(
        patch_once(
            kb_win,
            "emitLivePreview(null, false)",
            "                swipeOverlay.clearTrail()\n"
            "                swipeOverlay.visibility = View.GONE\n",
            "                swipeOverlay.clearTrail()\n"
            "                commonKeyActionListener.swipeCoordinator.emitLivePreview(null, false)\n"
            "                swipeOverlay.visibility = View.GONE\n",
        )
    )
    print(
        patch_once(
            kb_win,
            "latestImeEntry = ime",
            "    override fun onImeUpdate(ime: InputMethodEntry) {\n"
            "        currentKeyboard?.onInputMethodUpdate(ime)\n"
            "    }\n",
            "    override fun onImeUpdate(ime: InputMethodEntry) {\n"
            "        latestImeEntry = ime\n"
            "        recomputeAsciiMode()\n"
            "        currentKeyboard?.onInputMethodUpdate(ime)\n"
            "        pushTapContextToTextKeyboard()\n"
            "    }\n",
        )
    )

    # 10) CandidateUi.kt: 候选栏右侧增加轻巧 Top-2/3 备选编码胶囊
    cand_ui = app_java / "input/bar/ui/CandidateUi.kt"
    new_cand_ui = '''/*
 * SPDX-License-Identifier: LGPL-2.1-or-later
 * SPDX-FileCopyrightText: Copyright 2021-2023 Fcitx5 for Android Contributors
 */
package org.fcitx.fcitx5.android.input.bar.ui

import android.content.Context
import android.graphics.drawable.GradientDrawable
import android.text.TextUtils
import android.util.TypedValue
import android.view.Gravity
import android.view.View
import android.widget.LinearLayout
import android.widget.TextView
import org.fcitx.fcitx5.android.R
import org.fcitx.fcitx5.android.data.theme.Theme
import org.fcitx.fcitx5.android.input.moran.MoranSwipeCoordinator
import splitties.dimensions.dp
import splitties.views.dsl.constraintlayout.before
import splitties.views.dsl.constraintlayout.centerVertically
import splitties.views.dsl.constraintlayout.constraintLayout
import splitties.views.dsl.constraintlayout.endOfParent
import splitties.views.dsl.constraintlayout.lParams
import splitties.views.dsl.constraintlayout.startOfParent
import splitties.views.dsl.core.Ui
import splitties.views.dsl.core.add
import splitties.views.dsl.core.wrapContent

class CandidateUi(override val ctx: Context, private val theme: Theme, private val horizontalView: View) : Ui {

    val expandButton = ToolButton(ctx, R.drawable.ic_baseline_expand_more_24, theme).apply {
        id = R.id.expand_candidate_btn
        visibility = View.INVISIBLE
    }

    val swipeAltBar = LinearLayout(ctx).apply {
        id = View.generateViewId()
        orientation = LinearLayout.HORIZONTAL
        gravity = Gravity.CENTER_VERTICAL
        visibility = View.GONE
    }

    override val root = ctx.constraintLayout {
        add(expandButton, lParams(dp(40)) {
            centerVertically()
            endOfParent()
        })
        add(swipeAltBar, lParams(wrapContent, dp(32)) {
            centerVertically()
            before(expandButton)
        })
        add(horizontalView, lParams {
            centerVertically()
            startOfParent()
            before(swipeAltBar)
        })
    }

    fun updateSwipeAlternatives(
        chips: List<MoranSwipeCoordinator.AltChip>,
        onSelect: (Int) -> Unit
    ) {
        swipeAltBar.removeAllViews()
        if (chips.isEmpty()) {
            swipeAltBar.visibility = View.GONE
            return
        }
        val padH = ctx.dp(7)
        val padV = ctx.dp(2)
        val gapEnd = ctx.dp(4)
        val corner = ctx.dp(12).toFloat()
        val strokeW = ctx.dp(1)

        for (chip in chips) {
            val bg = GradientDrawable().apply {
                shape = GradientDrawable.RECTANGLE
                cornerRadius = corner
                setColor(0x227C4DFF)
                setStroke(strokeW, 0xBB7C4DFF.toInt())
            }
            val tv = TextView(ctx).apply {
                text = chip.preview
                setTextColor(theme.altKeyTextColor)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
                maxLines = 1
                ellipsize = TextUtils.TruncateAt.END
                maxWidth = ctx.dp(76)
                gravity = Gravity.CENTER
                setPadding(padH, padV, padH, padV)
                background = bg
                setOnClickListener { onSelect(chip.candidateIndex) }
            }
            val lp = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT,
                ctx.dp(26)
            ).apply {
                marginEnd = gapEnd
            }
            swipeAltBar.addView(tv, lp)
        }
        swipeAltBar.visibility = View.VISIBLE
    }
}
'''
    cand_ui.write_text(new_cand_ui, encoding="utf-8", newline="\n")
    print("PATCHED: CandidateUi.kt")

    # 11) KawaiiBarComponent.kt: 单向订阅 swipeCoordinator 并在 preedit 清空时清理胶囊
    kawaii = app_java / "input/bar/KawaiiBarComponent.kt"
    print(
        patch_once(
            kawaii,
            "import androidx.core.content.ContextCompat",
            "import android.widget.inline.InlineContentView\n",
            "import android.widget.inline.InlineContentView\n"
            "import androidx.core.content.ContextCompat\n"
            "import org.fcitx.fcitx5.android.input.keyboard.KeyAction\n"
            "import org.fcitx.fcitx5.android.input.keyboard.KeyActionListener\n",
        )
    )
    print(
        patch_once(
            kawaii,
            "var onRequestOneHandedQuickToggle:",
            "    override fun onScopeSetupFinished(scope: DynamicScope) {\n",
            "    var onRequestOneHandedQuickToggle: (() -> Unit)? = null\n"
            "    var onRequestOneHandedResize: (() -> Unit)? = null\n\n"
            "    override fun onScopeSetupFinished(scope: DynamicScope) {\n",
        )
    )
    print(
        patch_once(
            kawaii,
            "var onSwipePreviewChanged:",
            "    var onRequestOneHandedResize: (() -> Unit)? = null\n",
            "    var onRequestOneHandedResize: (() -> Unit)? = null\n"
            "    var onSwipePreviewChanged: ((text: String?, cancelArmed: Boolean) -> Unit)? = null\n",
        )
    )
    print(
        patch_once(
            kawaii,
            "var onEnglishCandidatesChanged:",
            "    var onSwipePreviewChanged: ((text: String?, cancelArmed: Boolean) -> Unit)? = null\n",
            "    var onSwipePreviewChanged: ((text: String?, cancelArmed: Boolean) -> Unit)? = null\n"
            "    var onEnglishCandidatesChanged: ((org.fcitx.fcitx5.android.input.moran.MoranSwipeCoordinator.EnglishCandidateBarState?) -> Unit)? = null\n\n"
            "    fun selectEnglishSwipeCandidate(idx: Int) {\n"
            "        commonKeyActionListener.listener.onKeyAction(\n"
            "            KeyAction.MoranEnglishSelectAltAction(idx),\n"
            "            KeyActionListener.Source.Keyboard\n"
            "        )\n"
            "    }\n\n"
            "    fun dismissEnglishSwipeCandidates() {\n"
            "        commonKeyActionListener.swipeCoordinator.clearEnglishUndo()\n"
            "    }\n",
        )
    )
    print(
        patch_once(
            kawaii,
            "commonKeyActionListener.swipeCoordinator.onLivePreviewChanged =",
            "        commonKeyActionListener.swipeCoordinator.onAlternativesChanged = { chips ->\n",
            "        commonKeyActionListener.swipeCoordinator.onLivePreviewChanged = { text, cancelArmed ->\n"
            "            ContextCompat.getMainExecutor(service).execute {\n"
            "                onSwipePreviewChanged?.invoke(text, cancelArmed)\n"
            "            }\n"
            "        }\n"
            "        commonKeyActionListener.swipeCoordinator.onAlternativesChanged = { chips ->\n",
        )
    )
    print(
        patch_once(
            kawaii,
            "commonKeyActionListener.swipeCoordinator.onEnglishCandidatesChanged =",
            "        commonKeyActionListener.swipeCoordinator.onAlternativesChanged = { chips ->\n",
            "        commonKeyActionListener.swipeCoordinator.onEnglishCandidatesChanged = { state ->\n"
            "            ContextCompat.getMainExecutor(service).execute {\n"
            "                onEnglishCandidatesChanged?.invoke(state)\n"
            "            }\n"
            "        }\n"
            "        commonKeyActionListener.swipeCoordinator.onAlternativesChanged = { chips ->\n",
        )
    )
    print(
        patch_once(
            kawaii,
            "oneHandedResizeButton.setOnClickListener",
            "                clipboardButton.setOnClickListener {\n"
            "                    windowManager.attachWindow(ClipboardWindow())\n"
            "                }\n",
            "                clipboardButton.setOnClickListener {\n"
            "                    windowManager.attachWindow(ClipboardWindow())\n"
            "                }\n"
            "                oneHandedResizeButton.setOnClickListener {\n"
            "                    onRequestOneHandedQuickToggle?.invoke()\n"
            "                }\n"
            "                oneHandedResizeButton.setOnLongClickListener {\n"
            "                    onRequestOneHandedResize?.invoke()\n"
            "                    true\n"
            "                }\n",
        )
    )
    print(
        patch_once(
            kawaii,
            "commonKeyActionListener.swipeCoordinator.onAlternativesChanged",
            "    override fun onScopeSetupFinished(scope: DynamicScope) {\n",
            "    override fun onScopeSetupFinished(scope: DynamicScope) {\n"
            "        commonKeyActionListener.swipeCoordinator.onAlternativesChanged = { chips ->\n"
            "            ContextCompat.getMainExecutor(service).execute {\n"
            "                candidateUi.updateSwipeAlternatives(chips) { idx ->\n"
            "                    commonKeyActionListener.listener.onKeyAction(\n"
            "                        KeyAction.MoranSwipeSelectAltAction(idx),\n"
            "                        KeyActionListener.Source.Keyboard\n"
            "                    )\n"
            "                }\n"
            "            }\n"
            "        }\n",
        )
    )
    print(
        patch_once(
            kawaii,
            "import org.fcitx.fcitx5.android.core.InputMethodEntry",
            "import org.fcitx.fcitx5.android.core.CapabilityFlags\n",
            "import org.fcitx.fcitx5.android.core.Action\n"
            "import org.fcitx.fcitx5.android.core.CapabilityFlags\n"
            "import org.fcitx.fcitx5.android.core.InputMethodEntry\n",
        )
    )
    print(
        patch_once(
            kawaii,
            "private var lastKnownAsciiForEnBar:",
            "    var onEnglishCandidatesChanged: ((org.fcitx.fcitx5.android.input.moran.MoranSwipeCoordinator.EnglishCandidateBarState?) -> Unit)? = null\n",
            "    var onEnglishCandidatesChanged: ((org.fcitx.fcitx5.android.input.moran.MoranSwipeCoordinator.EnglishCandidateBarState?) -> Unit)? = null\n"
            "    private var lastKnownAsciiForEnBar: Boolean? = null\n",
        )
    )
    print(
        patch_once(
            kawaii,
            "override fun onImeUpdate(ime: InputMethodEntry)",
            "    override fun onCandidateUpdate(data: CandidateListEvent.Data) {\n"
            "        barStateMachine.push(CandidatesUpdated, CandidateEmpty to data.candidates.isEmpty())\n"
            "    }\n",
            "    override fun onImeUpdate(ime: InputMethodEntry) {\n"
            "        lastKnownAsciiForEnBar = null\n"
            "        dismissEnglishSwipeCandidates()\n"
            "    }\n\n"
            "    override fun onStatusAreaUpdate(actions: Array<Action>) {\n"
            "        var asciiChecked: Boolean? = null\n"
            "        for (a in actions) {\n"
            "            val nm = a.name.lowercase()\n"
            "            if (nm.contains(\"ascii\") || nm.contains(\"latin\")) {\n"
            "                asciiChecked = a.isChecked || a.shortText == \"A\" || a.shortText == \"西\" || a.shortText.equals(\"En\", true)\n"
            "                break\n"
            "            }\n"
            "        }\n"
            "        if (lastKnownAsciiForEnBar != null && asciiChecked != lastKnownAsciiForEnBar) {\n"
            "            dismissEnglishSwipeCandidates()\n"
            "        }\n"
            "        lastKnownAsciiForEnBar = asciiChecked\n"
            "    }\n\n"
            "    override fun onCandidateUpdate(data: CandidateListEvent.Data) {\n"
            "        if (data.candidates.isNotEmpty()) {\n"
            "            dismissEnglishSwipeCandidates()\n"
            "        }\n"
            "        barStateMachine.push(CandidatesUpdated, CandidateEmpty to data.candidates.isEmpty())\n"
            "    }\n",
        )
    )
    print(
        patch_once(
            kawaii,
            "onPreeditBecameEmpty()",
            "    override fun onPreeditEmptyStateUpdate(empty: Boolean) {\n"
            "        barStateMachine.push(PreeditUpdated, PreeditEmpty to empty)\n"
            "    }\n",
            "    override fun onPreeditEmptyStateUpdate(empty: Boolean) {\n"
            "        if (!empty) dismissEnglishSwipeCandidates()\n"
            "        if (empty && commonKeyActionListener.swipeCoordinator.onPreeditBecameEmpty()) {\n"
            "            commonKeyActionListener.telemetryRecorder.onSessionEnded(\"preedit_empty\")\n"
            "        }\n"
            "        barStateMachine.push(PreeditUpdated, PreeditEmpty to empty)\n"
            "    }\n",
        )
    )
    print(
        patch_once(
            kawaii,
            "if (!empty) dismissEnglishSwipeCandidates()",
            "        if (empty && commonKeyActionListener.swipeCoordinator.onPreeditBecameEmpty()) {\n"
            "            commonKeyActionListener.telemetryRecorder.onSessionEnded(\"preedit_empty\")\n"
            "        }\n",
            "        if (!empty) dismissEnglishSwipeCandidates()\n"
            "        if (empty && commonKeyActionListener.swipeCoordinator.onPreeditBecameEmpty()) {\n"
            "            commonKeyActionListener.telemetryRecorder.onSessionEnded(\"preedit_empty\")\n"
            "        }\n",
        )
    )
    print(
        patch_once(
            kawaii,
            "is InputWindow.ExtendedInputWindow<*> -> {\n                dismissEnglishSwipeCandidates()",
            "            is InputWindow.ExtendedInputWindow<*> -> {\n"
            "                titleUi.setTitle(window.title)\n",
            "            is InputWindow.ExtendedInputWindow<*> -> {\n"
            "                dismissEnglishSwipeCandidates()\n"
            "                titleUi.setTitle(window.title)\n",
        )
    )

    # 12) CommonKeyActionListener.kt: 接入 MoranSwipeAction / MoranSwipeSelectAltAction / 退格整词一键撤销 / Smart Aux-First
    ckal = app_java / "input/keyboard/CommonKeyActionListener.kt"
    print(
        patch_once(
            ckal,
            "import org.fcitx.fcitx5.android.input.moran.MoranSwipeCoordinator",
            "import org.fcitx.fcitx5.android.core.FcitxAPI\n",
            "import org.fcitx.fcitx5.android.core.FcitxAPI\n"
            "import org.fcitx.fcitx5.android.core.FcitxKeyMapping\n"
            "import org.fcitx.fcitx5.android.input.moran.MoranOnnxEngine\n"
            "import org.fcitx.fcitx5.android.input.moran.MoranSwipeCoordinator\n"
            "import org.fcitx.fcitx5.android.input.moran.MoranTelemetryRecorder\n",
        )
    )
    print(
        patch_once(
            ckal,
            "import org.fcitx.fcitx5.android.input.moran.MoranOnnxEngine",
            "import org.fcitx.fcitx5.android.input.moran.MoranSwipeCoordinator\n",
            "import org.fcitx.fcitx5.android.input.moran.MoranOnnxEngine\n"
            "import org.fcitx.fcitx5.android.input.moran.MoranSwipeCoordinator\n",
        )
    )
    print(
        patch_once(
            ckal,
            "import org.fcitx.fcitx5.android.input.keyboard.KeyAction.MoranSwipeAction",
            "import org.fcitx.fcitx5.android.input.keyboard.KeyAction.MoveSelectionAction\n",
            "import org.fcitx.fcitx5.android.input.keyboard.KeyAction.MoranBrokenCodeAutoFixAction\n"
            "import org.fcitx.fcitx5.android.input.keyboard.KeyAction.MoranSwipeAction\n"
            "import org.fcitx.fcitx5.android.input.keyboard.KeyAction.MoranSwipeSelectAltAction\n"
            "import org.fcitx.fcitx5.android.input.keyboard.KeyAction.MoveSelectionAction\n",
        )
    )
    print(
        patch_once(
            ckal,
            "val swipeCoordinator = MoranSwipeCoordinator()",
            "    private var backspaceSwipeState = Stopped\n",
            "    private var backspaceSwipeState = Stopped\n\n"
            "    val swipeCoordinator = MoranSwipeCoordinator().apply {\n"
            "        onSwipeConfirmed = { code, isOov, isAltSelected, meta ->\n"
            "            if (meta != null && AppPrefs.getInstance().keyboard.moranPersonalAdaptEnabled.getValue()) {\n"
            "                MoranOnnxEngine.getInstance(context).observeConfirmedSwipe(\n"
            "                    code = code,\n"
            "                    isOov = isOov,\n"
            "                    isAltSelected = isAltSelected,\n"
            "                    bucket = meta.bucket,\n"
            "                    startX = meta.startX,\n"
            "                    startY = meta.startY,\n"
            "                    endX = meta.endX,\n"
            "                    endY = meta.endY,\n"
            "                    keyCenters = meta.keyCenters\n"
            "                )\n"
            "            }\n"
            "        }\n"
            "    }\n"
            "    var onTapBackspaceHook: (() -> Unit)? = null\n"
            "    val telemetryRecorder by lazy {\n"
            "        MoranTelemetryRecorder.getInstance(context).also {\n"
            "            it.setEnabled(AppPrefs.getInstance().keyboard.moranTelemetryEnabled.getValue())\n"
            "        }\n"
            "    }\n",
        )
    )
    print(
        patch_once(
            ckal,
            "onSwipeConfirmed =",
            "    val swipeCoordinator = MoranSwipeCoordinator()\n",
            "    val swipeCoordinator = MoranSwipeCoordinator().apply {\n"
            "        onSwipeConfirmed = { code, isOov, isAltSelected, meta ->\n"
            "            if (meta != null && AppPrefs.getInstance().keyboard.moranPersonalAdaptEnabled.getValue()) {\n"
            "                MoranOnnxEngine.getInstance(context).observeConfirmedSwipe(\n"
            "                    code = code,\n"
            "                    isOov = isOov,\n"
            "                    isAltSelected = isAltSelected,\n"
            "                    bucket = meta.bucket,\n"
            "                    startX = meta.startX,\n"
            "                    startY = meta.startY,\n"
            "                    endX = meta.endX,\n"
            "                    endY = meta.endY,\n"
            "                    keyCenters = meta.keyCenters\n"
            "                )\n"
            "            }\n"
            "        }\n"
            "    }\n",
        )
    )
    print(
        patch_once(
            ckal,
            "onEnglishConfirmed =",
            "        onSwipeConfirmed = { code, isOov, isAltSelected, meta ->\n",
            "        onEnglishConfirmed = { word, isAltSelected ->\n"
            "            if (AppPrefs.getInstance().keyboard.moranPersonalAdaptEnabled.getValue()) {\n"
            "                MoranOnnxEngine.getInstance(context).observeConfirmedEnglishWord(word, isAltSelected)\n"
            "            }\n"
            "        }\n"
            "        onSwipeConfirmed = { code, isOov, isAltSelected, meta ->\n",
        )
    )
    print(
        patch_once(
            ckal,
            "is MoranSwipeAction ->",
            "                is FcitxKeyAction -> service.postFcitxJob {\n"
            "                    sendKey(action.act, action.states.states, action.code)\n"
            "                }\n"
            "                is SymAction -> service.postFcitxJob {\n"
            "                    sendKey(action.sym, action.states)\n"
            "                }\n"
            "                is CommitAction -> service.postFcitxJob {\n"
            "                    commitAndReset()\n"
            "                    service.lifecycleScope.launch { service.commitText(action.text) }\n"
            "                }\n",
            "                is MoranSwipeAction -> service.postFcitxJob {\n"
            "                    swipeCoordinator.markProgrammaticTransition()\n"
            "                    if (!isEmpty()) {\n"
            "                        select(0)\n"
            "                    }\n"
            "                    val code = swipeCoordinator.onSwipeDecoded(action.candidates, action.adaptMeta) ?: return@postFcitxJob\n"
            "                    telemetryRecorder.onSwipeSubmitted(action.trace, action.candidates)\n"
            "                    for (ch in code) {\n"
            "                        sendKey(ch)\n"
            "                    }\n"
            "                }\n"
            "                is MoranSwipeSelectAltAction -> service.postFcitxJob {\n"
            "                    val newCode = swipeCoordinator.selectAlternative(action.candidateIndex) ?: return@postFcitxJob\n"
            "                    telemetryRecorder.onAltChipSelected(newCode, action.candidateIndex)\n"
            "                    reset()\n"
            "                    for (ch in newCode) {\n"
            "                        sendKey(ch)\n"
            "                    }\n"
            "                }\n"
            "                is MoranBrokenCodeAutoFixAction -> service.postFcitxJob {\n"
            "                    swipeCoordinator.showBrokenCodeAlternative(\n"
            "                        activeCode = action.fixedCode,\n"
            "                        activePreview = action.fixedPreview,\n"
            "                        altCode = action.rawCode,\n"
            "                        altPreview = action.rawCode\n"
            "                    )\n"
            "                    reset()\n"
            "                    for (ch in action.fixedCode) {\n"
            "                        sendKey(ch)\n"
            "                    }\n"
            "                }\n"
            "                is FcitxKeyAction -> service.postFcitxJob {\n"
            "                    if (action.act.length == 1 && action.act[0].isLetter()) {\n"
            "                        swipeCoordinator.onManualLetterTap()\n"
            "                        telemetryRecorder.onManualLetterKey(action.act[0])\n"
            "                    } else {\n"
            "                        swipeCoordinator.onConfirmedCommit()\n"
            "                        telemetryRecorder.onSessionEnded(\"key\")\n"
            "                    }\n"
            "                    sendKey(action.act, action.states.states, action.code)\n"
            "                }\n"
            "                is SymAction -> service.postFcitxJob {\n"
            "                    if (action.sym.sym == FcitxKeyMapping.FcitxKey_BackSpace) {\n"
            "                        if (swipeCoordinator.consumeBackspaceWholeUndo(!isEmpty())) {\n"
            "                            telemetryRecorder.onSwipeWholeUndone()\n"
            "                            reset()\n"
            "                            return@postFcitxJob\n"
            "                        } else {\n"
            "                            swipeCoordinator.discardPendingAdaptation()\n"
            "                            onTapBackspaceHook?.invoke()\n"
            "                            telemetryRecorder.onRetypeBackspace()\n"
            "                        }\n"
            "                    } else {\n"
            "                        swipeCoordinator.onConfirmedCommit()\n"
            "                        telemetryRecorder.onSessionEnded(\"sym\")\n"
            "                    }\n"
            "                    sendKey(action.sym, action.states)\n"
            "                }\n"
            "                is CommitAction -> service.postFcitxJob {\n"
            "                    swipeCoordinator.onConfirmedCommit()\n"
            "                    telemetryRecorder.onSessionEnded(\"commit\")\n"
            "                    commitAndReset()\n"
            "                    service.lifecycleScope.launch { service.commitText(action.text) }\n"
            "                }\n",
        )
    )
    # 兼容 v0.4.0 / v0.5.0 补丁树：升级 CommonKeyActionListener 的 adaptMeta 透传与确认回调触发点
    print(
        patch_once(
            ckal,
            "onSwipeDecoded(action.candidates, action.adaptMeta)",
            "                    val code = swipeCoordinator.onSwipeDecoded(action.candidates) ?: return@postFcitxJob\n",
            "                    val code = swipeCoordinator.onSwipeDecoded(action.candidates, action.adaptMeta) ?: return@postFcitxJob\n",
        )
    )
    print(
        patch_once(
            ckal,
            "swipeCoordinator.discardPendingAdaptation()",
            "                is FcitxKeyAction -> service.postFcitxJob {\n"
            "                    if (action.act.length == 1 && action.act[0].isLetter()) {\n"
            "                        swipeCoordinator.onManualLetterTap()\n"
            "                        telemetryRecorder.onManualLetterKey(action.act[0])\n"
            "                    } else {\n"
            "                        swipeCoordinator.clear()\n"
            "                        telemetryRecorder.onSessionEnded(\"key\")\n"
            "                    }\n"
            "                    sendKey(action.act, action.states.states, action.code)\n"
            "                }\n"
            "                is SymAction -> service.postFcitxJob {\n"
            "                    if (action.sym.sym == FcitxKeyMapping.FcitxKey_BackSpace) {\n"
            "                        if (swipeCoordinator.consumeBackspaceWholeUndo(!isEmpty())) {\n"
            "                            telemetryRecorder.onSwipeWholeUndone()\n"
            "                            reset()\n"
            "                            return@postFcitxJob\n"
            "                        } else {\n"
            "                            onTapBackspaceHook?.invoke()\n"
            "                            telemetryRecorder.onRetypeBackspace()\n"
            "                        }\n"
            "                    } else {\n"
            "                        swipeCoordinator.clear()\n"
            "                        telemetryRecorder.onSessionEnded(\"sym\")\n"
            "                    }\n"
            "                    sendKey(action.sym, action.states)\n"
            "                }\n"
            "                is CommitAction -> service.postFcitxJob {\n"
            "                    swipeCoordinator.clear()\n"
            "                    telemetryRecorder.onSessionEnded(\"commit\")\n",
            "                is FcitxKeyAction -> service.postFcitxJob {\n"
            "                    if (action.act.length == 1 && action.act[0].isLetter()) {\n"
            "                        swipeCoordinator.onManualLetterTap()\n"
            "                        telemetryRecorder.onManualLetterKey(action.act[0])\n"
            "                    } else {\n"
            "                        swipeCoordinator.onConfirmedCommit()\n"
            "                        telemetryRecorder.onSessionEnded(\"key\")\n"
            "                    }\n"
            "                    sendKey(action.act, action.states.states, action.code)\n"
            "                }\n"
            "                is SymAction -> service.postFcitxJob {\n"
            "                    if (action.sym.sym == FcitxKeyMapping.FcitxKey_BackSpace) {\n"
            "                        if (swipeCoordinator.consumeBackspaceWholeUndo(!isEmpty())) {\n"
            "                            telemetryRecorder.onSwipeWholeUndone()\n"
            "                            reset()\n"
            "                            return@postFcitxJob\n"
            "                        } else {\n"
            "                            swipeCoordinator.discardPendingAdaptation()\n"
            "                            onTapBackspaceHook?.invoke()\n"
            "                            telemetryRecorder.onRetypeBackspace()\n"
            "                        }\n"
            "                    } else {\n"
            "                        swipeCoordinator.onConfirmedCommit()\n"
            "                        telemetryRecorder.onSessionEnded(\"sym\")\n"
            "                    }\n"
            "                    sendKey(action.sym, action.states)\n"
            "                }\n"
            "                is CommitAction -> service.postFcitxJob {\n"
            "                    swipeCoordinator.onConfirmedCommit()\n"
            "                    telemetryRecorder.onSessionEnded(\"commit\")\n",
        )
    )
    # 兼容 v0.6.0 补丁树：CommonKeyActionListener 接入 MoranEnglishSwipeAction 与英文一键退格整词撤销
    print(
        patch_once(
            ckal,
            "import org.fcitx.fcitx5.android.input.moran.MoranEnglishSwipeHelper",
            "import org.fcitx.fcitx5.android.input.moran.MoranOnnxEngine\n",
            "import org.fcitx.fcitx5.android.input.moran.MoranEnglishSwipeHelper\n"
            "import org.fcitx.fcitx5.android.input.moran.MoranOnnxEngine\n",
        )
    )
    print(
        patch_once(
            ckal,
            "import org.fcitx.fcitx5.android.input.keyboard.KeyAction.MoranEnglishSwipeAction",
            "import org.fcitx.fcitx5.android.input.keyboard.KeyAction.MoranSwipeAction\n",
            "import org.fcitx.fcitx5.android.input.keyboard.KeyAction.MoranEnglishSelectAltAction\n"
            "import org.fcitx.fcitx5.android.input.keyboard.KeyAction.MoranEnglishSwipeAction\n"
            "import org.fcitx.fcitx5.android.input.keyboard.KeyAction.MoranSwipeAction\n",
        )
    )
    print(
        patch_once(
            ckal,
            "import org.fcitx.fcitx5.android.input.keyboard.KeyAction.MoranEnglishSelectAltAction",
            "import org.fcitx.fcitx5.android.input.keyboard.KeyAction.MoranEnglishSwipeAction\n",
            "import org.fcitx.fcitx5.android.input.keyboard.KeyAction.MoranEnglishSelectAltAction\n"
            "import org.fcitx.fcitx5.android.input.keyboard.KeyAction.MoranEnglishSwipeAction\n",
        )
    )
    print(
        patch_once(
            ckal,
            "is MoranEnglishSwipeAction ->",
            "                is MoranSwipeSelectAltAction -> service.postFcitxJob {\n",
            "                is MoranEnglishSwipeAction -> {\n"
            "                    val firstWord = action.words.firstOrNull() ?: return@KeyActionListener\n"
            "                    service.lifecycleScope.launch {\n"
            "                        val before = service.currentInputConnection?.getTextBeforeCursor(2, 0)\n"
            "                        val text = MoranEnglishSwipeHelper.formatCommitText(firstWord, before, action.autoSpace)\n"
            "                        val leadingSpace = text.length > firstWord.length && text.startsWith(\" \")\n"
            "                        service.commitText(text)\n"
            "                        swipeCoordinator.recordEnglishCommit(text.length, action.words, 0, leadingSpace)\n"
            "                    }\n"
            "                }\n"
            "                is MoranEnglishSelectAltAction -> {\n"
            "                    val repl = swipeCoordinator.prepareEnglishReplacement(action.candidateIndex) ?: return@KeyActionListener\n"
            "                    service.lifecycleScope.launch {\n"
            "                        val ic = service.currentInputConnection ?: return@launch\n"
            "                        ic.beginBatchEdit()\n"
            "                        try {\n"
            "                            ic.deleteSurroundingText(repl.first, 0)\n"
            "                            service.commitText(repl.second)\n"
            "                        } finally {\n"
            "                            ic.endBatchEdit()\n"
            "                        }\n"
            "                    }\n"
            "                }\n"
            "                is MoranSwipeSelectAltAction -> service.postFcitxJob {\n",
        )
    )
    # 兼容 v0.6.1 初版补丁树：升级单英文词提交逻辑并追加 MoranEnglishSelectAltAction 原地原子替换
    print(
        patch_once(
            ckal,
            "is MoranEnglishSelectAltAction ->",
            "                is MoranEnglishSwipeAction -> {\n"
            "                    service.lifecycleScope.launch {\n"
            "                        val before = service.currentInputConnection?.getTextBeforeCursor(2, 0)\n"
            "                        val text = MoranEnglishSwipeHelper.formatCommitText(action.word, before, action.autoSpace)\n"
            "                        service.commitText(text)\n"
            "                        swipeCoordinator.recordEnglishCommit(text.length)\n"
            "                    }\n"
            "                }\n",
            "                is MoranEnglishSwipeAction -> {\n"
            "                    val firstWord = action.words.firstOrNull() ?: return@KeyActionListener\n"
            "                    service.lifecycleScope.launch {\n"
            "                        val before = service.currentInputConnection?.getTextBeforeCursor(2, 0)\n"
            "                        val text = MoranEnglishSwipeHelper.formatCommitText(firstWord, before, action.autoSpace)\n"
            "                        val leadingSpace = text.length > firstWord.length && text.startsWith(\" \")\n"
            "                        service.commitText(text)\n"
            "                        swipeCoordinator.recordEnglishCommit(text.length, action.words, 0, leadingSpace)\n"
            "                    }\n"
            "                }\n"
            "                is MoranEnglishSelectAltAction -> {\n"
            "                    val repl = swipeCoordinator.prepareEnglishReplacement(action.candidateIndex) ?: return@KeyActionListener\n"
            "                    service.lifecycleScope.launch {\n"
            "                        val ic = service.currentInputConnection ?: return@launch\n"
            "                        ic.beginBatchEdit()\n"
            "                        try {\n"
            "                            ic.deleteSurroundingText(repl.first, 0)\n"
            "                            service.commitText(repl.second)\n"
            "                        } finally {\n"
            "                            ic.endBatchEdit()\n"
            "                        }\n"
            "                    }\n"
            "                }\n",
        )
    )
    print(
        patch_once(
            ckal,
            "val enUndoLen = swipeCoordinator.consumeEnglishBackspaceUndo()",
            "                        if (swipeCoordinator.consumeBackspaceWholeUndo(!isEmpty())) {\n"
            "                            telemetryRecorder.onSwipeWholeUndone()\n"
            "                            reset()\n"
            "                            return@postFcitxJob\n"
            "                        } else {\n"
            "                            swipeCoordinator.discardPendingAdaptation()\n"
            "                            onTapBackspaceHook?.invoke()\n"
            "                            telemetryRecorder.onRetypeBackspace()\n"
            "                        }\n",
            "                        if (swipeCoordinator.consumeBackspaceWholeUndo(!isEmpty())) {\n"
            "                            telemetryRecorder.onSwipeWholeUndone()\n"
            "                            reset()\n"
            "                            return@postFcitxJob\n"
            "                        } else if (isEmpty()) {\n"
            "                            val enUndoLen = swipeCoordinator.consumeEnglishBackspaceUndo()\n"
            "                            if (enUndoLen > 0) {\n"
            "                                service.lifecycleScope.launch {\n"
            "                                    service.currentInputConnection?.deleteSurroundingText(enUndoLen, 0)\n"
            "                                }\n"
            "                                return@postFcitxJob\n"
            "                            }\n"
            "                            swipeCoordinator.discardPendingAdaptation()\n"
            "                            onTapBackspaceHook?.invoke()\n"
            "                            telemetryRecorder.onRetypeBackspace()\n"
            "                        } else {\n"
            "                            swipeCoordinator.discardPendingAdaptation()\n"
            "                            onTapBackspaceHook?.invoke()\n"
            "                            telemetryRecorder.onRetypeBackspace()\n"
            "                        }\n",
        )
    )
    print(
        patch_once(
            ckal,
            "swipeCoordinator.clearEnglishUndo()",
            "                    if (action.act.length == 1 && action.act[0].isLetter()) {\n"
            "                        swipeCoordinator.onManualLetterTap()\n",
            "                    if (action.act.length == 1 && action.act[0].isLetter()) {\n"
            "                        swipeCoordinator.clearEnglishUndo()\n"
            "                        swipeCoordinator.onManualLetterTap()\n",
        )
    )
    print(
        patch_once(
            ckal,
            "is LangSwitchAction -> {\n                    swipeCoordinator.clearEnglishUndo()",
            "                is LangSwitchAction -> {\n"
            "                    when (langSwitchKeyBehavior) {\n",
            "                is LangSwitchAction -> {\n"
            "                    swipeCoordinator.clearEnglishUndo()\n"
            "                    when (langSwitchKeyBehavior) {\n",
        )
    )
    print(
        patch_once(
            ckal,
            "is ShowInputMethodPickerAction -> {\n                    swipeCoordinator.clearEnglishUndo()",
            "                is ShowInputMethodPickerAction -> showInputMethodPicker()\n",
            "                is ShowInputMethodPickerAction -> {\n"
            "                    swipeCoordinator.clearEnglishUndo()\n"
            "                    showInputMethodPicker()\n"
            "                }\n",
        )
    )
    print(
        patch_once(
            ckal,
            "is PickerSwitchAction -> {\n                    swipeCoordinator.clearEnglishUndo()",
            "                is PickerSwitchAction -> {\n"
            "                    // update lastSymbolType only when specified explicitly\n",
            "                is PickerSwitchAction -> {\n"
            "                    swipeCoordinator.clearEnglishUndo()\n"
            "                    // update lastSymbolType only when specified explicitly\n",
        )
    )
    print(
        patch_once(
            ckal,
            "is SpaceLongPressAction -> {\n                    swipeCoordinator.clearEnglishUndo()",
            "                is SpaceLongPressAction -> {\n"
            "                    when (spaceKeyLongPressBehavior) {\n",
            "                is SpaceLongPressAction -> {\n"
            "                    swipeCoordinator.clearEnglishUndo()\n"
            "                    when (spaceKeyLongPressBehavior) {\n",
        )
    )
    print(
        patch_once(
            ckal,
            "is MoveSelectionAction -> {\n                    swipeCoordinator.clearEnglishUndo()",
            "                is MoveSelectionAction -> {\n"
            "                    when (backspaceSwipeState) {\n",
            "                is MoveSelectionAction -> {\n"
            "                    swipeCoordinator.clearEnglishUndo()\n"
            "                    when (backspaceSwipeState) {\n",
        )
    )
    # 12) MainFragment.kt: 在首页顶部增加「魔然方案与资产」一键导入（.zip/.gram/.onnx/.bin）与手机端词辅推荐配置入口
    main_frag = app_java / "ui/main/MainFragment.kt"
    print(
        patch_once(
            main_frag,
            "import org.fcitx.fcitx5.android.input.moran.MoranPackageImporter",
            "import androidx.preference.PreferenceCategory\n",
            "import androidx.activity.result.ActivityResultLauncher\n"
            "import androidx.activity.result.contract.ActivityResultContracts\n"
            "import androidx.appcompat.app.AlertDialog\n"
            "import androidx.fragment.app.activityViewModels\n"
            "import androidx.lifecycle.lifecycleScope\n"
            "import androidx.preference.PreferenceCategory\n"
            "import kotlinx.coroutines.Dispatchers\n"
            "import kotlinx.coroutines.withContext\n"
            "import org.fcitx.fcitx5.android.daemon.FcitxDaemon\n"
            "import org.fcitx.fcitx5.android.input.moran.MoranOnnxEngine\n"
            "import org.fcitx.fcitx5.android.input.moran.MoranPackageImporter\n"
            "import org.fcitx.fcitx5.android.ui.common.withLoadingDialog\n"
            "import org.fcitx.fcitx5.android.utils.queryFileName\n"
            "import org.fcitx.fcitx5.android.utils.toast\n"
            "import timber.log.Timber\n"
            "import java.io.File\n",
        )
    )
    print(
        patch_once(
            main_frag,
            "private lateinit var moranImportLauncher",
            "class MainFragment : PaddingPreferenceFragment() {\n",
            "class MainFragment : PaddingPreferenceFragment() {\n\n"
            "    private val viewModel: MainViewModel by activityViewModels()\n"
            "    private lateinit var moranImportLauncher: ActivityResultLauncher<Array<String>>\n\n"
            "    override fun onCreate(savedInstanceState: Bundle?) {\n"
            "        super.onCreate(savedInstanceState)\n"
            "        moranImportLauncher = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->\n"
            "            if (uri == null) return@registerForActivityResult\n"
            "            handleMoranPackageImport(uri)\n"
            "        }\n"
            "    }\n\n"
            "    private suspend fun restartAndEnableRimeIfAvailable(): Boolean {\n"
            "        withContext(Dispatchers.IO) {\n"
            "            FcitxDaemon.startFcitx()\n"
            "        }\n"
            "        var rimeInstalled = false\n"
            "        runCatching {\n"
            "            viewModel.fcitx.runOnReady {\n"
            "                val avail = availableIme()\n"
            "                rimeInstalled = avail.any { it.uniqueName == \"rime\" }\n"
            "                if (rimeInstalled) {\n"
            "                    val enabled = enabledIme().map { it.uniqueName }\n"
            "                    if (\"rime\" !in enabled) {\n"
            "                        val next = ArrayList<String>(enabled.size + 2)\n"
            "                        next.add(\"rime\")\n"
            "                        for (u in enabled) {\n"
            "                            if (u != \"pinyin\") next.add(u)\n"
            "                        }\n"
            "                        if (\"keyboard-us\" !in next) next.add(\"keyboard-us\")\n"
            "                        setEnabledIme(next.toTypedArray())\n"
            "                    }\n"
            "                    activateIme(\"rime\")\n"
            "                    save()\n"
            "                }\n"
            "            }\n"
            "        }.onFailure { Timber.e(it, \"MoranImport: restartAndEnableRime failed\") }\n"
            "        return rimeInstalled\n"
            "    }\n\n"
            "    private fun handleMoranPackageImport(uri: Uri) {\n"
            "        val ctx = requireContext()\n"
            "        val cr = ctx.contentResolver\n"
            "        lifecycleScope.withLoadingDialog(ctx) {\n"
            "            val displayName = cr.queryFileName(uri) ?: uri.lastPathSegment ?: \"moran.zip\"\n"
            "            Timber.i(\"MoranImport: selected uri=%s displayName=%s\", uri, displayName)\n"
            "            val extFiles = ctx.getExternalFilesDir(null)\n"
            "            if (extFiles == null) {\n"
            "                ctx.toast(getString(R.string.moran_import_failed, \"external storage unavailable\"))\n"
            "                return@withLoadingDialog\n"
            "            }\n"
            "            val rimeDir = File(extFiles, \"data/rime\")\n"
            "            val swipeDir = File(extFiles, \"moran-swipe\")\n"
            "            val lower = displayName.lowercase()\n"
            "            val needsFcitxRestart = lower.endsWith(\".zip\") || lower.endsWith(\".gram\")\n"
            "            var tempFile: File? = null\n"
            "            try {\n"
            "                tempFile = withContext(Dispatchers.IO) {\n"
            "                    val ins = cr.openInputStream(uri) ?: error(\"Cannot open selected file\")\n"
            "                    ins.use { MoranPackageImporter.copyStreamToTemp(it, ctx.cacheDir) }\n"
            "                }\n"
            "                Timber.i(\"MoranImport: copied temp=%s bytes=%d\", tempFile.name, tempFile.length())\n"
            "                if (needsFcitxRestart) {\n"
            "                    withContext(Dispatchers.IO) { FcitxDaemon.stopFcitx() }\n"
            "                }\n"
            "                val res = withContext(Dispatchers.IO) {\n"
            "                    MoranPackageImporter.importFromTempFile(displayName, tempFile, rimeDir, swipeDir)\n"
            "                }\n"
            "                Timber.i(\"MoranImport: success %s\", res)\n"
            "                if (needsFcitxRestart) {\n"
            "                    val rimeReady = restartAndEnableRimeIfAvailable()\n"
            "                    MoranOnnxEngine.getInstance(ctx).reloadOctagramAsync()\n"
            "                    if (!rimeReady) {\n"
            "                        AlertDialog.Builder(ctx)\n"
            "                            .setTitle(R.string.moran_import_ask_mobile_custom_title)\n"
            "                            .setMessage(getString(R.string.moran_import_missing_rime_plugin, res.importedFiles))\n"
            "                            .setPositiveButton(android.R.string.ok, null)\n"
            "                            .show()\n"
            "                    } else if (res.kind == MoranPackageImporter.ImportKind.MORAN_ZIP && res.hasMoranSchema) {\n"
            "                        AlertDialog.Builder(ctx)\n"
            "                            .setTitle(R.string.moran_import_ask_mobile_custom_title)\n"
            "                            .setMessage(getString(R.string.moran_import_ask_mobile_custom_msg, res.importedFiles))\n"
            "                            .setPositiveButton(android.R.string.ok) { _, _ -> applyMobileCustomPreset() }\n"
            "                            .setNegativeButton(android.R.string.cancel, null)\n"
            "                            .show()\n"
            "                    } else {\n"
            "                        ctx.toast(getString(R.string.moran_import_done_rime, res.importedFiles, res.targetFileName))\n"
            "                    }\n"
            "                } else {\n"
            "                    MoranOnnxEngine.getInstance(ctx).warmupAsync()\n"
            "                    ctx.toast(getString(R.string.moran_import_done_asset, res.targetFileName))\n"
            "                }\n"
            "            } catch (e: Exception) {\n"
            "                Timber.e(e, \"MoranImport: failed for %s\", displayName)\n"
            "                if (needsFcitxRestart) {\n"
            "                    withContext(Dispatchers.IO) { runCatching { FcitxDaemon.startFcitx() } }\n"
            "                }\n"
            "                AlertDialog.Builder(ctx)\n"
            "                    .setTitle(R.string.moran_import_package_title)\n"
            "                    .setMessage(getString(R.string.moran_import_failed, e.message ?: e.javaClass.simpleName))\n"
            "                    .setPositiveButton(android.R.string.ok, null)\n"
            "                    .show()\n"
            "            } finally {\n"
            "                tempFile?.delete()\n"
            "            }\n"
            "        }\n"
            "    }\n\n"
            "    private fun applyMobileCustomPreset() {\n"
            "        val ctx = requireContext()\n"
            "        lifecycleScope.withLoadingDialog(ctx) {\n"
            "            val extFiles = ctx.getExternalFilesDir(null) ?: return@withLoadingDialog\n"
            "            val rimeDir = File(extFiles, \"data/rime\")\n"
            "            try {\n"
            "                withContext(Dispatchers.IO) { FcitxDaemon.stopFcitx() }\n"
            "                withContext(Dispatchers.IO) {\n"
            "                    MoranPackageImporter.applyMobileMoranCustomYaml(rimeDir)\n"
            "                }\n"
            "                restartAndEnableRimeIfAvailable()\n"
            "                ctx.toast(getString(R.string.moran_apply_mobile_custom_done))\n"
            "            } catch (e: Exception) {\n"
            "                Timber.e(e, \"MoranImport: applyMobileCustomPreset failed\")\n"
            "                withContext(Dispatchers.IO) { runCatching { FcitxDaemon.startFcitx() } }\n"
            "                AlertDialog.Builder(ctx)\n"
            "                    .setTitle(R.string.moran_apply_mobile_custom_title)\n"
            "                    .setMessage(getString(R.string.moran_import_failed, e.message ?: e.javaClass.simpleName))\n"
            "                    .setPositiveButton(android.R.string.ok, null)\n"
            "                    .show()\n"
            "            }\n"
            "        }\n"
            "    }\n",
        )
    )
    print(
        patch_once(
            main_frag,
            "R.string.moran_quick_setup_category",
            '            addCategory("Fcitx") {\n',
            '            addCategory(R.string.moran_quick_setup_category) {\n'
            '                addPreference(\n'
            '                    title = R.string.moran_import_package_title,\n'
            '                    summary = R.string.moran_import_package_summary,\n'
            '                    icon = R.drawable.ic_baseline_auto_awesome_24\n'
            '                ) {\n'
            '                    moranImportLauncher.launch(arrayOf("*/*"))\n'
            '                }\n'
            '                addPreference(\n'
            '                    title = R.string.moran_apply_mobile_custom_title,\n'
            '                    summary = R.string.moran_apply_mobile_custom_summary,\n'
            '                    icon = R.drawable.ic_baseline_tune_24\n'
            '                ) {\n'
            '                    AlertDialog.Builder(requireContext())\n'
            '                        .setTitle(R.string.moran_apply_mobile_custom_title)\n'
            '                        .setMessage(R.string.moran_apply_mobile_custom_confirm)\n'
            '                        .setPositiveButton(android.R.string.ok) { _, _ -> applyMobileCustomPreset() }\n'
            '                        .setNegativeButton(android.R.string.cancel, null)\n'
            '                        .show()\n'
            '                }\n'
            '            }\n'
            '            addCategory("Fcitx") {\n',
        )
    )
    # 兼容 v0.7.2 补丁树：导入 .zip / .gram 后触发 MoranOnnxEngine 只读 mmap 热重载
    print(
        patch_once(
            main_frag,
            "reloadOctagramAsync()",
            "                if (needsFcitxRestart) {\n"
            "                    val rimeReady = restartAndEnableRimeIfAvailable()\n",
            "                if (needsFcitxRestart) {\n"
            "                    val rimeReady = restartAndEnableRimeIfAvailable()\n"
            "                    MoranOnnxEngine.getInstance(ctx).reloadOctagramAsync()\n",
        )
    )
    # 13) 独立分组设置页（SettingsRoute + MainFragment 顶部直达入口 + KeyboardSettingsFragment 净化原版页面）
    settings_route = app_java / "ui/main/settings/SettingsRoute.kt"
    print(
        patch_once(
            settings_route,
            "import org.fcitx.fcitx5.android.input.moran.MoranSettingsFragment",
            "import org.fcitx.fcitx5.android.ui.main.settings.behavior.KeyboardSettingsFragment\n",
            "import org.fcitx.fcitx5.android.input.moran.MoranSettingsFragment\n"
            "import org.fcitx.fcitx5.android.ui.main.settings.behavior.KeyboardSettingsFragment\n",
        )
    )
    print(
        patch_once(
            settings_route,
            "data object MoranSettings : SettingsRoute()",
            "    @Serializable\n"
            "    data object VirtualKeyboard : SettingsRoute()\n",
            "    @Serializable\n"
            "    data object MoranSettings : SettingsRoute()\n\n"
            "    @Serializable\n"
            "    data object VirtualKeyboard : SettingsRoute()\n",
        )
    )
    print(
        patch_once(
            settings_route,
            "fragment<MoranSettingsFragment, MoranSettings>",
            "            fragment<KeyboardSettingsFragment, VirtualKeyboard> {\n",
            "            fragment<MoranSettingsFragment, MoranSettings> {\n"
            "                label = ctx.getString(R.string.moran_settings_title)\n"
            "            }\n"
            "            fragment<KeyboardSettingsFragment, VirtualKeyboard> {\n",
        )
    )
    print(
        patch_once(
            main_frag,
            "SettingsRoute.MoranSettings",
            "            addCategory(R.string.moran_quick_setup_category) {\n",
            "            addCategory(R.string.moran_quick_setup_category) {\n"
            "                addPreference(\n"
            "                    title = R.string.moran_settings_title,\n"
            "                    summary = R.string.moran_settings_summary,\n"
            "                    icon = R.drawable.ic_baseline_keyboard_24\n"
            "                ) {\n"
            "                    navigateWithAnim(SettingsRoute.MoranSettings)\n"
            "                }\n",
        )
    )
    kb_settings_frag = app_java / "ui/main/settings/behavior/KeyboardSettingsFragment.kt"
    new_kb_settings_frag = '''/*
 * SPDX-License-Identifier: LGPL-2.1-or-later
 * SPDX-FileCopyrightText: Copyright 2021-2023 Fcitx5 for Android Contributors
 */
package org.fcitx.fcitx5.android.ui.main.settings.behavior

import androidx.preference.PreferenceScreen
import org.fcitx.fcitx5.android.data.prefs.AppPrefs
import org.fcitx.fcitx5.android.data.prefs.ManagedPreferenceFragment
import org.fcitx.fcitx5.android.input.moran.MoranSettingsFragment

class KeyboardSettingsFragment : ManagedPreferenceFragment(AppPrefs.getInstance().keyboard) {
    override fun onPreferenceUiCreated(screen: PreferenceScreen) {
        for (key in MoranSettingsFragment.ALL_OWNED_KEYS) {
            screen.findPreference<androidx.preference.Preference>(key)?.let {
                screen.removePreference(it)
            }
        }
    }
}
'''
    kb_settings_frag.write_text(new_kb_settings_frag, encoding="utf-8", newline="\n")
    print("PATCHED: KeyboardSettingsFragment.kt (Moran settings moved to dedicated page)")
    from apply_bibi_patch import apply_bibi_linkage
    apply_bibi_linkage(repo_dir, m3_root)
    print("=== ALL M3 PATCHES APPLIED CLEANLY ===")


def main() -> None:
    parser = argparse.ArgumentParser(description="将 MoranSwipe M3 合入 Fcitx5-Android 源码目录")
    parser.add_argument("--repo", type=pathlib.Path, required=True, help="fcitx5-android 仓库根目录")
    parser.add_argument("--m3", type=pathlib.Path, default=ROOT_DIR / "m3", help="moran-swipe/m3 目录")
    parser.add_argument("--trie", type=pathlib.Path, default=None, help="可选：覆盖内置 res/raw 前缀树文件路径")
    parser.add_argument("--en-trie", type=pathlib.Path, default=None, help="可选：覆盖内置 res/raw 离线英文前缀树路径")
    parser.add_argument("--model", type=pathlib.Path, default=None, help="可选：覆盖内置 res/raw ONNX 模型路径")
    parser.add_argument(
        "--package-id",
        type=str,
        default="org.fcitx.fcitx5.android.moran",
        help="目标 APK applicationId（默认 org.fcitx.fcitx5.android.moran，可与原版共存并共享官方 plugin.rime）",
    )
    args = parser.parse_args()
    apply_all(
        args.repo,
        args.m3,
        trie_override=args.trie,
        en_trie_override=args.en_trie,
        model_override=args.model,
        package_id=args.package_id,
    )


if __name__ == "__main__":
    main()
