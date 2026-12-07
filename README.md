# moran-swipe

面向 **Rime 魔然（自然码双拼 + 简码 + 飞键 + 辅助码）** 的离线端侧神经滑行输入系统，集成于 **Fcitx5-Android + 原生 Rime 插件**。

核心设计：**词库与神经网络完全热解耦**——魔然上游词库更新时，只需约 10 秒重编二进制前缀树 `moran_trie.bin` 热替换到手机即可生效，无需重训模型或重新编译 APK。

---

## 直接安装（零编译）

> 由于 Fcitx5-Android 插件机制仅面向后端 C++ 引擎、不开放软键盘触控与绘制接口，目前需安装本修改版主 APK（100% 兼容官方 `plugin.rime`）。

1. 前往本仓库 [Releases](https://github.com/xwxYa/moran-swipe/releases/latest) 下载 **`fcitx5-moran-swipe-arm64-release.apk`**（已内置 `0.70 MB` 端侧模型 + 零个人偏置通用魔然前缀树，含魔然 3 条原生飞键）；
2. 前往官方 [fcitx5-android 0.1.3 Release](https://github.com/fcitx5-android/fcitx5-android/releases/tag/0.1.3) 下载 **`org.fcitx.fcitx5.android.plugin.rime-*-arm64-v8a-release.apk`** 并一并安装；
3. 在系统设置启用小企鹅输入法、添加「中州韵」，将你的魔然配置放入手机 `/sdcard/Android/data/org.fcitx.fcitx5.android/files/data/rime/` 后部署即可直接滑行。

**可选热替换（免重装 APK）**：
- 在手机 `/sdcard/Android/data/org.fcitx.fcitx5.android/files/moran-swipe/` 放入新文件即可覆盖内置版本：
  - `model.onnx`：可从 Release 下载 `2.90 MB` 高配版 `moran_v3_pro_deploy_int8.onnx` 重命名后放入；
  - `moran_trie.bin`：魔然词库更新后自己重编并覆盖即可。

---

## 核心特性

- **极速离线解码**：`0.70 MB` INT8 轻量模型 + 紧凑二进制前缀树（约 21.6 万编码，覆盖全量魔然简写、高频多字词与原生飞键），真机端到端仅 **`7–12 ms`**。
- **原生接入 Rime 魔然**：只向原生 Rime 输送 Top-K 魔然键码，完整保留词库、`.gram` 语法模型与英文混输；滑完后顺手单点辅助码字母即可精调选字。
- **单手体验打磨**：补齐非对称单手模式（左/右手 + 宽度可调）、候选栏右侧 Top-2/3 备选编码胶囊一键换码、刚滑完单点退格整词撤销、以及 4 档无缝锥形丝带轨迹。
- **跨输入法通用**：滑行核心仅做「屏幕轨迹 → Top-K 键码」，与小企鹅前端解耦——`ONNX` 模型与 `moran_trie.bin` 可直接复用于 **同文输入法（Trime，Kotlin 算法原样复用）** 或 **仓输入法（Hamster，iOS 移植推理与束搜索）**。

---

## 自己编译与热更新

### 1. 网页原型与单元测试

```bash
python scripts/build_lexicon.py --upstream <your-rime-data-dir>
python scripts/serve.py --port 8765
python -m unittest discover -s tests -v
```

### 2. 重编前缀树 / 编译 Fcitx5-Android

```bash
# 编通用版二进制前缀树（约 10 秒）
python m3/build_trie_v3.py --upstream <your-rime-data-dir> --neutral-thumb

# 合入 Fcitx5-Android 0.1.3 源码并构建（需 Android SDK 36 / NDK 28 / CMake 3.31）
python3 m3/apply_fcitx5_patch.py --repo <fcitx5-android-repo> --m3 ./m3
cd <fcitx5-android-repo>
MORAN_SWIPE_ROOT=<moran-swipe-repo> ./gradlew :app:testDebugUnitTest --tests "*MoranSwipeAlignmentTest*" -PbuildABI=arm64-v8a
./gradlew :app:assembleRelease -PbuildABI=arm64-v8a

# 通过 ADB 同步电脑端魔然配置与滑行热资产（严格只读源目录）
python m3/sync_moran_rime_to_device.py --rime-src <your-rime-data-dir>
```

---

## 目录结构

```text
moran-swipe/
├── scripts/   # 词典编译、本地网页测试服与轨迹分析脚本
├── web/       # 移动端网页键盘原型（SHARK2 几何 + 神经热切换 + 录轨）
├── m2/        # 端侧神经模型训练、蒸馏、精调、CTC 解码与评测脚本
├── m3/        # 二进制前缀树编译、Fcitx5-Android 补丁、Kotlin 核心模块与设备同步脚本
└── tests/     # 词典解析、飞键展开与接口回归测试
```

---

## 原理与实测数据

```mermaid
flowchart LR
    A["触摸轨迹<br/>(Q/A/Z 三行归一化)"] --> B["48 维×64 帧特征"]
    B --> C["ONNX Runtime Mobile<br/>(0.70 MB INT8)"]
    C --> D["MRTRIE01 前缀树<br/>CTC 束搜索 (~1–3 ms)"]
    D --> E["原生 Fcitx5 + Rime 魔然<br/>(Top-1 上屏 / 胶囊换码)"]
    F["上游魔然词库 (只读)"] -.->|"~10s 重编热替换"| D
```

| 指标 | 实测结果 |
| :--- | :--- |
| 端侧模型体积 (`v3-Tiny INT8` / `v3-Pro INT8`) | `0.70 MB` / `2.90 MB` |
| 全量前缀树（21.6 万编码）盲打流命中率 | Top-1 **`99.0%`** / Top-3 **`100.0%`** |
| Android 13 (`arm64-v8a`) 单次滑行耗时 | **`6.9 ~ 12.4 ms`**（推理 `6–9 ms` + 束搜索 `0.4–2.8 ms`） |
| Release 版冷加载全量引擎（44 万节点） | **`~300 ms`** |
| Python vs Kotlin 特征提取最大数值误差 | **`9.69e-5`** |

---

## 说明与致谢

- 本仓库仅含源码与脚本，不包含上游词典原文件、个人录制轨迹与签名密钥；预编译安装包与模型文件均通过 GitHub Releases 分发。
- Android 侧补丁遵循上游 [Fcitx5-Android](https://github.com/fcitx5-android/fcitx5-android) 的 `LGPL-2.1-or-later` 协议；致谢 [Project Moran](https://github.com/ksqsf/rime-moran)、[Fcitx5-Android](https://github.com/fcitx5-android/fcitx5-android) 与 [FUTO Open Source](https://huggingface.co/datasets/futo-org/swipe.futo.org)。
