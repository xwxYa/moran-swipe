# moran-swipe

面向 **Rime 魔然** 的离线端侧神经滑行与全尺寸单点触控纠错输入系统，集成于 **Fcitx5-Android + 原生 Rime 插件**。

核心设计：**词库、神经网络、单点空间热区与输入法前端彻底热解耦**，魔然上游词库更新或个人模型迭代时，只需约 10 秒重编二进制前缀树 `moran_trie.bin` 或替换 `model.onnx` 热推到手机即可生效，无需重新编译 APK。

![](docs/images/preview.png)

---

## 直接安装

> 由于 Fcitx5-Android 插件机制仅面向后端 C++ 引擎、不开放软键盘触控与绘制接口，目前需安装本修改版主 APK。安装包采用独立共存包名（`org.fcitx.fcitx5.android.moran`，应用名 **小企鹅 (魔然滑行)**），**无需卸载原版小企鹅，且直接共享手机里已安装的官方 `plugin.rime 0.1.3`**。

1. 前往本仓库 [Releases](https://github.com/xwxYa/moran-swipe/releases/latest) 下载 **`fcitx5-moran-swipe-arm64-release.apk`**；
2. 若手机尚未安装 Rime 插件，前往官方 [fcitx5-android 0.1.3 Release](https://github.com/fcitx5-android/fcitx5-android/releases/tag/0.1.3) 下载 **`org.fcitx.fcitx5.android.plugin.rime-*-arm64-v8a-release.apk`** 并安装（若原版小企鹅已装过该插件，直接共享即可）；
3. 在系统设置启用「小企鹅 (魔然滑行)」、添加「中州韵」，将你的魔然配置放入手机 `/sdcard/Android/data/org.fcitx.fcitx5.android.moran/files/data/rime/` 后部署即可直接滑行。

**可选热替换（免重装 APK）**：
- 在手机 `/sdcard/Android/data/org.fcitx.fcitx5.android.moran/files/moran-swipe/` 放入新文件即可覆盖内置版本：
  - `model.onnx`：可从 Release 下载 `2.90 MB` 高配版 `moran_v3_pro_deploy_int8.onnx` 重命名后放入；
  - `moran_trie.bin`：魔然词库更新后自己重编并覆盖即可。

---

## 核心特性

- **极速离线滑行**：`0.70 MB` 端侧轻量模型配合全量魔然二进制前缀树，覆盖约 21.6 万编码、全量 9.5 万简写、高频多字词与原生飞键，真机端到端仅 **`7–12 ms`**。
- **原生接入 Rime 魔然**：只向原生 Rime 输送 Top-K 魔然键码，保留原有词库、词序、`.gram` 语法模型与英文混输。滑完单字或词语后直接单点 1 位辅助码即可精调选词。
- **单点动态热区与断码纠错**：按当前键帽尺寸、自然码声韵与词频动态调整下一键热区，兼顾全宽与单手窄屏，并在本地按布局自学习按压偏移。按键中心、辅助码、英文与密码框自动保护；敲出断码支持胶囊提示或自动纠偏并保留原码一键退回，附带可选调试浮层。
- **可视化自由单手与交互**：留白侧边栏支持一键展开全宽、切换左右手与自由拖拽调整宽高和位置，全宽时点顶部工具栏图标一步回到单手；候选栏右侧提供 Top-2/3 备选胶囊换码、退格整词撤销与 4 档丝带轨迹。
- **跨输入法通用**：滑行解码与单点热区均与小企鹅前端解耦，同一套 `ONNX` 模型与 `moran_trie.bin` 可直接复用于同文输入法 Trime 或移植至仓输入法 Hamster。

---

## 本地采样与个人微调

如果你的单手握持姿势或窄屏宽度比较特别，可以用内置采样器收集自己的日常轨迹，在本地电脑微调专属模型与前缀树，全程无需上传任何数据。

- **隐私与边界**：在「虚拟键盘 → 本地滑行与点按训练采样」中手动开启，默认关闭且完全离线，仅写入手机应用专属目录，遇密码框自动静音，目录超过 50 MB 自动按天淘汰旧文件。
- **记录内容**：只记录未偏置的归一化坐标、当前键盘尺寸与魔然编码反馈，包括直接采用、点击紫边胶囊换码、退格重划、手敲补打以及单点落点偏移。
- **训练方式**：日常使用攒到约 5 MB 即可首次微调，后续攒到 15–25 MB 再迭代提升更明显。脚本每次都会合并全部历史洗净数据，从原始无损底座重炼并由固定盲测集把关，防止过拟合或遗忘生僻词；轻量版在普通桌面 CPU 上约 12 分钟即可完成，生成的新模型与前缀树直接热推到手机生效，无需重编 APK。

```bash
# 1. 拉取手机本地采样至隔离目录
adb pull /sdcard/Android/data/org.fcitx.fcitx5.android.moran/files/moran-swipe/telemetry/ data/recordings/telemetry_device/

# 2. 离线脱敏清洗并切分 20% 固定盲测集
python m2/clean_telemetry_v4.py
python -m unittest discover -s m2 -p "test_*.py" -v

# 3. 从原始无损底座重炼个人模型，桌面 CPU 12 线程约 12 分钟
python m2/finetune_v4.py --epochs 8 --epoch-size 6400 --batch-size 64 --threads 12

# 4. 重编匹配当前主力宽度的个人前缀树并免重装热推至手机
python m3/build_trie_v3.py --upstream <your-rime-data-dir> --summary models/v4/finetune_v4_summary.json
python m3/sync_moran_rime_to_device.py --assets-only --model models/v4/moran_v4_tiny_deploy_int8.onnx --trie m3/assets/moran_trie.bin

# 5. 单点动态热区离线标定压测
python m3/calibrate_tap_heatmap.py
```

---

## 后续计划

- [x] **可视化自由单手调整**：留白侧边快捷栏、顶部工具栏一键切回单手、硬件加速自由拖拽调整宽高、位置与底距。
- [x] **单点动态热区与智能断码纠错**：全尺寸自适应热区、自然码声韵兜底、纯本地按布局学习按压偏移、断码胶囊提示与自动纠偏，以及可选调试浮层。
- [x] **本地日常采样与个人模型微调**：端侧匿名坐标采样、离线脱敏清洗与盲测评估、纯本地重炼个人模型并免重装热推。
- [ ] **高配模型迭代与上游跟进**：积累更大规模真手后拓展 `2.73M` 高配版精调，按需跟进 `Fcitx5-Android` 与魔然词库更新。
- [ ] **跨 Rime 前端适配**：欢迎协作将同一套离线模型、`moran_trie.bin` 前缀树与单点热区算法移植至同文输入法 Trime 与仓输入法 Hamster。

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

# 通过 ADB 同步电脑端魔然配置与滑行热资产（严格只读源目录；加 --custom-only 可仅更新手机独立 moran.custom.yaml）
python m3/sync_moran_rime_to_device.py --rime-src <your-rime-data-dir>
```

---

## 目录结构

```text
moran-swipe/
├── docs/      # 展示效果图与文档资源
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
| 端侧模型体积 | `0.70 MB` 轻量版 / `2.90 MB` 高配版 |
| 全量 21.6 万编码自由流盲打命中率 | Top-1 **`99.0%`** / Top-3 **`100.0%`** |
| 77% 单手窄屏个人二轮精调 224 条盲测 | Top-1 **`63.4% → 73.2%`**，总 Top-3 **`90.2%`** / Top-5 **`94.6%`** |
| 全尺寸单点动态热区离线标定 | 正常单点保持 **`99.7%`** / 辅码与合法双拼人名误杀 **`0.0%`** / 非法邻键骑缝纠偏 **`100%`** |
| Android 13 端到端单次滑行耗时 | **`6.9 ~ 12.4 ms`** |
| Release 版冷加载全量引擎 | **`~300 ms`** |
| Python 与 Kotlin 特征提取最大数值误差 | **`9.69e-5`** |

---

## 说明与致谢

- 本仓库仅含源码与脚本，不包含上游词典原文件、个人录制轨迹与签名密钥；预编译安装包与模型文件均通过 GitHub Releases 分发。
- Android 侧补丁遵循上游 [Fcitx5-Android](https://github.com/fcitx5-android/fcitx5-android) 的 `LGPL-2.1-or-later` 协议；致谢 [Project Moran](https://github.com/ksqsf/rime-moran)、[Fcitx5-Android](https://github.com/fcitx5-android/fcitx5-android) 与 [FUTO Open Source](https://huggingface.co/datasets/futo-org/swipe.futo.org)。
