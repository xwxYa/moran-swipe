# moran-swipe

面向 **Rime 魔然（自然码双拼 + 简码 + 飞键 + 辅助码）** 的离线端侧神经滑行输入系统，集成于 **Fcitx5-Android + 原生 Rime 插件**。

核心设计：**词库与神经网络完全热解耦**——魔然上游词库更新时，只需约 10 秒重编二进制前缀树 `moran_trie.bin` 热替换到手机即可生效，无需重训模型或重新编译 APK。

![](docs/images/preview.png)

---

## 直接安装（零编译，可与原版小企鹅共存）

> 由于 Fcitx5-Android 插件机制仅面向后端 C++ 引擎、不开放软键盘触控与绘制接口，目前需安装本修改版主 APK。安装包采用独立共存包名（`org.fcitx.fcitx5.android.moran`，应用名 **小企鹅 (魔然滑行)**），**无需卸载原版小企鹅，且直接共享手机里已安装的官方 `plugin.rime 0.1.3`**。

1. 前往本仓库 [Releases](https://github.com/xwxYa/moran-swipe/releases/latest) 下载 **`fcitx5-moran-swipe-arm64-release.apk`**（已内置 `0.70 MB` 端侧模型 + 零个人偏置通用魔然前缀树，含魔然 3 条原生飞键）；
2. 若手机尚未安装 Rime 插件，前往官方 [fcitx5-android 0.1.3 Release](https://github.com/fcitx5-android/fcitx5-android/releases/tag/0.1.3) 下载 **`org.fcitx.fcitx5.android.plugin.rime-*-arm64-v8a-release.apk`** 并安装（若原版小企鹅已装过该插件，直接共享即可）；
3. 在系统设置启用「小企鹅 (魔然滑行)」、添加「中州韵」，将你的魔然配置放入手机 `/sdcard/Android/data/org.fcitx.fcitx5.android.moran/files/data/rime/` 后部署即可直接滑行。

**可选热替换（免重装 APK）**：
- 在手机 `/sdcard/Android/data/org.fcitx.fcitx5.android.moran/files/moran-swipe/` 放入新文件即可覆盖内置版本：
  - `model.onnx`：可从 Release 下载 `2.90 MB` 高配版 `moran_v3_pro_deploy_int8.onnx` 重命名后放入；
  - `moran_trie.bin`：魔然词库更新后自己重编并覆盖即可。

---

## 核心特性

- **极速离线解码**：`0.70 MB` INT8 轻量模型 + 紧凑二进制前缀树（约 21.6 万编码，覆盖全量魔然简写、高频多字词与原生飞键），真机端到端仅 **`7–12 ms`**。
- **原生接入 Rime 魔然**：只向原生 Rime 输送 Top-K 魔然键码，完整保留词库、`.gram` 语法模型与英文混输；滑完后顺手单点辅助码字母即可精调选字。
- **可视化自由单手与交互打磨**：
  - 留白侧边快捷栏支持一键展开全宽、镜像切左/右手与呼出调整框，全宽时点顶部展开工具栏图标即可 **1 步速回上次单手布局**；
  - 可视化调整浮层采用硬件矩阵零重排预览，支持四边/四角缩放宽高、中心十字自由拖移位置与底部抬升、贴边磁吸微震、自适应主题柔化配色与实时尺寸读数（滑行坐标按实时按键包围盒动态归一化，任意尺寸 100% 自适应）；
  - 候选栏右侧提供 Top-2/3 紫边备选编码胶囊一键换码、刚滑完单点退格整词撤销、以及 4 档无缝锥形丝带轨迹。
- **跨输入法通用**：滑行核心仅做「屏幕轨迹 → Top-K 键码」，与小企鹅前端解耦——`ONNX` 模型与 `moran_trie.bin` 可直接复用于 **同文输入法（Trime，Kotlin 算法原样复用）** 或 **仓输入法（Hamster，iOS 移植推理与束搜索）**。

---

## 后续计划（Roadmap）

- [x] **可视化自由单手调整**：留白侧边快捷栏、顶部工具栏一键切回单手、硬件矩阵自由拖拽缩放宽高/水平留缝/底距抬升与自适应主题柔化色阶。
- [ ] **单点防误触纠错与动态热区**：复用现成 26 键实时几何框与 21.6 万魔然词频前缀树，实现单手拇指下偏补偿、边缘骑缝隐形动态热区与 4 码以上断码/按反空间纠错（严格保护魔然简码与辅助码筛选，绝不乱改键心输入）。
- [ ] **主力实战微调与模型迭代**：结合真实日常使用收集的高频错滑反馈，持续打磨滑动触发灵敏度与短滑手感，并通过外部热替换直接升级模型（无需重编 APK）。
- [ ] **设置项完善与上游版本维护**：补充灵敏度、备选胶囊数量与点按纠错档位等可调选项，按需跟进 `Fcitx5-Android` 大版本与魔然词库更新。
- [ ] **跨 Rime 前端生态适配**：欢迎协作将同一套离线模型与 `moran_trie.bin` 二进制前缀树移植至同文输入法（Trime）与仓输入法（Hamster）。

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
| 端侧模型体积 (`v3-Tiny INT8` / `v3-Pro INT8`) | `0.70 MB` / `2.90 MB` |
| 全量前缀树（21.6 万编码）盲打流命中率 | Top-1 **`99.0%`** / Top-3 **`100.0%`** |
| Android 13 (`arm64-v8a`) 单次滑行耗时 | **`6.9 ~ 12.4 ms`**（推理 `6–9 ms` + 束搜索 `0.4–2.8 ms`） |
| Release 版冷加载全量引擎（44 万节点） | **`~300 ms`** |
| Python vs Kotlin 特征提取最大数值误差 | **`9.69e-5`** |

---

## 说明与致谢

- 本仓库仅含源码与脚本，不包含上游词典原文件、个人录制轨迹与签名密钥；预编译安装包与模型文件均通过 GitHub Releases 分发。
- Android 侧补丁遵循上游 [Fcitx5-Android](https://github.com/fcitx5-android/fcitx5-android) 的 `LGPL-2.1-or-later` 协议；致谢 [Project Moran](https://github.com/ksqsf/rime-moran)、[Fcitx5-Android](https://github.com/fcitx5-android/fcitx5-android) 与 [FUTO Open Source](https://huggingface.co/datasets/futo-org/swipe.futo.org)。
