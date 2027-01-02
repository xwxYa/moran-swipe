# moran-swipe

面向 Rime 魔然的离线滑行与单点纠错输入法，基于 Fcitx5-Android。词库、ONNX 模型与输入法前端解耦，更新词库或换模型只需推送 `moran_trie.bin` / `model.onnx` 到手机，不用重编 APK。

在线试滑：[yibi-type.pages.dev](https://yibi-type.pages.dev)，支持全拼、小鹤双拼与魔然双拼。公版模型目前缺多人滑行数据，欢迎在「跟打」模式滑几篇短文并自愿提交匿名轨迹（不含输入内容，默认不上传）。

![](docs/images/preview.png)

## 特性

- 离线双语与混滑：内置 `2.08 MB` `v7` 模型，中文支持魔然全量两字词、9.5 万简写、原生飞键与词库外自由拼词，不改动原生 Rime 词序，滑完可直接点 1 位辅码；中文状态下可直接滑出 `github`、`python` 等 4 字母以上常见英文词并在右侧保留中文备选；英文模式按需加载 6.5 万词英文词库，支持不画圈直滑双字母词（如 `call`、`good`）、顶栏备选替换、大小写联动与退格整词撤销。
- 结合上文猜词：自动只读映射手机 `data/rime/` 下的 `.gram` 语法模型（零额外体积与堆内存占用），滑偏分不出胜负时结合光标前汉字挑更通顺的词。
- 顶栏预览与出界取消：滑行时在顶栏居中预览当前词，划出字母区任意边界松手取消；长按符号菜单自动锁定；右侧保留紫边换码胶囊。
- 自由单手与平板布局：横竖屏独立记忆，留白侧边栏一键切换全宽与左右手，支持可视化拖拽宽高与位置（横屏及平板可缩窄至 `32%`）。
- 防误触、纠错与本地自适应：按魔然双拼组合微调按键感应范围，支持打错字提示或自动纠正，并在本地适应常用词与手指落点偏移；所有专属选项集中在首页「魔然滑行与单手设置」内，全程零网络权限。
- 扩展联动（可选）：在设置页「扩展联动（说点啥）」中可按需开启 [BiBi-Keyboard](https://github.com/BryceWG/BiBi-Keyboard) 的长按空格语音输入与跨端剪贴板同步。

## 基准评测

![](docs/images/benchmark_v7.png)

| 模型 | 体积 | 延迟 | 中文 2,194 | 中文 200 | 英文 2,000 | 英文 200 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `SHARK2` | 2.66 MB | 4.98 ms | 50.1% | 65.0% | - | - |
| `Gboard` | 闭源 | 真机 | - | 68.0% | - | 88.5% |
| [FUTO Enc](https://huggingface.co/futo-org/futo-swipe) | 1.00 MB | 1.65 ms\* | 73.1% | 75.0% | 83.9% | 84.0% |
| FUTO Enc+Dec | 2.25 MB | - | - | - | **89.1%** | **91.0%** |
| `v3 Large` | 7.80 MB | 11.59 ms | 73.7% | - | - | - |
| `v6 Tiny` | 0.70 MB | 2.12 ms | 80.0% | - | - | - |
| `v6 Pro` | 2.90 MB | 5.67 ms | 81.1% | 79.5% | 81.4% | 81.5% |
| `v7 base` | 2.08 MB | 1.44 ms | 71.0% | 68.5% | 84.6% | 86.0% |
| **`v7`** | **2.08 MB** | **1.44 ms** | **83.4%** | **86.5%** | 83.1% | 83.5% |

- 指标均为 Top-1，离线项统一使用零偏置中/英前缀树与 `beam=64`；`v7` 中文 2,194 Top-3/5 为 `95.7% / 97.6%`（配个人树 `83.6% / 95.7% / 97.6%`），三姿势均分 `89.7% / 93.0% / 93.0%`。
- `v7 base` 未含任何个人数据；`v7` 经 8k 去偏魔然双拼微调。中文 200 为单人标准 4 码去偏盲测（剔除简码与飞键，多音字全包容）；英文 2,000 / 200 取自零泄露公开集 [FUTO swipe-2](https://huggingface.co/datasets/futo-org/swipe.futo.org)；`Gboard` 为真机内核多点触控原速黑盒回放。
- \*FUTO 延迟引自 [arXiv:2606.25247](https://arxiv.org/abs/2606.25247)，其余为同机单线程 CPU p50；主流国产输入法双拼暂不支持滑行。

## 安装

采用独立共存包名 `org.fcitx.fcitx5.android.moran`（「小企鹅 (魔然滑行)」），无需卸载原版，共享官方 `plugin.rime 0.1.3`。

1. 从 [Releases](https://github.com/xwxYa/moran-swipe/releases/latest) 安装 `fcitx5-moran-swipe-arm64-release.apk`。
2. 未装过 Rime 插件的，另装 [fcitx5-android 0.1.3](https://github.com/fcitx5-android/fcitx5-android/releases/tag/0.1.3) 的 `plugin.rime`（arm64-v8a）。
3. 打开「小企鹅 (魔然滑行)」首页，点 **「一键导入魔然方案 / 模型」** 选取魔然官方 `.zip`（或电脑打包的 Rime 目录 `.zip` / `.gram` 语法模型），应用会自动解压过滤小狼毫文件、启用「中州韵」并触发部署，可选一键写入手机端词辅推荐配置（无需 Root，绕开 `Android/data` 权限限制）。

热替换资产（同入口直接选 `.onnx` / `.bin` 即可热加载，或手动放入 `/sdcard/Android/data/org.fcitx.fcitx5.android.moran/files/moran-swipe/`）：

- `model.onnx`：模型文件（默认内置 `2.08 MB` `v7` 去偏公版）。
- `moran_trie.bin`：中文魔然前缀树。
- `en_trie.bin`：离线英文前缀树（可选）。

## 模型与训练

### 架构设计

`MoranSqueezeV7` 以 64 帧 × 48 维平移不变运动学特征为输入，输出 27 维 CTC 对数概率（26 字母 + blank）。主干放弃传统 Conformer 的 `1×1 Conv1d`，改为通道末位（`[B, T, C]`）纯 `Linear` 投影配合 `64 → 32 → 64` 亚像素时间沙漏下采样与还原，部署时仅对 `MatMul / Gemm` 执行动态 INT8 量化，彻底绕开 ARM64 CPU 上耗时偏高的 `ConvInteger` 算子。最终 `1.99M` 参数模型体积压至 `2.08 MB`，单线程 CPU p50 由 `5.67 ms` 降至 `1.44 ms`（`3.9×`）。

### 两阶段训练

| 阶段 | 数据构成 | 核心目标与策略 | 产物 |
| :--- | :--- | :--- | :--- |
| **Stage 1** 通用底座 | 26 万条公开 FUTO 轨迹 + 4.5 万魔然词库与 9.5 万简写合成轨迹 | 冻结 `v3 Pro FP32` 教师全帧级 KL 蒸馏 + `InterCTC` 联合预训练，不含任何个人数据 | `moran_v7_pro_base_fp32.onnx` (`7.65 MB`) |
| **Stage 2A** 分布适配 | 本地真手轨迹 + FUTO / 魔然合成回放 | 从无损 FP32 底座直读权重（避免多轮微调套娃遗忘）；真手低 KL 吸收、回放高 KL 锚定；启用 `--public-debiased` 时按宽度分桶做 2×2 精确逆畸变归零，并以 `50% 中立 / 25% 左手 / 25% 右手` 对称增强 | 个人或去偏公版权重 |
| **Stage 2B** 序列判别 | 全量训练集在线扫描挖掘的 Top-4 竞争码组 | 对齐前缀树真实静态先验（词频、标志位、起终点几何惩罚）构造组内 margin 对比损失 + 锚定 KL，按盲测指标只升不降留优 | `moran_v7_*_int8.onnx` (`2.08 MB`) |

### 本地采样与个人微调

在「魔然滑行与单手设置 → 本地数据与重置 → 记录本地训练数据」手动开启（默认关闭、无网络权限、英文与密码框自动暂停、50 MB 滚动清理，同页提供弹窗确认一键清空）。仅记录归一化坐标、键帽尺寸与选词反馈。

直接基于 [Releases](https://github.com/xwxYa/moran-swipe/releases/latest) 中的零个人数据无损底座 `moran_v7_pro_base_fp32.onnx` 微调个人模型：

```bash
# 1. 拉取手机采样并执行五道门神清洗（默认输出至 data/recordings/cleaned_v4，自动按会话隔离 20% 盲测集）
adb pull /sdcard/Android/data/org.fcitx.fcitx5.android.moran/files/moran-swipe/telemetry/ data/recordings/telemetry_device/
python m2/clean_telemetry_v4.py \
  --trie m3/assets/moran_trie.bin \
  --teacher-onnx models/v7_public/moran_v7_public_pro_deploy_int8.onnx \
  --deploy-tiny-onnx models/v7_public/moran_v7_public_pro_deploy_int8.onnx
python -m unittest discover -s m2 -p "test_*.py" -v

# 2. Stage 2 微调（--fast-futo-replay 仅使用轻量 FUTO dev/test 回放；构建去偏公版时追加 --public-debiased）
python m2/train_moran_v7.py --stage finetune --arch pro \
  --init-fp32-onnx models/v7_base/moran_v7_pro_base_fp32.onnx \
  --fast-futo-replay --futo-cache data/futo_cache \
  --train-jsonl data/recordings/cleaned_v4/personal_train_v4.jsonl \
  --blind-jsonl data/recordings/cleaned_v4/personal_blind_test_v4.jsonl \
  --meta-json data/recordings/cleaned_v4/clean_report_v4.json \
  --upstream-dir <your-rime-data-dir> --trie m3/assets/moran_trie.bin \
  --out-dir models/v7 --out-prefix moran_v7_pro_deploy --epochs 16 --disc-epochs 4

# 3. 按个人采样重拟合前缀树并将新模型热推至手机（零重编 APK）
python m3/build_trie_v3.py --upstream <your-rime-data-dir> --summary data/recordings/cleaned_v4/clean_report_v4.json --out m3/assets/moran_trie.bin
python m3/sync_moran_rime_to_device.py --assets-only --model models/v7/moran_v7_pro_deploy_int8.onnx --trie m3/assets/moran_trie.bin
```

如需从零复现 Stage 1 通用底座（需先通过 `m2/train_moran_v3.py` 备妥 FP32 教师模型并缓存 FUTO 数据集）：

```bash
python m2/train_moran_v7.py --stage base --arch pro \
  --teacher-fp32 models/v3/moran_v3_pro_fp32.onnx \
  --futo-cache data/futo_cache --futo-target 260000 \
  --blind-jsonl data/recordings/cleaned_v4/personal_blind_test_v4.jsonl \
  --meta-json data/recordings/cleaned_v4/clean_report_v4.json \
  --upstream-dir <your-rime-data-dir> --trie m3/assets/moran_trie_public.bin \
  --out-dir models/v7_base --out-prefix moran_v7_pro_base --epochs 24 --inter-ctc-weight 0.25
```

## 编译

需 Android SDK 36 / NDK 28 / CMake 3.31：

```bash
# 编译零偏置中英前缀树
python m3/build_trie_v3.py --upstream <your-rime-data-dir> --neutral-thumb --out m3/assets/moran_trie_public.bin
python m3/build_en_trie.py --aosp <en_US_wordlist.combined.gz> --max-words 65000

# 合入 Fcitx5-Android 0.1.3 补丁并编译
python3 m3/apply_fcitx5_patch.py --repo <fcitx5-android-repo> --m3 ./m3 \
  --model models/v7_public/moran_v7_public_pro_deploy_int8.onnx \
  --trie m3/assets/moran_trie_public.bin --en-trie m3/assets/moran_en_trie.bin
cd <fcitx5-android-repo>
MORAN_SWIPE_ROOT=<moran-swipe-repo> ./gradlew :app:testDebugUnitTest --tests "*MoranSwipeAlignmentTest*" --tests "org.fcitx.fcitx5.android.link.*" -PbuildABI=arm64-v8a
./gradlew :app:assembleRelease -PbuildABI=arm64-v8a
```

网页原型与单测：

```bash
python scripts/build_lexicon.py --upstream <your-rime-data-dir>
python scripts/serve.py --port 8765
python -m unittest discover -s tests -v
```

## 协议

仓库不含上游词典原文件、个人轨迹与签名密钥，预编译包见 Releases。Android 侧补丁遵循 [Fcitx5-Android](https://github.com/fcitx5-android/fcitx5-android) 的 `LGPL-2.1-or-later`；跨进程语音与剪贴板桥接参考自 [BiBi-Keyboard](https://github.com/BryceWG/BiBi-Keyboard)；词库与公开数据集参考自 [Project Moran](https://github.com/ksqsf/rime-moran) 与 [FUTO](https://huggingface.co/datasets/futo-org/swipe.futo.org)。
