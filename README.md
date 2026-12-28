# moran-swipe

面向 Rime 魔然的离线端侧滑行与单点触控纠错输入法，集成于 Fcitx5-Android。词库、ONNX 模型、单点热区与前端解耦，词库更新或模型迭代时只需重编 `moran_trie.bin` 或替换 `model.onnx` 推到手机，不用重编 APK。

![](docs/images/preview.png)

## 安装

由于 Fcitx5-Android 插件机制只面向后端 C++ 引擎，不开放软键盘触控与绘制接口，目前需要安装本修改版主 APK。采用独立共存包名 `org.fcitx.fcitx5.android.moran`（应用名「小企鹅 (魔然滑行)」），无需卸载原版，直接共享手机里已装的官方 `plugin.rime 0.1.3`。

1. 从 [Releases](https://github.com/xwxYa/moran-swipe/releases/latest) 下载安装 `fcitx5-moran-swipe-arm64-release.apk`。
2. 手机未装过 Rime 插件的，前往 [fcitx5-android 0.1.3](https://github.com/fcitx5-android/fcitx5-android/releases/tag/0.1.3) 下载安装 `org.fcitx.fcitx5.android.plugin.rime-*-arm64-v8a-release.apk`。
3. 在系统设置启用「小企鹅 (魔然滑行)」、添加「中州韵」，将魔然配置放入 `/sdcard/Android/data/org.fcitx.fcitx5.android.moran/files/data/rime/` 后部署。

### 热替换模型与前缀树

将新文件放入 `/sdcard/Android/data/org.fcitx.fcitx5.android.moran/files/moran-swipe/` 即可覆盖内置版本，无需重装 APK：

- `model.onnx`：默认内置 2.90 MB 通用高配版（2.73M）；低性能设备可从 Release 下载 0.70 MB 轻量版 `moran_v6_public_tiny_deploy_int8.onnx` 改名覆盖，或替换为本地微调的个人模型。
- `moran_trie.bin`：上游魔然词库更新后自行重编覆盖。
- `en_trie.bin`（可选）：默认已内置 3.62 MB Google AOSP 血统 6.5 万词离线英文前缀树，有自建英文词表时放入覆盖即可。

## 功能

- 离线中英双语滑行与开放双拼：2.90 MB 通用高配 INT8 模型（另有 0.70 MB 轻量版可选）配合魔然二进制前缀树，覆盖约 27.6 万中文编码、全量两字词、9.5 万简写、高频多字词与原生飞键，真机端到端耗时约 7–13 ms。内置门控开放双拼副轨，词库外新词与自由短语按合法自然码音节出码，由原生 Rime 的 `.gram` 组词；保留原有词库、词序与英文混输，滑完可直接单点 1 位辅助码选词。切换至 Rime 西文或系统英文键盘时，自动切到内置 3.62 MB 6.5 万词离线英文前缀树（基于 Google AOSP 官方美式英语词典并补充现代科技/开发高频词，另配门控无词典自由拼写副轨接住表外生词/变量名）滑出英文单词，支持首选上屏+极简无框淡竖线顶栏多候选点击即替换并收起、Shift/Caps 大小写联动、智能前导空格、网址/邮箱框保护与退格整词撤销，亦可在设置页一键关闭退回英文纯单点。
- 端侧个人活词典与滑行偏置自适应：纯离线记录高频采用词、紫边胶囊纠偏及已确认的开放双拼新词，并按全宽、左手、右手三桶微调滑行起终点 6 参数残差。不改动原生 Rime 同码词序，换机或调宽后自动贴合手感，遇英文与密码框静音，偏置与个人活词典可在设置页分别独立清零。
- 顶栏居中实时预览与全四周出界取消：滑行途中在顶栏正中央浮显当前最佳候选词（自动对齐单手键盘宽度、绝不被第一排手指遮挡，并与松手正式解码 100% 同源）；划错时将手指拖出三行字母区任意外缘（上方工具栏、左右留白或底排空格区），轨迹变灰且顶栏提示「× 松手取消」，松手直接作废，不发码也不写入活词典与采样日志；长按字母键弹出符号菜单后自动锁定不打断左右划选。
- 单点动态热区与断码纠错：按当前键帽尺寸、自然码声韵与词频动态调整下一键点击范围，本地按全宽、左手、右手分别学习按压偏移；键心、辅助码、英文与密码框自动保护。敲出断码支持胶囊提示或自动纠偏，原码保留在右侧胶囊可一键退回，附带可选调试浮层。
- 单手模式与交互：留白侧边栏可切换全宽、左右手及拖拽调整宽高与位置，全宽时点顶部工具栏图标切回单手；候选栏右侧提供 Top-2/3 备选换码、退格整词撤销与 4 档滑行轨迹。
- 跨前端复用：ONNX 模型与 `moran_trie.bin` 与小企鹅前端解耦，可直接复用于同文输入法（Trime）或移植至仓输入法（Hamster）。

## 本地采样与个人微调

在「虚拟键盘 → 本地滑行与点按训练采样」手动开启，默认关闭，完全离线且零网络权限，仅写入手机应用私有目录；遇密码框或英文模式自动停录，关闭立即清空内存挂起态，设置页支持一键清空本地采样文件，目录满 50 MB 按天清理旧文件。只记录未偏置的归一化坐标、键盘尺寸与编码反馈（直接采用、胶囊换码、退格重划、单点落点偏移与吸附反悔）。

日常攒到约 5 MB 即可首次微调轻量版，15–25 MB 适合重训 2.73M 高配版。脚本每次合并全部历史洗净数据，从原始无损底座重训并以固定盲测集把关；桌面 CPU 12 线程下轻量版约 12–40 分钟、高配版约 50 分钟。

```bash
# 1. 拉取采样数据
adb pull /sdcard/Android/data/org.fcitx.fcitx5.android.moran/files/moran-swipe/telemetry/ data/recordings/telemetry_device/

# 2. 离线清洗并切分 20% 盲测集（可加 --pin-blind-from 固定跨代盲测会话组）
python m2/clean_telemetry_v4.py
python -m unittest discover -s m2 -p "test_*.py" -v

# 3. 从无损底座重训个人模型（--arch 可选 tiny 或 pro；加 --public-debiased 可做逆畸变去偏与全姿势对称增强用于公版发布）
python m2/finetune_v4.py --arch tiny --epochs 8 --epoch-size 6400 --batch-size 64 --threads 12
python m2/finetune_v4.py --arch pro --epochs 10 --epoch-size 9600 --batch-size 64 --personal-ratio 0.40 --personal-ctc-weight 1.05 --personal-kl-weight 0.35 --lr 2e-4 --threads 12

# 4. 重编个人前缀树并热推到手机
python m3/build_trie_v3.py --upstream <your-rime-data-dir> --summary models/v4/finetune_moran_v4_pro_deploy_summary.json
python m3/sync_moran_rime_to_device.py --assets-only --model models/v4/moran_v4_pro_deploy_int8.onnx --trie m3/assets/moran_trie.bin

# 5. 单点动态热区离线标定压测
python m3/calibrate_tap_heatmap.py
```

## 自己编译

网页原型与单元测试：

```bash
python scripts/build_lexicon.py --upstream <your-rime-data-dir>
python scripts/serve.py --port 8765
python -m unittest discover -s tests -v
```

重编通用前缀树、构建 Fcitx5-Android 0.1.3（需 Android SDK 36 / NDK 28 / CMake 3.31）及同步配置：

```bash
# 重编通用前缀树（约 10 秒）与离线英文前缀树（约 1 秒，推荐 Google AOSP 官方 en_US_wordlist.combined.gz）
python m3/build_trie_v3.py --upstream <your-rime-data-dir> --neutral-thumb
python m3/build_en_trie.py --aosp <path-to-en_US_wordlist.combined.gz> --max-words 65000

# 合入补丁并编译 APK
python3 m3/apply_fcitx5_patch.py --repo <fcitx5-android-repo> --m3 ./m3
cd <fcitx5-android-repo>
MORAN_SWIPE_ROOT=<moran-swipe-repo> ./gradlew :app:testDebugUnitTest --tests "*MoranSwipeAlignmentTest*" -PbuildABI=arm64-v8a
./gradlew :app:assembleRelease -PbuildABI=arm64-v8a

# ADB 同步电脑端魔然配置与滑行热资产（只读源目录；加 --custom-only 仅同步 moran.custom.yaml）
python m3/sync_moran_rime_to_device.py --rime-src <your-rime-data-dir>
```

## 实测数据

| 指标 | 结果 |
| :--- | :--- |
| 公版模型体积与推理（1T CPU） | 2.90 MB 高配版（~7–10 ms，APK 默认内置）/ 0.70 MB 轻量版（~2.4 ms） |
| v6 公版 2.73M 通用验收（零偏置树） | 双手 88.7% / 左手 93.0% / 右手 94.0% / 全量 2,194 盲测 81.1%（Top-3 94.2%，Top-5 96.6%） |
| v6 公版 531K 轻量验收（零偏置树） | 双手 90.0% / 左手 93.0% / 右手 94.0% / 全量 2,194 盲测 80.0%（Top-3 93.6%，Top-5 96.4%） |
| 77% 单手窄屏 2.73M 个人精调（2,194 条盲测） | Top-1 83.4%，Top-3 94.9%，Top-5 97.0%；6 码+ 长词 82.3%，困难错题 42.3% |
| 零重训离线英文滑行（AOSP 65k 词表 / 250 高频词） | `v6 Public Pro` Top-1 95.2% / Top-3 99.6% |
| 全尺寸单点动态热区离线标定 | 正常单点保持 99.7%，辅码与合法双拼人名误杀 0.0%，非法邻键骑缝纠偏 100% |
| Android 13 端到端单次滑行耗时 | 6.9–12.4 ms |
| Release 版冷加载耗时 | ~300 ms |
| Python 与 Kotlin 特征提取最大误差 | 9.69e-5 |

## 说明与协议

仓库仅含源码与脚本，不包含上游词典原文件、个人录制轨迹与签名密钥，预编译产物均在 Releases 分发。

Android 侧补丁遵循上游 [Fcitx5-Android](https://github.com/fcitx5-android/fcitx5-android) 的 `LGPL-2.1-or-later` 协议；词库与数据集参考自 [Project Moran](https://github.com/ksqsf/rime-moran) 与 [FUTO Open Source](https://huggingface.co/datasets/futo-org/swipe.futo.org)。
