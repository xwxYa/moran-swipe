#!/usr/bin/env python3
"""将电脑端魔然 Rime 全套配置与语言模型（严格只读）一键同步到手机 Fcitx5-Android。

功能：
1. 严格只读电脑端魔然 Rime 数据目录（通过 `--rime-src` 或环境变量 `MORAN_RIME_SRC` 指定），绝不向原目录写入任何文件。
2. 自动过滤 Windows 小狼毫专属文件（weasel*.yaml / installation.yaml / user.yaml / build/ / *.userdb/），
   将剩余全套方案、dict.yaml、.gram 语言模型、lua/、opencc/ 打包推送至手机
   `/sdcard/Android/data/org.fcitx.fcitx5.android/files/data/rime/`。
3. 同时支持将 M3 热插拔端侧资产（`model.onnx` + `moran_trie.bin`）热推送至
   `/sdcard/Android/data/org.fcitx.fcitx5.android/files/moran-swipe/`，实现词库/模型免重编热更新。
"""

from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import tarfile
import tempfile
import time

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_RIME_SRC = pathlib.Path(os.environ.get("MORAN_RIME_SRC") or (ROOT_DIR / "data" / "upstream"))
DEFAULT_PACKAGE = "org.fcitx.fcitx5.android.moran"

SKIP_DIRS = {"build", "sync", ".git", "__pycache__"}
SKIP_PREFIXES = ("weasel",)
SKIP_EXACT = {"installation.yaml", "user.yaml"}

# 手机端专属极简候选栏 + 原生词辅配置（不修改电脑端原文件）：
# 隐藏 ⚡ 图标与简快码/辅码/出简让全提示以省出手机候选宽度，同时开启零改词序的词辅筛选与词语级出简让全
MOBILE_MORAN_CUSTOM_YAML = """# 手机端专属 moran.custom.yaml（由 moran-swipe 自动生成，不影响电脑端配置）
patch:
  "moran/enable_quick_code_hint": false
  "moran/quick_code_indicator": ""
  "moran/quick_code_hint_indicator": ""
  "moran/enable_aux_hint": false
  "moran/ijrq/show_hint": false
  "moran/enable_word_filter": true
  "moran/word_filter_match_indicator": ""
  "moran/ijrq/enable_word": true
  "moran/pin/panacea/freestyle": true
"""


def should_include(rel_path: pathlib.PurePosixPath) -> bool:
    parts = rel_path.parts
    if not parts:
        return False
    top = parts[0]
    if top in SKIP_DIRS or top.endswith(".userdb"):
        return False
    name = parts[-1]
    if name in SKIP_EXACT:
        return False
    if any(name.startswith(p) for p in SKIP_PREFIXES):
        return False
    # 跳过类似 default.custom.yaml.20261017-231956 备份文件
    if ".202" in name:
        return False
    if name.endswith((".bin", ".table.bin", ".prism.bin", ".reverse.bin", ".log", ".tmp")):
        return False
    return True


def run_adb(args: list[str], *, check: bool = True) -> subprocess.CompletedProcess:
    cmd = ["adb", *args]
    return subprocess.run(cmd, check=check, text=True, capture_output=True)


def sync_rime(src_dir: pathlib.Path, package_id: str = DEFAULT_PACKAGE) -> dict:
    device_rime_dir = f"/sdcard/Android/data/{package_id}/files/data/rime"
    t0 = time.perf_counter()
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Rime 目录不存在: {src_dir}")

    included: list[tuple[pathlib.Path, str]] = []
    total_bytes = 0
    for p in sorted(src_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = pathlib.PurePosixPath(p.relative_to(src_dir).as_posix())
        if not should_include(rel):
            continue
        included.append((p, rel.as_posix()))
        total_bytes += p.stat().st_size

    with tempfile.TemporaryDirectory() as td:
        tar_path = pathlib.Path(td) / "moran_rime_bundle.tar"
        mobile_custom = pathlib.Path(td) / "moran.custom.yaml"
        mobile_custom.write_text(MOBILE_MORAN_CUSTOM_YAML, encoding="utf-8", newline="\n")
        with tarfile.open(tar_path, "w") as tf:
            for abs_p, arc_name in included:
                if arc_name == "moran.custom.yaml":
                    tf.add(mobile_custom, arcname="moran.custom.yaml")
                else:
                    tf.add(abs_p, arcname=arc_name)
        tar_mb = tar_path.stat().st_size / (1024 * 1024)
        print(f"[Rime] 打包完成: {len(included)} 个文件, 原始 {total_bytes/1024/1024:.2f} MB (tar {tar_mb:.2f} MB)")

        remote_tar = "/data/local/tmp/moran_rime_bundle.tar"
        run_adb(["push", str(tar_path), remote_tar])
        # 确保目标目录存在并干净解压（避免 root 权限导致的归属异常，优先普通 shell，失败再 su）
        unpack_cmd = (
            f"mkdir -p '{device_rime_dir}' && "
            f"tar -xf '{remote_tar}' -C '{device_rime_dir}' && "
            f"rm -f '{remote_tar}'"
        )
        res = run_adb(["shell", unpack_cmd], check=False)
        if res.returncode != 0:
            res2 = run_adb(["shell", f"su -c \"{unpack_cmd}\""], check=True)
            print("[Rime] 通过 su 完成解压:", res2.stdout.strip())

    # 写一份干净的 default.custom.yaml 检查（保留用户原有 default.custom.yaml，不额外覆盖）
    elapsed = round(time.perf_counter() - t0, 2)
    return {"files": len(included), "total_mb": round(total_bytes / (1024 * 1024), 2), "elapsed_s": elapsed}


def sync_swipe_assets(model_path: pathlib.Path, trie_path: pathlib.Path, package_id: str = DEFAULT_PACKAGE) -> dict:
    device_swipe_dir = f"/sdcard/Android/data/{package_id}/files/moran-swipe"
    t0 = time.perf_counter()
    if not model_path.is_file():
        raise FileNotFoundError(f"模型不存在: {model_path}")
    if not trie_path.is_file():
        raise FileNotFoundError(f"二进制前缀树不存在: {trie_path}")

    run_adb(["shell", f"mkdir -p '{device_swipe_dir}'"], check=False)
    # 先 push 到 /data/local/tmp 再移动，兼容 Android 13 Scoped Storage 限制
    for src, dst_name in [(model_path, "model.onnx"), (trie_path, "moran_trie.bin")]:
        tmp_remote = f"/data/local/tmp/{dst_name}"
        dst_remote = f"{device_swipe_dir}/{dst_name}"
        run_adb(["push", str(src), tmp_remote])
        mv_cmd = f"mkdir -p '{device_swipe_dir}' && cp -f '{tmp_remote}' '{dst_remote}' && rm -f '{tmp_remote}'"
        res = run_adb(["shell", mv_cmd], check=False)
        if res.returncode != 0:
            run_adb(["shell", f"su -c \"{mv_cmd}\""], check=True)

    return {
        "model_mb": round(model_path.stat().st_size / (1024 * 1024), 2),
        "trie_mb": round(trie_path.stat().st_size / (1024 * 1024), 2),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def push_mobile_custom_yaml(package_id: str = DEFAULT_PACKAGE) -> dict:
    """仅更新手机端独立 moran.custom.yaml（不触碰电脑端任何原文件，保留用户词库与其他方案）。"""
    device_rime_dir = f"/sdcard/Android/data/{package_id}/files/data/rime"
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as td:
        mobile_custom = pathlib.Path(td) / "moran.custom.yaml"
        mobile_custom.write_text(MOBILE_MORAN_CUSTOM_YAML, encoding="utf-8", newline="\n")
        tmp_remote = "/data/local/tmp/moran.custom.yaml"
        dst_remote = f"{device_rime_dir}/moran.custom.yaml"
        run_adb(["push", str(mobile_custom), tmp_remote])
        mv_cmd = f"mkdir -p '{device_rime_dir}' && cp -f '{tmp_remote}' '{dst_remote}' && rm -f '{tmp_remote}'"
        res = run_adb(["shell", mv_cmd], check=False)
        if res.returncode != 0:
            run_adb(["shell", f"su -c \"{mv_cmd}\""], check=True)
    return {"target": dst_remote, "elapsed_s": round(time.perf_counter() - t0, 2)}


def fix_device_permissions(package_id: str = DEFAULT_PACKAGE) -> None:
    """对齐 Android 13 外部专属目录的 uid:media_rw 属主与 SELinux 上下文，防 Rime 写 build/ 报 Permission denied。"""
    script = (
        f'DIR="/data/media/0/Android/data/{package_id}"\n'
        'if [ -d "$DIR/files" ]; then\n'
        '  UID_G=$(stat -c "%u:%g" "$DIR")\n'
        '  chown -R "$UID_G" "$DIR/files"\n'
        '  find "$DIR/files" -type d -exec chmod 2770 {} +\n'
        '  find "$DIR/files" -type f -exec chmod 660 {} +\n'
        '  restorecon -R "$DIR/files" 2>/dev/null || true\n'
        'fi\n'
    )
    subprocess.run(["adb", "shell", "su"], input=script, text=True, check=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="只读同步电脑端魔然 Rime 配置与 M3 滑行热资产到手机")
    parser.add_argument("--package", type=str, default=DEFAULT_PACKAGE, help="目标应用包名（默认共存版 org.fcitx.fcitx5.android.moran）")
    parser.add_argument("--rime-src", type=pathlib.Path, default=DEFAULT_RIME_SRC)
    parser.add_argument("--model", type=pathlib.Path, default=ROOT_DIR / "models" / "v3" / "moran_v3_tiny_deploy_int8.onnx")
    parser.add_argument("--trie", type=pathlib.Path, default=ROOT_DIR / "m3" / "assets" / "moran_trie.bin")
    parser.add_argument("--rime-only", action="store_true")
    parser.add_argument("--assets-only", action="store_true")
    parser.add_argument("--custom-only", action="store_true", help="仅推送手机端独立 moran.custom.yaml")
    args = parser.parse_args()

    if args.custom_only:
        print("手机端 moran.custom.yaml 更新结果:", push_mobile_custom_yaml(args.package))
        return
    if not args.assets_only:
        print("Rime 同步结果:", sync_rime(args.rime_src, args.package))
    if not args.rime_only:
        print("M3 滑行热资产同步结果:", sync_swipe_assets(args.model, args.trie, args.package))
    fix_device_permissions(args.package)


if __name__ == "__main__":
    main()
