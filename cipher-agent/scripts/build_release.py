#!/usr/bin/env python3
"""Build standalone zero-environment portable packages for Windows and Linux.

The generated archives contain:
- Complete ``src/cipher_agent`` source code and pre-built Web frontend static assets
- Default budget presets (``configs/``) and runnable examples (``examples/``)
- Zero-environment launchers that auto-bootstrap standalone ``uv`` + Python 3.12,
  detect CPU/GPU hardware, and let users with an NVIDIA GPU choose GPU or CPU mode.

Usage:
    python scripts/build_release.py
    python scripts/build_release.py --out dist --version 0.1.0
"""

from __future__ import annotations

import argparse
import hashlib
import io
import stat
import tarfile
import tomllib
import zipfile
from collections.abc import Iterable
from pathlib import Path

EXCLUDED_DIR_NAMES: frozenset[str] = frozenset(
    {
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".git",
        ".venv",
        ".venv-host",
        ".venv-win",
        ".tools",
        "node_modules",
        "runs",
        "dist",
    }
)
EXCLUDED_SUFFIXES: frozenset[str] = frozenset({".pyc", ".pyo", ".pyd"})

QUICKSTART_WINDOWS = """Cipher Agent 一键使用指南（Windows 免环境版）
================================================

无需安装 Python / Conda / Node.js，3 步直接出结果（只需填一次模型 API）：

第 1 步：一键启动
  直接双击 `start-web.bat`
  - 首次运行会自动把环境装到当前目录（有 NVIDIA 显卡直接按回车默认用 GPU）
  - 完成后自动打开浏览器：http://127.0.0.1:8765
  - 国内下载慢可在终端运行：.\\start-web.bat -Mirror tuna

第 2 步：填一次模型 API（自动记住）
  在页面「模型与推理配置」填入：接口地址（Base URL）、API Key、模型名，
  点「测试接口连接」通过即可。

第 3 步：拖入文件，点启动
  把论文 .pdf 或算法代码 .py/.c 拖进上传框，其余参数全部保持默认，
  直接点「启动自动化分析」即可等待出图。

首次快速试跑可直接上传目录内自带的：
  examples\\speck64\\speck64_128.py（可选同时上传 speck64_kat.json）

其他常用操作（按需）：
  - 切换 GPU / CPU 模式：双击 `switch-gpu-cpu.bat`
  - 停止后台服务：.\\start-web.ps1 -Stop
  - 详细进阶说明见同目录 README.md
"""

QUICKSTART_LINUX = """Cipher Agent 一键使用指南（Linux 免环境版）
================================================

无需安装 Python / Conda / Node.js，3 步直接出结果（只需填一次模型 API）：

第 1 步：一键启动
  ./start-web.sh --open
  - 国内下载慢请用镜像加速：./start-web.sh --mirror tuna --open
  - 首次运行会自动把环境装到当前目录（有 NVIDIA 显卡直接按回车默认用 GPU）
  - 启动后打开浏览器：http://127.0.0.1:8765

第 2 步：填一次模型 API（自动记住）
  在页面「模型与推理配置」填入：接口地址（Base URL）、API Key、模型名，
  点「测试接口连接」通过即可。

第 3 步：拖入文件，点启动
  把论文 .pdf 或算法代码 .py/.c 拖进上传框，其余参数全部保持默认，
  直接点「启动自动化分析」即可等待出图。

首次快速试跑可直接上传目录内自带的：
  examples/speck64/speck64_128.py（可选同时上传 speck64_kat.json）

其他常用操作（按需）：
  - 切换 GPU / CPU 模式：./start-web.sh --switch-device
  - 后台运行 / 停止：./start-web.sh --bg --open  |  ./start-web.sh --stop
  - 详细进阶说明见同目录 README.md
"""


def _read_version(project_root: Path) -> str:
    pyproject = project_root / "pyproject.toml"
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    version = data.get("project", {}).get("version", "0.1.0")
    return str(version)


def _iter_tree_files(base_dir: Path, rel_root: str) -> Iterable[tuple[Path, str]]:
    if not base_dir.exists():
        raise FileNotFoundError(f"required release directory missing: {base_dir}")
    for path in sorted(base_dir.rglob("*")):
        rel_path = path.relative_to(base_dir)
        if any(part in EXCLUDED_DIR_NAMES for part in rel_path.parts):
            continue
        if path.is_symlink() or not path.is_file():
            continue
        if path.suffix.lower() in EXCLUDED_SUFFIXES:
            continue
        rel_posix = f"{rel_root}/{rel_path.as_posix()}"
        yield path, rel_posix


def _collect_common_files(project_root: Path) -> list[tuple[Path, str]]:
    static_index = project_root / "src" / "cipher_agent" / "web" / "static" / "index.html"
    if not static_index.is_file():
        raise FileNotFoundError(
            f"pre-built frontend bundle missing ({static_index}); run frontend build first"
        )
    pi_entry = project_root / "pi-extractor" / "dist" / "index.js"
    if not pi_entry.is_file():
        raise FileNotFoundError(
            f"pre-built pi-extractor worker missing ({pi_entry}); "
            "run npm run build in pi-extractor/ first"
        )

    files: list[tuple[Path, str]] = []
    for single in (
        "pyproject.toml",
        "README.md",
        "pi-extractor/package.json",
        "pi-extractor/package-lock.json",
    ):
        src = project_root / single
        if not src.is_file():
            raise FileNotFoundError(f"required file missing: {src}")
        files.append((src, single))

    for dirname in ("configs", "examples", "src/cipher_agent", "pi-extractor/dist"):
        files.extend(_iter_tree_files(project_root / dirname, dirname))
    return files


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(65536):
            digest.update(chunk)
    return digest.hexdigest()


def build_windows_zip(
    project_root: Path, out_dir: Path, *, version: str
) -> Path:
    archive_path = out_dir / f"cipher-agent-v{version}-windows-portable.zip"
    root_prefix = "cipher-agent-windows"
    common = _collect_common_files(project_root)

    win_scripts = ("start-web.bat", "start-web.ps1", "switch-gpu-cpu.bat")
    for name in win_scripts:
        if not (project_root / name).is_file():
            raise FileNotFoundError(f"required Windows launcher missing: {name}")

    with zipfile.ZipFile(
        archive_path, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
    ) as zf:
        for name in win_scripts:
            zf.write(project_root / name, arcname=f"{root_prefix}/{name}")

        quickstart_bytes = b"\xef\xbb\xbf" + QUICKSTART_WINDOWS.replace(
            "\r\n", "\n"
        ).replace("\n", "\r\n").encode("utf-8")
        zf.writestr(f"{root_prefix}/QUICKSTART-WINDOWS.txt", quickstart_bytes)

        for src_path, rel_posix in common:
            zf.write(src_path, arcname=f"{root_prefix}/{rel_posix}")

    return archive_path


def build_linux_tar_gz(
    project_root: Path, out_dir: Path, *, version: str
) -> Path:
    archive_path = out_dir / f"cipher-agent-v{version}-linux-portable.tar.gz"
    root_prefix = "cipher-agent-linux"
    common = _collect_common_files(project_root)

    sh_path = project_root / "start-web.sh"
    if not sh_path.is_file():
        raise FileNotFoundError(f"required Linux launcher missing: {sh_path}")

    with tarfile.open(archive_path, mode="w:gz", compresslevel=9) as tf:
        sh_info = tf.gettarinfo(str(sh_path), arcname=f"{root_prefix}/start-web.sh")
        sh_info.mode = 0o755
        with sh_path.open("rb") as handle:
            tf.addfile(sh_info, handle)

        quickstart_bytes = QUICKSTART_LINUX.replace("\r\n", "\n").encode("utf-8")
        qs_info = tarfile.TarInfo(name=f"{root_prefix}/QUICKSTART-LINUX.txt")
        qs_info.size = len(quickstart_bytes)
        qs_info.mode = 0o644
        tf.addfile(qs_info, io.BytesIO(quickstart_bytes))

        for src_path, rel_posix in common:
            info = tf.gettarinfo(str(src_path), arcname=f"{root_prefix}/{rel_posix}")
            mode = stat.S_IMODE(src_path.stat().st_mode)
            info.mode = 0o755 if (mode & 0o111) else 0o644
            with src_path.open("rb") as handle:
                tf.addfile(info, handle)

    return archive_path


def build_releases(
    project_root: Path, out_dir: Path, *, version: str | None = None
) -> dict[str, Path]:
    resolved_root = project_root.resolve()
    resolved_out = out_dir.resolve()
    resolved_out.mkdir(parents=True, exist_ok=True)
    ver = version or _read_version(resolved_root)

    win_zip = build_windows_zip(resolved_root, resolved_out, version=ver)
    linux_tar = build_linux_tar_gz(resolved_root, resolved_out, version=ver)

    checksums_path = resolved_out / "SHA256SUMS.txt"
    lines = [
        f"{_sha256_file(win_zip)}  {win_zip.name}",
        f"{_sha256_file(linux_tar)}  {linux_tar.name}",
    ]
    checksums_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "windows_zip": win_zip,
        "linux_tar_gz": linux_tar,
        "checksums": checksums_path,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build standalone Windows (.zip) and Linux (.tar.gz) portable packages"
    )
    parser.add_argument(
        "--out",
        default="dist",
        help="Output directory relative to cipher-agent/ (default: dist)",
    )
    parser.add_argument(
        "--version",
        default=None,
        help="Override release version (default: read from pyproject.toml)",
    )
    args = parser.parse_args(argv)
    project_root = Path(__file__).resolve().parent.parent
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = project_root / out_dir

    artifacts = build_releases(project_root, out_dir, version=args.version)
    for label, path in artifacts.items():
        size_kb = path.stat().st_size / 1024.0
        print(f"{label}: {path} ({size_kb:.1f} KiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
