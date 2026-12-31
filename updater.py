"""GitHub Releases updates for the Windows portable build."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import uuid
from urllib.request import Request, urlopen
from zipfile import ZipFile

REPO = "NBOOK/scan-color-match"
RELEASES = f"https://github.com/{REPO}/releases"
APP = "ScanColorMatch"
GUI = APP + ".exe"
PARTS = (GUI, APP + "-cli.exe", "_internal")
VERSION_FILE = "release-version.txt"


def version(tag):
    if re.fullmatch(r"v\d+\.\d+\.\d+", tag):
        return tuple(map(int, tag[1:].split(".")))
    return None


def installed_tag():
    if sys.platform == "win32" and getattr(sys, "frozen", False):
        path = Path(sys.executable)
        if path.name.lower() == GUI.lower():
            try:
                tag = (path.parent / "_internal" / VERSION_FILE).read_text("utf-8").strip()
                if version(tag):
                    return tag
            except OSError:
                pass
    return None


def source_version():
    root = Path(__file__).resolve().parent
    if getattr(sys, "frozen", False) or not (root / ".git").exists():
        return "dev"
    try:
        return subprocess.check_output(
            ["git", "describe", "--tags", "--match", "v[0-9]*", "--always", "--dirty"],
            cwd=root, stderr=subprocess.DEVNULL, text=True, encoding="utf-8", timeout=1,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).strip()
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return "dev"


def latest_release():
    req = Request(f"https://api.github.com/repos/{REPO}/releases/latest",
                  headers={"Accept": "application/vnd.github+json", "User-Agent": APP})
    with urlopen(req, timeout=10) as response:
        release = json.load(response)
    if release.get("draft") or release.get("prerelease") or not version(release["tag_name"]):
        raise ValueError("Expected a stable vX.Y.Z release")
    return release


def stage_release(release, root, progress):
    """Download into a private folder on the installation volume. Never overlay live files."""
    tag = release["tag_name"]
    name = f"{APP}-{tag}-windows-x64.zip"
    asset = next((a for a in release["assets"] if a["name"] == name), None)
    if not version(tag) or not asset or not re.fullmatch(r"sha256:[0-9a-f]{64}", asset.get("digest") or ""):
        raise ValueError("Missing Windows package or SHA-256 digest")
    stage = root / (".scm-update-" + uuid.uuid4().hex)
    stage.mkdir()
    try:
        archive = stage / name
        digest = hashlib.sha256()
        url = f"{RELEASES}/download/{tag}/{name}"
        with urlopen(Request(url, headers={"User-Agent": APP}), timeout=30) as response, archive.open("xb") as out:
            while chunk := response.read(512 * 1024):
                digest.update(chunk)
                out.write(chunk)
                if out.tell() > asset["size"]:
                    raise ValueError("Unexpected download size")
                progress(out.tell(), asset["size"])
        if archive.stat().st_size != asset["size"] or "sha256:" + digest.hexdigest() != asset["digest"]:
            raise ValueError("SHA-256 verification failed")
        package = stage / APP
        with ZipFile(archive) as zipped:
            for item in zipped.infolist():
                parts = item.filename.replace("\\", "/").rstrip("/").split("/")
                if (parts[0] != APP or any(not p or p.endswith((".", " ")) or ":" in p for p in parts)
                        or (len(parts) > 1 and parts[1] not in PARTS)):
                    raise ValueError("Unexpected archive path")
                if item.is_dir():
                    continue
                target = stage.joinpath(*parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                with zipped.open(item) as src, target.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
                progress(asset["size"], asset["size"])
        archive.unlink()
        if (not all((package / exe).is_file() for exe in PARTS[:2]) or
                (package / "_internal" / VERSION_FILE).read_text("utf-8").strip() != tag):
            raise ValueError("Incomplete or mismatched Windows package")
        return stage
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise


def launch(folder, *args):
    # Each executable must load its own PyInstaller runtime, including after the restart.
    subprocess.Popen([str(folder / GUI), *args], cwd=folder,
                     env=dict(os.environ, PYINSTALLER_RESET_ENVIRONMENT="1"))


def wait_for_exit(pid):
    import _winapi
    try:
        handle = _winapi.OpenProcess(_winapi.SYNCHRONIZE, False, int(pid))
    except OSError as exc:
        if exc.winerror == 87:  # the process has already exited
            return
        raise
    try:
        if _winapi.WaitForSingleObject(handle, 120000) != _winapi.WAIT_OBJECT_0:
            raise TimeoutError("Scan Color Match is still running")
    finally:
        _winapi.CloseHandle(handle)


def install(stage):
    """Run from the staged copy after the previous GUI exits. Preserve all unrelated files."""
    root, package, backup = stage.parent, stage / APP, stage / "previous"
    if not re.fullmatch(r"\.scm-update-[0-9a-f]{32}", stage.name) or not (root / GUI).is_file():
        raise ValueError("Unexpected installation folder")
    backup.mkdir()
    moved = []
    try:
        for part in PARTS:
            (root / part).rename(backup / part)
            moved.append(part)
        for exe in PARTS[:2]:
            shutil.copy2(package / exe, root / exe)
        shutil.copytree(package / "_internal", root / "_internal")
        launch(root, "--finish-update", stage.name, str(os.getpid()))
    except Exception:
        for part in reversed(moved):
            if (root / part).exists():
                (root / part).rename(stage / part)
            (backup / part).rename(root / part)
        raise


def handle_restart(args):
    """Only the staged GUI runs in installer mode. The relaunched GUI cleans up after it."""
    if not installed_tag():
        return False
    here = Path(sys.executable).resolve().parent
    if len(args) == 2 and args[0] == "--apply-update" and here.name == APP:
        wait_for_exit(args[1])
        install(here.parent)
        return True
    if (len(args) == 3 and args[0] == "--finish-update"
            and re.fullmatch(r"\.scm-update-[0-9a-f]{32}", args[1])):
        stage = here / args[1]
        if stage.resolve().parent == here and (stage / "previous" / GUI).is_file():
            wait_for_exit(args[2])
            shutil.rmtree(stage, ignore_errors=True)
    return False
