#!/usr/bin/env python3
"""Environment and hardware readiness check for agent657."""

from __future__ import annotations

import os
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))


def check_mark(ok: bool) -> str:
    return "[OK]  " if ok else "[FAIL]"


def warn_mark() -> str:
    return "[WARN]"


def main() -> int:
    failures = 0

    print("=== agent657 Environment Doctor ===")
    print(f"Python: {sys.version.split()[0]} ({sys.executable})")
    print(f"Project dir: {PROJECT_DIR}")

    env_file = PROJECT_DIR / ".env"
    print(f"{check_mark(env_file.is_file())} .env present: {env_file}")
    if not env_file.is_file():
        print("       Tip: copy a preset (e.g., .env.example) to .env before running.")
        failures += 1

    try:
        import utils
    except Exception as exc:
        print(f"{check_mark(False)} Failed to import utils.py: {exc}")
        return 1

    print(f"Profile: {utils.HARDWARE_PROFILE}")
    print(f"Workspace (WORK_DIR): {utils.WORK_DIR}")
    print(f"Ollama model: {utils.OLLAMA_MODEL} (ctx={utils.OLLAMA_NUM_CTX})")
    print(f"Ollama URL: {utils.DEFAULT_OLLAMA_URL}")
    print(f"Whisper: model={utils.WHISPER_MODEL} / tool={utils.WHISPER_TOOL_MODEL} "
          f"device={utils.WHISPER_DEVICE} compute={utils.WHISPER_COMPUTE_TYPE}")
    print(f"Torch device config: {utils.TORCH_DEVICE} | RealESRGAN tile={utils.REALESRGAN_TILE_SIZE}")
    print(f"Wan 2.1 model ID: {utils.DEFAULT_WAN_MODEL_ID}")

    # External binaries
    for binary in ("ffmpeg", "ollama", "aplay"):
        path = shutil.which(binary)
        if binary == "aplay":
            if path:
                print(f"{check_mark(True)} {binary}: {path}")
            else:
                print(f"{warn_mark()} {binary}: not found (sounddevice fallback only)")
        else:
            ok = path is not None
            print(f"{check_mark(ok)} {binary}: {path or 'not found on PATH'}")
            if not ok:
                failures += 1

    # Python dependencies
    imports = [
        ("dotenv", "python-dotenv"),
        ("ollama", "ollama"),
        ("faster_whisper", "faster-whisper"),
        ("av", "av"),
        ("numpy", "numpy"),
        ("scipy", "scipy"),
        ("sounddevice", "sounddevice"),
        ("piper", "piper-tts"),
        ("torch", "torch"),
        ("diffusers", "diffusers"),
        ("imageio", "imageio"),
        ("spandrel", "spandrel"),
    ]
    missing_pkgs = []
    for mod, pkg in imports:
        try:
            __import__(mod)
        except Exception:
            missing_pkgs.append(pkg)
    if missing_pkgs:
        print(f"{check_mark(False)} Missing Python packages: {', '.join(missing_pkgs)}")
        failures += 1
    else:
        print(f"{check_mark(True)} Core Python packages importable")

    # PyAV version guard for faster-whisper
    try:
        import av

        major = int(str(av.__version__).split(".")[0])
        if major >= 19:
            print(f"{warn_mark()} av=={av.__version__} detected; faster-whisper may fail with metadata_errors (pin av<19)")
        else:
            print(f"{check_mark(True)} av=={av.__version__} compatible with faster-whisper")
    except Exception:
        pass

    # Local model files
    esrgan_ok = utils.REALESRGAN_MODEL_PATH.is_file()
    print(f"{check_mark(esrgan_ok)} RealESRGAN weights: {utils.REALESRGAN_MODEL_PATH}")
    if not esrgan_ok:
        failures += 1

    piper_ok = utils.DEFAULT_PIPER_VOICE.is_file()
    piper_json = Path(f"{utils.DEFAULT_PIPER_VOICE}.json")
    print(f"{check_mark(piper_ok)} Piper voice ONNX: {utils.DEFAULT_PIPER_VOICE}")
    if not piper_ok:
        failures += 1
    if piper_ok and not piper_json.is_file():
        print(f"{warn_mark()} Piper voice JSON missing: {piper_json}")

    # Torch & GPU check
    try:
        import torch

        cuda_avail = torch.cuda.is_available()
        requested = utils.TORCH_DEVICE.lower()
        if requested in {"cuda", "rocm"} and not cuda_avail:
            print(f"{warn_mark()} TORCH_DEVICE={utils.TORCH_DEVICE} requested, but torch.cuda.is_available() is False (will fall back to CPU)")
        elif cuda_avail:
            print(f"{check_mark(True)} PyTorch GPU available: {torch.cuda.get_device_name(0)}")
        else:
            print(f"{check_mark(True)} PyTorch running in CPU mode")
    except Exception as exc:
        print(f"{warn_mark()} Could not inspect PyTorch device: {exc}")

    # Ollama daemon check
    tags_url = utils.DEFAULT_OLLAMA_URL.split("/api/")[0].rstrip("/") + "/api/tags"
    try:
        with urllib.request.urlopen(tags_url, timeout=3) as resp:
            ok = resp.status == 200
            print(f"{check_mark(ok)} Ollama API reachable at {tags_url}")
            if not ok:
                failures += 1
    except (urllib.error.URLError, TimeoutError, ValueError) as exc:
        print(f"{check_mark(False)} Ollama API unreachable ({tags_url}): {exc}")
        failures += 1

    # Audio input device check (non-fatal warning in headless environments)
    try:
        import sounddevice as sd

        devices = sd.query_devices()
        inputs = [d["name"] for d in devices if d.get("max_input_channels", 0) > 0]
        if inputs:
            print(f"{check_mark(True)} Audio input devices ({len(inputs)}): {inputs[0]}")
        else:
            print(f"{warn_mark()} No audio input devices detected")
    except Exception as exc:
        print(f"{warn_mark()} Audio device check skipped: {exc}")

    # Workspace writability
    try:
        utils.WORK_DIR.mkdir(parents=True, exist_ok=True)
        probe = utils.WORK_DIR / ".agent657_write_test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        print(f"{check_mark(True)} Workspace writable: {utils.WORK_DIR}")
    except Exception as exc:
        print(f"{check_mark(False)} Workspace not writable ({utils.WORK_DIR}): {exc}")
        failures += 1

    # Disk space warning
    try:
        usage = shutil.disk_usage(utils.WORK_DIR if utils.WORK_DIR.exists() else PROJECT_DIR)
        free_gb = usage.free / (1024**3)
        mark = check_mark(free_gb >= 10) if free_gb >= 10 else warn_mark()
        print(f"{mark} Free disk space: {free_gb:.1f} GB")
    except Exception:
        pass

    # Optional env sanity note
    if os.getenv("OLLAMA_HOST"):
        print(f"{warn_mark()} OLLAMA_HOST is set in environment: {os.getenv('OLLAMA_HOST')}")

    print("=== Summary ===")
    if failures == 0:
        print("All required checks passed.")
        return 0
    print(f"{failures} required check(s) failed.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
