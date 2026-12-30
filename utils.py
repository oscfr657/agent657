import json
import os
import subprocess
from pathlib import Path

from dotenv import load_dotenv

# Load .env from the project directory (if present) without overriding already-set env vars
_ENV_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=_ENV_PATH, override=False)


def _get_bool(key: str, default: bool) -> bool:
    val = os.getenv(key)
    if val is None or val.strip() == "":
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _get_int(key: str, default: int) -> int:
    val = os.getenv(key)
    if val is None or val.strip() == "":
        return default
    try:
        return int(val.strip())
    except ValueError:
        return default


def _get_float(key: str, default: float) -> float:
    val = os.getenv(key)
    if val is None or val.strip() == "":
        return default
    try:
        return float(val.strip())
    except ValueError:
        return default


# --- Hardware Profile & Paths ---
HARDWARE_PROFILE = os.getenv("HARDWARE_PROFILE", "steam_deck").strip()

_raw_work_dir = os.getenv("WORK_DIR", "").strip()
WORK_DIR = Path(_raw_work_dir).expanduser().resolve() if _raw_work_dir else Path(__file__).resolve().parent.parent

_PROJECT_DIR = Path(__file__).resolve().parent
_raw_esrgan = os.getenv("REALESRGAN_MODEL_PATH", "models/RealESRGAN_x2plus.pth").strip()
REALESRGAN_MODEL_PATH = (
    Path(_raw_esrgan).expanduser() if Path(_raw_esrgan).is_absolute() else _PROJECT_DIR / _raw_esrgan
)

_raw_piper_dir = os.getenv("PIPER_MODELS_DIR", "models/piper").strip()
PIPER_DIR = (
    Path(_raw_piper_dir).expanduser()
    if Path(_raw_piper_dir).is_absolute()
    else Path(__file__).resolve().parent / _raw_piper_dir
)
DEFAULT_PIPER_VOICE = PIPER_DIR / os.getenv("DEFAULT_PIPER_VOICE", "en_US-lessac-medium.onnx").strip()

# --- LLM (Ollama) ---
DEFAULT_OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate").strip()
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b").strip()
OLLAMA_NUM_CTX = _get_int("OLLAMA_NUM_CTX", 4096)
AGENT_MAX_STEPS = _get_int("AGENT_MAX_STEPS", 5)
AGENT_MAX_HISTORY = _get_int("AGENT_MAX_HISTORY", 16)
UNLOAD_OLLAMA_BEFORE_HEAVY_TASKS = _get_bool("UNLOAD_OLLAMA_BEFORE_HEAVY_TASKS", True)

# --- Speech-to-Text (faster-whisper) ---
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base").strip()
WHISPER_TOOL_MODEL = os.getenv("WHISPER_TOOL_MODEL", "small").strip()
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cpu").strip()
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8").strip()
WHISPER_LANGUAGE = os.getenv("WHISPER_LANGUAGE", "en").strip()

# --- Voice Loop / Audio ---
SAMPLE_RATE = _get_int("SAMPLE_RATE", 16000)
SILENCE_THRESHOLD = _get_int("SILENCE_THRESHOLD", 350)
SILENCE_DURATION = _get_float("SILENCE_DURATION", 1.5)
MAX_RECORD_SECONDS = _get_float("MAX_RECORD_SECONDS", 30.0)
TTS_MAX_CHARS = _get_int("TTS_MAX_CHARS", 500)

# --- Video Generation ---
DEFAULT_WAN_MODEL_ID = os.getenv("WAN_MODEL_ID", "Wan-AI/Wan2.1-T2V-1.3B-Diffusers").strip()
DEFAULT_WAN_I2V_MODEL_ID = os.getenv(
    "WAN_I2V_MODEL_ID", "Wan-AI/Wan2.1-I2V-14B-480P-Diffusers"
)

# --- Video Upscaling & FFmpeg ---
TORCH_DEVICE = os.getenv("TORCH_DEVICE", "cpu").strip()
REALESRGAN_TILE_SIZE = _get_int("REALESRGAN_TILE_SIZE", 256)
REALESRGAN_TILE_OVERLAP = _get_int("REALESRGAN_TILE_OVERLAP", 16)
VIDEO_FPS = _get_int("VIDEO_FPS", 16)


def list_workspace_files() -> str:
    """Lists file names in the working directory."""
    if not WORK_DIR.exists():
        return "The folder does not exist."
    files = sorted(p.name for p in WORK_DIR.iterdir() if p.is_file())
    return ", ".join(files) if files else "No files found."


def read_text_file(filename: str) -> str:
    """Reads the contents of a text file in the working directory (max 2000 characters)."""
    target = (WORK_DIR / filename).resolve()
    if WORK_DIR.resolve() not in target.parents or not target.is_file():
        return "Disallowed or missing file."
    content = target.read_text(encoding="utf-8", errors="replace")
    return content[:2000]


def read_json_file(filename: str = "transition_prompts.json", max_chars: int = 3000) -> str:
    """Reads and returns the contents of a JSON file (e.g., transition_prompts.json) in the working directory.
    Args:
        filename: The name of the JSON file in the working directory.
        max_chars: Maximum number of characters returned to save context memory.
    """
    try:
        target = resolve_in_workspace(filename)
    except ValueError as exc:
        return f"Error: {exc}"
    if not target.is_file():
        return f"Error: File {filename} does not exist in {WORK_DIR}."
    if target.suffix.lower() != ".json":
        return f"Error: {filename} is not a .json file."
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        formatted = json.dumps(data, indent=2, ensure_ascii=False)
    except json.JSONDecodeError as exc:
        return f"Error: Invalid JSON syntax in {filename} (line {exc.lineno}, column {exc.colno}): {exc.msg}"
    except Exception as exc:
        return f"Error reading {filename}: {exc}"
    if len(formatted) > max_chars:
        return formatted[:max_chars] + "\n... [truncated to save context memory]"
    return formatted


def list_media_and_json_files(file_type: str = "all") -> str:
    """Lists existing mp4 and json files in the working directory.
    Args:
        file_type: Choose 'all' (both mp4 and json), 'mp4', or 'json'.
    """
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    allowed_map = {
        "all": {".mp4", ".json"},
        "mp4": {".mp4"},
        "json": {".json"},
    }
    extensions = allowed_map.get(file_type.lower().strip(), {".mp4", ".json"})
    matches = sorted(
        p for p in WORK_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in extensions
    )
    if not matches:
        return f"No matching files ({', '.join(sorted(extensions))}) found in {WORK_DIR}."
    lines = []
    for p in matches:
        size_mb = p.stat().st_size / (1024 * 1024)
        lines.append(f"- {p.name} ({size_mb:.2f} MB)")
    return "Existing files:\n" + "\n".join(lines)


def resolve_in_workspace(rel_or_name: str) -> Path:
    """Ensures the file is located inside WORK_DIR to avoid invalid paths."""
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    candidate = (WORK_DIR / rel_or_name).resolve()
    if WORK_DIR.resolve() not in candidate.parents and candidate != WORK_DIR.resolve():
        raise ValueError(f"Path must be inside {WORK_DIR}: {rel_or_name}")
    return candidate


def unload_ollama_model(model: str | None = None) -> None:
    """Frees RAM/VRAM by unloading the LLM model from Ollama before heavy image/video processing."""
    if not UNLOAD_OLLAMA_BEFORE_HEAVY_TASKS:
        return
    target_model = model or OLLAMA_MODEL
    subprocess.run(["ollama", "stop", target_model], check=False, timeout=30)