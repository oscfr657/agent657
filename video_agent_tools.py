import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import torch
from faster_whisper import WhisperModel
from spandrel import ImageModelDescriptor, ModelLoader

from utils import (
    OLLAMA_MODEL,
    REALESRGAN_MODEL_PATH,
    REALESRGAN_TILE_OVERLAP,
    REALESRGAN_TILE_SIZE,
    TORCH_DEVICE,
    VIDEO_FPS,
    WHISPER_COMPUTE_TYPE,
    WHISPER_DEVICE,
    WHISPER_LANGUAGE,
    WHISPER_TOOL_MODEL,
    WORK_DIR,
    resolve_in_workspace,
    unload_ollama_model,
)

DEFAULT_MODEL_PATH = REALESRGAN_MODEL_PATH


def _resolve_torch_device() -> torch.device:
    """Resolves TORCH_DEVICE from .env safely, falling back to CPU if GPU is unavailable."""
    requested = TORCH_DEVICE.lower()
    if requested in {"cuda", "rocm"}:
        if torch.cuda.is_available():
            return torch.device("cuda")
        print(f"Warning: TORCH_DEVICE={TORCH_DEVICE} requested, but GPU is unavailable. Falling back to CPU.")
    return torch.device("cpu")


def transcribe_audio_to_text(
    filename: str,
    language: str = WHISPER_LANGUAGE,
    whisper_model: str = WHISPER_TOOL_MODEL,
    save_txt: bool = True,
    llm_model_to_unload: str = OLLAMA_MODEL,
) -> str:
    """Transcribes speech in an audio or video file in the working directory to text (Speech-to-Text).
    Args:
        filename: Name of the audio or video file (e.g., .wav, .mp3, .m4a, .mp4) in the working directory.
        language: Language code, e.g., 'en' for English or 'sv' for Swedish.
        whisper_model: Model size ('tiny', 'base', 'small', 'medium'). Configured via .env.
        save_txt: If True, saves the transcription as a .txt file with the same name.
        llm_model_to_unload: Ollama model to stop before running to free up RAM/VRAM.
    """
    try:
        src_path = resolve_in_workspace(filename)
    except ValueError as exc:
        return f"Error: {exc}"
    if not src_path.is_file():
        return f"Error: File {filename} does not exist in {WORK_DIR}."
    allowed_ext = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".mp4", ".mkv", ".webm"}
    if src_path.suffix.lower() not in allowed_ext:
        return f"Error: File format {src_path.suffix} is not supported for transcription."
    unload_ollama_model(llm_model_to_unload)
    try:
        model = WhisperModel(
            whisper_model,
            device=WHISPER_DEVICE,
            compute_type=WHISPER_COMPUTE_TYPE,
        )
        segments, info = model.transcribe(
            str(src_path),
            language=language if language else None,
            vad_filter=True,
        )
        text_parts = [seg.text.strip() for seg in segments if seg.text.strip()]
        full_text = " ".join(text_parts)
    except Exception as exc:
        return f"Error transcribing {filename}: {exc}"
    if not full_text:
        return f"No speech found in {filename}."
    result_msg = f"Transcription complete ({info.language}, {info.duration:.1f}s):\n"
    if save_txt:
        out_txt = src_path.with_suffix(".txt")
        out_txt.write_text(full_text + "\n", encoding="utf-8")
        result_msg += f"Saved to: {out_txt.name}\n\n"
    preview = full_text[:2500]
    if len(full_text) > 2500:
        preview += "\n... [truncated in chat, full text is in the .txt file]"
    return result_msg + preview


def concat_clips_ffmpeg(
    filenames: list[str],
    output_filename: str = "concatenated.mp4",
    fps: int = VIDEO_FPS,
) -> str:
    """Concatenates multiple video clips in the working directory into one mp4 file using FFmpeg.
    Args:
        filenames: List of file names in the working directory in the order they should be played.
        output_filename: Name of the output file saved in the working directory.
        fps: Frame rate (fps) for the output video.
    """
    if len(filenames) < 2:
        return "Error: Specify at least two video files to concatenate."
    try:
        input_paths = [resolve_in_workspace(name) for name in filenames]
        out_path = resolve_in_workspace(output_filename)
    except ValueError as exc:
        return f"Error: {exc}"
    for p in input_paths:
        if not p.is_file():
            return f"Error: File is missing in {WORK_DIR}: {p.name}"
    tmp_dir = Path(tempfile.mkdtemp(prefix="agent_concat_", dir=WORK_DIR))
    norm_files: list[Path] = []
    try:
        for idx, src in enumerate(input_paths):
            dst = tmp_dir / f"norm_{idx:03d}.mp4"
            cmd = [
                "ffmpeg",
                "-y",
                "-i",
                str(src),
                "-r",
                str(fps),
                "-c:v",
                "libx264",
                "-crf",
                "18",
                "-preset",
                "fast",
                "-pix_fmt",
                "yuv420p",
                str(dst),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=300, check=False)
            if res.returncode != 0:
                return f"FFmpeg error while normalizing {src.name}: {res.stderr[-300:]}"
            norm_files.append(dst)
        list_file = tmp_dir / "list.txt"
        list_file.write_text(
            "".join(f"file '{p.resolve()}'\n" for p in norm_files),
            encoding="utf-8",
        )
        concat_cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(list_file),
            "-c",
            "copy",
            str(out_path),
        ]
        res = subprocess.run(concat_cmd, capture_output=True, text=True, timeout=120, check=False)
        if res.returncode != 0:
            return f"FFmpeg error during concatenation: {res.stderr[-300:]}"
        return f"Done: concatenated {len(input_paths)} files into {out_path.name}."
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _upscale_frame_tiles(
    model: ImageModelDescriptor,
    frame_rgb: np.ndarray,
    device: torch.device,
    tile_size: int = REALESRGAN_TILE_SIZE,
    overlap: int = REALESRGAN_TILE_OVERLAP,
) -> np.ndarray:
    h, w, _ = frame_rgb.shape
    scale = model.scale
    acc = np.zeros((h * scale, w * scale, 3), dtype=np.float32)
    weights = np.zeros((h * scale, w * scale, 3), dtype=np.float32)
    stride = max(1, tile_size - overlap)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    for y in range(0, h, stride):
        for x in range(0, w, stride):
            x1 = min(x + tile_size, w)
            y1 = min(y + tile_size, h)
            x0 = max(0, x1 - tile_size)
            y0 = max(0, y1 - tile_size)
            patch = frame_rgb[y0:y1, x0:x1]
            tensor = (
                torch.from_numpy(patch)
                .permute(2, 0, 1)
                .unsqueeze(0)
                .to(dtype=dtype, device=device)
                / 255.0
            )
            with torch.inference_mode():
                pred = model(tensor).squeeze(0).clamp(0.0, 1.0)
            pred_np = pred.permute(1, 2, 0).float().cpu().numpy() * 255.0
            acc[y0 * scale : y1 * scale, x0 * scale : x1 * scale] += pred_np
            weights[y0 * scale : y1 * scale, x0 * scale : x1 * scale] += 1.0
    return np.clip(acc / np.maximum(weights, 1e-6), 0, 255).astype(np.uint8)


def upscale_video_realesrgan_1080p(
    input_filename: str,
    output_filename: str = "upscaled_1080p.mp4",
    tile_size: int = REALESRGAN_TILE_SIZE,
    llm_model_to_unload: str = OLLAMA_MODEL,
) -> str:
    """Upscales a video in the working directory to 1920x1080 using RealESRGAN (via spandrel) and FFmpeg.
    Args:
        input_filename: Name of the source video in the working directory.
        output_filename: Name of the finished 1080p file in the working directory.
        tile_size: Size of tiles in pixels (configured via .env, e.g., 256 on Steam Deck, 512 on Steam Machine).
        llm_model_to_unload: Ollama model to stop before running to free up RAM/VRAM.
    """
    try:
        src_path = resolve_in_workspace(input_filename)
        out_path = resolve_in_workspace(output_filename)
    except ValueError as exc:
        return f"Error: {exc}"
    if not src_path.is_file():
        return f"Error: Could not find {src_path.name} in {WORK_DIR}."
    if not DEFAULT_MODEL_PATH.is_file():
        return f"Error: Could not find the RealESRGAN model at {DEFAULT_MODEL_PATH}."
    unload_ollama_model(llm_model_to_unload)
    device = _resolve_torch_device()
    tile_size = max(128, min(tile_size, 1024))
    if device.type == "cpu":
        torch.set_num_threads(max(1, (os.cpu_count() or 4) - 1))
    loader = ModelLoader(device)
    descriptor = loader.load_from_file(str(DEFAULT_MODEL_PATH))
    assert isinstance(descriptor, ImageModelDescriptor)
    descriptor.to(device).eval()
    if device.type == "cuda":
        descriptor.model.half()
    tmp_dir = Path(tempfile.mkdtemp(prefix="agent_upscale_", dir=WORK_DIR))
    raw_mp4 = tmp_dir / "raw_up.mp4"
    try:
        frames = list(iio.imiter(src_path))
        if not frames:
            return f"Error: No frames could be read from {src_path.name}."
        out_frames = []
        for frame in frames:
            if frame.ndim == 2:
                frame = np.stack([frame] * 3, axis=-1)
            elif frame.shape[2] == 4:
                frame = frame[:, :, :3]
            out_frames.append(
                _upscale_frame_tiles(descriptor, frame, device=device, tile_size=tile_size)
            )
        iio.imwrite(
            raw_mp4,
            np.stack(out_frames, axis=0),
            fps=VIDEO_FPS,
            codec="libx264",
            macro_block_size=16,
        )
        vf = (
            "scale=1920:1080:force_original_aspect_ratio=decrease:flags=lanczos,"
            "pad=1920:1080:(ow-iw)/2:(oh-ih)/2:black,format=yuv420p"
        )
        res = subprocess.run(
            ["ffmpeg", "-y", "-i", str(raw_mp4), "-vf", vf, "-c:v", "libx264", "-crf", "18", "-preset", "fast", str(out_path)],
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        if res.returncode != 0:
            return f"FFmpeg error during 1080p formatting: {res.stderr[-300:]}"
        return f"Done: upscaled {src_path.name} ({len(frames)} frames) to {out_path.name} at 1920x1080 ({device.type})."
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
