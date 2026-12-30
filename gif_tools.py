"""Animated GIF creation tools for agent657."""

from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path

from utils import WORK_DIR
from video_create_tools import generate_video_with_wan_from_image

SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif"}
SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi"}
MAX_FRAMES = 300
MIN_DURATION_MS = 20
MAX_DURATION_MS = 10000


def _resolve_workspace_path(path_str: str, must_exist: bool = False) -> Path:
    """Resolves a path strictly inside WORK_DIR."""
    cleaned = (path_str or "").strip()
    if not cleaned:
        raise ValueError("Please provide a non-empty file path.")
    raw = Path(cleaned)
    resolved = raw.resolve() if raw.is_absolute() else (WORK_DIR / raw).resolve()

    work_resolved = WORK_DIR.resolve()
    if resolved != work_resolved and work_resolved not in resolved.parents:
        raise ValueError(f"Path '{path_str}' escapes WORK_DIR ({WORK_DIR}).")
    if must_exist and not resolved.exists():
        raise FileNotFoundError(f"File not found in workspace: {resolved}")
    return resolved


def _normalize_output_gif(output_path: str) -> Path:
    target = _resolve_workspace_path(output_path, must_exist=False)
    if target.suffix.lower() != ".gif":
        target = target.with_suffix(".gif")
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def _create_gif_with_pillow(
    frame_paths: list[Path],
    output_file: Path,
    duration_ms: int,
    max_width: int,
    loop: int,
) -> tuple[int, int]:
    from PIL import Image, ImageOps

    frames: list[Image.Image] = []
    target_size: tuple[int, int] | None = None

    for fp in frame_paths:
        with Image.open(fp) as img:
            img = ImageOps.exif_transpose(img).convert("RGBA")
            if target_size is None:
                w, h = img.size
                if max_width > 0 and w > max_width:
                    scale = max_width / float(w)
                    target_size = (max_width, max(1, int(round(h * scale))))
                else:
                    target_size = (w, h)
            if img.size != target_size:
                img = img.resize(target_size, Image.Resampling.LANCZOS)

            bg = Image.new("RGBA", target_size, (255, 255, 255, 255))
            composited = Image.alpha_composite(bg, img).convert("RGB")
            frames.append(composited)

    if not frames:
        raise ValueError("No valid image frames could be loaded.")

    quantized = [f.quantize(colors=256, method=Image.Quantize.MEDIANCUT) for f in frames]
    quantized[0].save(
        output_file,
        format="GIF",
        save_all=True,
        append_images=quantized[1:],
        duration=duration_ms,
        loop=loop,
        optimize=True,
        disposal=2,
    )
    return target_size[0], target_size[1]


def _create_gif_with_ffmpeg(
    frame_paths: list[Path],
    output_file: Path,
    duration_ms: int,
    max_width: int,
    loop: int,
) -> None:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg is not installed or not on PATH.")

    concat_file = output_file.parent / f".{output_file.stem}_frames.txt"
    duration_sec = duration_ms / 1000.0
    try:
        lines = []
        for fp in frame_paths:
            escaped = str(fp).replace("'", "'\''")
            lines.append(f"file '{escaped}'")
            lines.append(f"duration {duration_sec:.4f}")
        last_escaped = str(frame_paths[-1]).replace("'", "'\''")
        lines.append(f"file '{last_escaped}'")
        concat_file.write_text("".join(lines) + "", encoding="utf-8")

        scale_filter = f"scale='min({max_width},iw)':-1:flags=lanczos," if max_width > 0 else ""
        vf = f"{scale_filter}split[s0][s1];[s0]palettegen=max_colors=256[p];[s1][p]paletteuse=dither=bayer"

        cmd = [
            ffmpeg_bin,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_file),
            "-vf",
            vf,
            "-loop",
            str(loop),
            str(output_file),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(err or f"ffmpeg exited with code {proc.returncode}")
    finally:
        if concat_file.exists():
            concat_file.unlink(missing_ok=True)


def _convert_video_to_gif_ffmpeg(
    video_path: Path,
    output_file: Path,
    fps: int = 12,
    max_width: int = 512,
    loop: int = 0,
) -> None:
    """Converts a video file to an optimized animated GIF using ffmpeg palettegen/paletteuse."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg is not installed or not on PATH.")

    safe_fps = max(1, min(int(fps), 30))
    scale_filter = f",scale='min({max_width},iw)':-1:flags=lanczos" if max_width > 0 else ""
    vf = (
        f"fps={safe_fps}{scale_filter},split[s0][s1];"
        f"[s0]palettegen=max_colors=256[p];"
        f"[s1][p]paletteuse=dither=bayer"
    )

    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(video_path),
        "-vf",
        vf,
        "-loop",
        str(max(0, int(loop))),
        str(output_file),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(err or f"ffmpeg exited with code {proc.returncode}")


def _extract_video_path_from_result(result: object, fallback_path: Path) -> Path | None:
    """Extracts an existing video file path from generate_video_with_wan output."""
    if fallback_path.is_file():
        return fallback_path
    text = str(result or "")
    for token in text.replace("'", " ").replace('"', " ").split():
        cleaned = token.strip(".,:;()[]")
        candidate = Path(cleaned)
        if candidate.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS:
            if candidate.is_file():
                return candidate
            ws_candidate = (WORK_DIR / candidate).resolve()
            if ws_candidate.is_file():
                return ws_candidate
    return None


def _create_motion_gif_pillow(
    src_path: Path,
    out_file: Path,
    desc: str,
    frames: int,
    duration_ms: int,
    max_width: int,
    loop: int,
) -> tuple[int, int, int, str]:
    """Deterministic Pillow fallback for simple camera motions (zoom/pan/pulse/sway)."""
    from PIL import Image, ImageOps

    frame_count = max(2, min(int(frames), 60))
    safe_duration = max(MIN_DURATION_MS, min(int(duration_ms), MAX_DURATION_MS))
    safe_width = max(64, int(max_width))
    safe_loop = max(0, int(loop))

    lower = desc.lower()
    if any(k in lower for k in ("zoom out", "pull back", "shrink")):
        motion = "zoom_out"
    elif any(k in lower for k in ("zoom in", "push in", "ken burns", "closer")):
        motion = "zoom_in"
    elif any(k in lower for k in ("pan left", "scroll left", "slide left")):
        motion = "pan_left"
    elif any(k in lower for k in ("pan right", "scroll right", "slide right")):
        motion = "pan_right"
    elif any(k in lower for k in ("bounce", "pulse", "breathe", "beat")):
        motion = "pulse"
    else:
        motion = "sway"

    with Image.open(src_path) as raw:
        base = ImageOps.exif_transpose(raw).convert("RGBA")

    w, h = base.size
    if safe_width > 0 and w > safe_width:
        scale = safe_width / float(w)
        out_size = (safe_width, max(1, int(round(h * scale))))
        base = base.resize(out_size, Image.Resampling.LANCZOS)
    else:
        out_size = (w, h)

    ow, oh = out_size
    quantized_frames = []

    for i in range(frame_count):
        t = i / float(frame_count - 1) if frame_count > 1 else 0.0
        ping = 0.5 - 0.5 * (1.0 if i == 0 else math.cos(2.0 * math.pi * i / frame_count))

        if motion == "zoom_in":
            zoom = 1.0 + 0.15 * t
        elif motion == "zoom_out":
            zoom = 1.15 - 0.15 * t
        elif motion == "pulse":
            zoom = 1.0 + 0.08 * ping
        else:
            zoom = 1.08

        cw = max(1, int(round(ow / zoom)))
        ch = max(1, int(round(oh / zoom)))
        max_dx = max(0, ow - cw)
        max_dy = max(0, oh - ch)

        if motion == "pan_left":
            left = int(round(max_dx * (1.0 - t)))
            top = max_dy // 2
        elif motion == "pan_right":
            left = int(round(max_dx * t))
            top = max_dy // 2
        elif motion == "sway":
            left = int(round(max_dx * ping))
            top = max_dy // 2
        else:
            left = max_dx // 2
            top = max_dy // 2

        crop = base.crop((left, top, left + cw, top + ch)).resize((ow, oh), Image.Resampling.LANCZOS)
        bg = Image.new("RGBA", (ow, oh), (255, 255, 255, 255))
        composited = Image.alpha_composite(bg, crop).convert("RGB")
        quantized_frames.append(composited.quantize(colors=256, method=Image.Quantize.MEDIANCUT))

    quantized_frames[0].save(
        out_file,
        format="GIF",
        save_all=True,
        append_images=quantized_frames[1:],
        duration=safe_duration,
        loop=safe_loop,
        optimize=True,
        disposal=2,
    )
    return ow, oh, frame_count, motion


def create_gif_from_images(
    image_paths: list[str],
    output_path: str = "output.gif",
    duration_ms: int = 200,
    max_width: int = 640,
    loop: int = 0,
    backend: str = "auto",
) -> str:
    """Create an animated GIF from local workspace images using Pillow or ffmpeg.

    Args:
        image_paths: Ordered list of image file paths inside WORK_DIR.
        output_path: Output .gif filename or relative path inside WORK_DIR.
        duration_ms: Frame duration in milliseconds (20-10000, default 200).
        max_width: Maximum output width in pixels; aspect ratio is preserved (default 640).
        loop: Number of loops (0 means infinite loop).
        backend: 'auto' (prefers Pillow, falls back to ffmpeg), 'pillow', or 'ffmpeg'.
    """
    if not image_paths or not isinstance(image_paths, list):
        return "Error: Provide a non-empty list of image paths inside WORK_DIR."
    if len(image_paths) > MAX_FRAMES:
        return f"Error: Too many frames ({len(image_paths)}). Maximum is {MAX_FRAMES}."

    try:
        resolved_frames: list[Path] = []
        for raw_path in image_paths:
            fp = _resolve_workspace_path(str(raw_path), must_exist=True)
            if fp.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
                return f"Error: Unsupported image format '{fp.suffix}' for '{raw_path}'."
            resolved_frames.append(fp)

        out_file = _normalize_output_gif(output_path)
    except Exception as exc:
        return f"Error: {exc}"

    safe_duration = max(MIN_DURATION_MS, min(int(duration_ms), MAX_DURATION_MS))
    safe_width = max(0, int(max_width))
    safe_loop = max(0, int(loop))
    chosen = (backend or "auto").strip().lower()

    if chosen not in {"auto", "pillow", "ffmpeg"}:
        return f"Error: Unsupported backend '{backend}'. Use 'auto', 'pillow', or 'ffmpeg'."

    used_backend = chosen
    size_note = ""

    try:
        if chosen == "pillow":
            w, h = _create_gif_with_pillow(resolved_frames, out_file, safe_duration, safe_width, safe_loop)
            size_note = f"{w}x{h}px, "
        elif chosen == "ffmpeg":
            _create_gif_with_ffmpeg(resolved_frames, out_file, safe_duration, safe_width, safe_loop)
        else:
            try:
                w, h = _create_gif_with_pillow(resolved_frames, out_file, safe_duration, safe_width, safe_loop)
                used_backend = "pillow"
                size_note = f"{w}x{h}px, "
            except ImportError:
                _create_gif_with_ffmpeg(resolved_frames, out_file, safe_duration, safe_width, safe_loop)
                used_backend = "ffmpeg"
    except Exception as exc:
        return f"Error creating GIF ({used_backend}): {exc}"

    size_kb = out_file.stat().st_size / 1024.0
    rel_out = out_file.relative_to(WORK_DIR.resolve())
    return (
        f"Created GIF: {rel_out} ({size_note}{len(resolved_frames)} frames, "
        f"{safe_duration}ms/frame, {size_kb:.1f} KB, backend={used_backend})"
    )


def create_gif_from_image_description(
    image_path: str,
    description: str,
    output_path: str = "animated.gif",
    fps: int = 12,
    max_width: int = 512,
    loop: int = 0,
    backend: str = "auto",
) -> str:
    """Create an animated GIF from a single workspace image and prompt description.

    Uses generate_video_with_wan (just like video generation) to animate the image,
    then converts the resulting video to an optimized GIF with ffmpeg. Falls back
    to deterministic Pillow camera motion if backend='pillow' or if Wan fails in 'auto' mode.

    Args:
        image_path: Input image file path inside WORK_DIR.
        description: Animation prompt describing the desired motion or scene.
        output_path: Output .gif filename or relative path inside WORK_DIR.
        fps: Target frames per second for GIF conversion (1-30, default 12).
        max_width: Maximum output width in pixels; aspect ratio is preserved (default 512).
        loop: Number of loops (0 means infinite loop).
        backend: 'auto' (Wan + ffmpeg, falls back to Pillow), 'wan', or 'pillow'.
    """
    desc = (description or "").strip()
    if not desc:
        return "Error: Please provide an animation description for the GIF."

    try:
        src_path = _resolve_workspace_path(image_path, must_exist=True)
        if src_path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            return f"Error: Unsupported image format '{src_path.suffix}' for '{image_path}'."
        out_file = _normalize_output_gif(output_path)
    except Exception as exc:
        return f"Error: {exc}"

    chosen = (backend or "auto").strip().lower()
    if chosen not in {"auto", "wan", "pillow"}:
        return f"Error: Unsupported backend '{backend}'. Use 'auto', 'wan', or 'pillow'."

    safe_fps = max(1, min(int(fps), 30))
    safe_width = max(64, int(max_width))
    safe_loop = max(0, int(loop))
    temp_video = out_file.parent / f".{out_file.stem}_wan_tmp.mp4"

    # Attempt Wan image-to-video + ffmpeg GIF conversion first when backend is 'wan' or 'auto'
    if chosen in {"auto", "wan"}:
        try:
            wan_result = generate_video_with_wan_from_image(
                prompt=desc,
                image_path=str(src_path),
                output_path=str(temp_video),
            )
            video_file = _extract_video_path_from_result(wan_result, temp_video)
            if video_file is None:
                raise RuntimeError(f"generate_video_with_wan_from_image did not produce a video file: {wan_result}")

            _convert_video_to_gif_ffmpeg(
                video_path=video_file,
                output_file=out_file,
                fps=safe_fps,
                max_width=safe_width,
                loop=safe_loop,
            )

            size_kb = out_file.stat().st_size / 1024.0
            rel_out = out_file.relative_to(WORK_DIR.resolve())
            return (
                f"Created GIF: {rel_out} (max_width={safe_width}px, fps={safe_fps}, "
                f"{size_kb:.1f} KB, backend=wan+ffmpeg)"
            )
        except Exception as exc:
            if chosen == "wan":
                return f"Error creating GIF with Wan: {exc}"
        finally:
            if temp_video.exists():
                temp_video.unlink(missing_ok=True)

    # Deterministic Pillow fallback
    try:
        duration_ms = max(MIN_DURATION_MS, min(int(round(1000.0 / safe_fps)), MAX_DURATION_MS))
        ow, oh, frame_count, motion = _create_motion_gif_pillow(
            src_path=src_path,
            out_file=out_file,
            desc=desc,
            frames=12,
            duration_ms=duration_ms,
            max_width=safe_width,
            loop=safe_loop,
        )
    except Exception as exc:
        return f"Error creating GIF from image and description: {exc}"

    size_kb = out_file.stat().st_size / 1024.0
    rel_out = out_file.relative_to(WORK_DIR.resolve())
    return (
        f"Created GIF: {rel_out} ({ow}x{oh}px, {frame_count} frames, "
        f"{duration_ms}ms/frame, motion={motion}, {size_kb:.1f} KB, backend=pillow)"
    )


def _concat_gifs_with_pillow(
    gif_paths: list[Path],
    output_file: Path,
    max_width: int,
    loop: int,
    default_duration_ms: int = 100,
) -> tuple[int, int, int]:
    """Concatenates multiple GIFs into one using Pillow while preserving per-frame durations."""
    from PIL import Image, ImageSequence

    all_frames: list[Image.Image] = []
    all_durations: list[int] = []
    target_size: tuple[int, int] | None = None

    for gp in gif_paths:
        with Image.open(gp) as img:
            for frame in ImageSequence.Iterator(img):
                rgba = frame.convert("RGBA")
                if target_size is None:
                    w, h = rgba.size
                    if max_width > 0 and w > max_width:
                        scale = max_width / float(w)
                        target_size = (max_width, max(1, int(round(h * scale))))
                    else:
                        target_size = (w, h)
                if rgba.size != target_size:
                    rgba = rgba.resize(target_size, Image.Resampling.LANCZOS)

                bg = Image.new("RGBA", target_size, (255, 255, 255, 255))
                composited = Image.alpha_composite(bg, rgba).convert("RGB")
                all_frames.append(composited)

                frame_dur = int(frame.info.get("duration", img.info.get("duration", default_duration_ms)) or default_duration_ms)
                all_durations.append(max(MIN_DURATION_MS, min(frame_dur, MAX_DURATION_MS)))

    if not all_frames:
        raise ValueError("No frames could be extracted from the provided GIF files.")

    quantized = [f.quantize(colors=256, method=Image.Quantize.MEDIANCUT) for f in all_frames]
    quantized[0].save(
        output_file,
        format="GIF",
        save_all=True,
        append_images=quantized[1:],
        duration=all_durations,
        loop=loop,
        optimize=True,
        disposal=2,
    )
    return target_size[0], target_size[1], len(quantized)


def _concat_gifs_with_ffmpeg(
    gif_paths: list[Path],
    output_file: Path,
    max_width: int,
    loop: int,
) -> None:
    """Concatenates multiple GIFs into one using ffmpeg concat demuxer + palettegen/paletteuse."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg is not installed or not on PATH.")

    concat_file = output_file.parent / f".{output_file.stem}_gifs.txt"
    try:
        lines = []
        for gp in gif_paths:
            escaped = str(gp).replace("'", "'\''")
            lines.append(f"file '{escaped}'")
        concat_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

        scale_filter = f"scale='min({max_width},iw)':-1:flags=lanczos," if max_width > 0 else ""
        vf = f"{scale_filter}split[s0][s1];[s0]palettegen=max_colors=256[p];[s1][p]paletteuse=dither=bayer"

        cmd = [
            ffmpeg_bin,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_file),
            "-vf",
            vf,
            "-loop",
            str(max(0, int(loop))),
            str(output_file),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(err or f"ffmpeg exited with code {proc.returncode}")
    finally:
        if concat_file.exists():
            concat_file.unlink(missing_ok=True)


def concat_gifs(
    gif_paths: list[str],
    output_path: str = "combined.gif",
    max_width: int = 640,
    loop: int = 0,
    backend: str = "auto",
) -> str:
    """Concatenate multiple animated GIFs inside WORK_DIR into a single GIF.

    Args:
        gif_paths: Ordered list of .gif file paths inside WORK_DIR (at least 2).
        output_path: Output .gif filename or relative path inside WORK_DIR.
        max_width: Maximum output width in pixels; aspect ratio is preserved (default 640).
        loop: Number of loops (0 means infinite loop).
        backend: 'auto' (prefers Pillow, falls back to ffmpeg), 'pillow', or 'ffmpeg'.
    """
    if not gif_paths or not isinstance(gif_paths, list) or len(gif_paths) < 2:
        return "Error: Provide at least 2 GIF file paths inside WORK_DIR."

    try:
        resolved_gifs: list[Path] = []
        for raw_path in gif_paths:
            gp = _resolve_workspace_path(str(raw_path), must_exist=True)
            if gp.suffix.lower() != ".gif":
                return f"Error: Expected a .gif file, got '{gp.suffix}' for '{raw_path}'."
            resolved_gifs.append(gp)

        out_file = _normalize_output_gif(output_path)
    except Exception as exc:
        return f"Error: {exc}"

    safe_width = max(0, int(max_width))
    safe_loop = max(0, int(loop))
    chosen = (backend or "auto").strip().lower()

    if chosen not in {"auto", "pillow", "ffmpeg"}:
        return f"Error: Unsupported backend '{backend}'. Use 'auto', 'pillow', or 'ffmpeg'."

    used_backend = chosen
    meta_note = ""

    try:
        if chosen == "pillow":
            w, h, total_frames = _concat_gifs_with_pillow(resolved_gifs, out_file, safe_width, safe_loop)
            meta_note = f"{w}x{h}px, {total_frames} frames, "
        elif chosen == "ffmpeg":
            _concat_gifs_with_ffmpeg(resolved_gifs, out_file, safe_width, safe_loop)
        else:
            try:
                w, h, total_frames = _concat_gifs_with_pillow(resolved_gifs, out_file, safe_width, safe_loop)
                used_backend = "pillow"
                meta_note = f"{w}x{h}px, {total_frames} frames, "
            except ImportError:
                _concat_gifs_with_ffmpeg(resolved_gifs, out_file, safe_width, safe_loop)
                used_backend = "ffmpeg"
    except Exception as exc:
        return f"Error concatenating GIFs ({used_backend}): {exc}"

    size_kb = out_file.stat().st_size / 1024.0
    rel_out = out_file.relative_to(WORK_DIR.resolve())
    return (
        f"Created combined GIF: {rel_out} ({meta_note}{len(resolved_gifs)} input GIFs, "
        f"{size_kb:.1f} KB, backend={used_backend})"
    )
