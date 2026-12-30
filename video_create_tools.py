import gc
from urllib.parse import urlparse

import torch
from diffusers import AutoencoderKLWan, WanImageToVideoPipeline, WanPipeline
from diffusers.utils import export_to_video, load_image
from ollama import Client, chat

from utils import (
    DEFAULT_OLLAMA_URL,
    DEFAULT_WAN_I2V_MODEL_ID,
    DEFAULT_WAN_MODEL_ID,
    OLLAMA_MODEL,
    TORCH_DEVICE,
    VIDEO_FPS,
    resolve_in_workspace,
    unload_ollama_model,
)


def _resolve_torch_device() -> torch.device:
    """Resolves TORCH_DEVICE from .env safely, falling back to CPU if GPU is unavailable."""
    requested = TORCH_DEVICE.lower()
    if requested in {"cuda", "rocm"}:
        if torch.cuda.is_available():
            return torch.device("cuda")
        print(f"Warning: TORCH_DEVICE={TORCH_DEVICE} requested, but GPU is unavailable. Falling back to CPU.")
    return torch.device("cpu")


def _ollama_base_host(ollama_url: str) -> str | None:
    """Extracts a base host URL if a custom Ollama endpoint differs from DEFAULT_OLLAMA_URL."""
    normalized = (ollama_url or "").strip().rstrip("/")
    default_normalized = DEFAULT_OLLAMA_URL.rstrip("/")
    if not normalized or normalized == default_normalized:
        return None
    parsed = urlparse(normalized)
    if parsed.scheme and parsed.netloc:
        return f"{parsed.scheme}://{parsed.netloc}"
    return normalized


def improve_prompt_with_ollama(
    idea: str,
    model: str = OLLAMA_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
) -> str:
    """Transforms a short user idea into a vivid, concise English text-to-video prompt using Ollama.

    Args:
        idea: Short description or idea for the video clip (any language).
        model: Ollama model to use for prompt engineering (defaults to OLLAMA_MODEL from .env).
        ollama_url: Ollama endpoint URL (defaults to OLLAMA_URL from .env).
    """
    idea = idea.strip()
    if not idea:
        return "Error: Please provide a non-empty video idea."

    messages = [
        {
            "role": "system",
            "content": (
                "You are a prompt engineer for text-to-video AI models. "
                "Turn the user's short idea into ONE concise, vivid English video prompt (2-4 sentences). "
                "Describe clear subject motion, environment, lighting, and camera movement. "
                "Avoid buzzwords like 'photorealistic' or '8k'. Output ONLY the final prompt."
            ),
        },
        {"role": "user", "content": f"Idea: {idea}"},
    ]

    try:
        host = _ollama_base_host(ollama_url)
        if host:
            response = Client(host=host).chat(
                model=model,
                messages=messages,
                options={"temperature": 0.7, "num_predict": 120},
            )
        else:
            response = chat(
                model=model,
                messages=messages,
                options={"temperature": 0.7, "num_predict": 120},
            )

        improved = (response.message.content or "").strip().strip('"')
        if not improved:
            return "Error: Ollama returned an empty prompt."
        return improved
    except Exception as exc:
        return f"Error improving prompt with Ollama ({model}): {exc}"


def generate_video_with_wan(
    prompt: str,
    output_filename: str = "wan21_ollama.mp4",
    width: int = 480,
    height: int = 272,
    num_frames: int = 33,
    num_inference_steps: int = 20,
    guidance_scale: float = 6.0,
    fps: int = VIDEO_FPS,
    model_id: str = DEFAULT_WAN_MODEL_ID,
    llm_model_to_unload: str = OLLAMA_MODEL,
) -> str:
    """Generates a text-to-video clip using Wan 2.1 and saves it to the working directory.

    Args:
        prompt: Detailed English text-to-video prompt.
        output_filename: Output MP4 file name saved inside WORK_DIR.
        width: Video width in pixels (480 recommended on Steam Deck CPU).
        height: Video height in pixels (272 recommended on Steam Deck CPU).
        num_frames: Number of frames to generate (e.g., 33).
        num_inference_steps: Number of diffusion steps (e.g., 20).
        guidance_scale: Classifier-free guidance scale (e.g., 6.0).
        fps: Frames per second for the exported video (defaults to VIDEO_FPS from .env).
        model_id: Hugging Face Diffusers model ID for Wan 2.1 T2V (defaults to WAN_MODEL_ID from .env).
        llm_model_to_unload: Ollama model to stop before loading Wan 2.1 to free up RAM/VRAM.
    """
    prompt = prompt.strip()
    if not prompt:
        return "Error: Please provide a non-empty prompt."

    try:
        out_path = resolve_in_workspace(output_filename)
    except ValueError as exc:
        return f"Error: {exc}"

    unload_ollama_model(llm_model_to_unload)
    gc.collect()

    device = _resolve_torch_device()
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    try:
        vae = AutoencoderKLWan.from_pretrained(
            model_id,
            subfolder="vae",
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        )

        pipe = WanPipeline.from_pretrained(
            model_id,
            vae=vae,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        )

        if device.type == "cuda":
            pipe.enable_model_cpu_offload()
        else:
            pipe.to(device)

        pipe.vae.enable_tiling()
        pipe.vae.enable_slicing()

        negative_prompt = "blurry, static, frozen motion, watermark, distorted, low quality"

        frames = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            height=height,
            width=width,
            num_frames=num_frames,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
        ).frames[0]

        export_to_video(frames, str(out_path), fps=fps)
        return (
            f"Done: generated text-to-video clip {out_path.name} "
            f"({width}x{height}, {num_frames} frames, {fps} fps, device={device.type})."
        )
    except Exception as exc:
        return f"Error generating video with Wan 2.1: {exc}"
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def generate_video_with_wan_from_image(
    prompt: str,
    image_path: str,
    output_filename: str = "wan21_i2v.mp4",
    width: int = 480,
    height: int = 272,
    num_frames: int = 33,
    num_inference_steps: int = 20,
    guidance_scale: float = 5.0,
    fps: int = VIDEO_FPS,
    model_id: str = DEFAULT_WAN_I2V_MODEL_ID,
    llm_model_to_unload: str = OLLAMA_MODEL,
) -> str:
    """Generates an image-to-video clip using Wan 2.1 I2V starting from an image in WORK_DIR.

    Args:
        prompt: Detailed English motion/animation prompt.
        image_path: Starting image file path inside WORK_DIR.
        output_filename: Output MP4 file name saved inside WORK_DIR.
        width: Video width in pixels (480 recommended on Steam Deck CPU).
        height: Video height in pixels (272 recommended on Steam Deck CPU).
        num_frames: Number of frames to generate (e.g., 33).
        num_inference_steps: Number of diffusion steps (e.g., 20).
        guidance_scale: Classifier-free guidance scale (e.g., 5.0).
        fps: Frames per second for the exported video (defaults to VIDEO_FPS from .env).
        model_id: Hugging Face Diffusers model ID for Wan 2.1 I2V (defaults to WAN_I2V_MODEL_ID from .env).
        llm_model_to_unload: Ollama model to stop before loading Wan 2.1 to free up RAM/VRAM.
    """
    prompt = prompt.strip()
    if not prompt:
        return "Error: Please provide a non-empty prompt."

    cleaned_image = (image_path or "").strip()
    if not cleaned_image:
        return "Error: Please provide a starting image_path inside WORK_DIR."

    try:
        out_path = resolve_in_workspace(output_filename)
        start_image_file = resolve_in_workspace(cleaned_image)
        if not start_image_file.is_file():
            return f"Error: Starting image not found in workspace: {start_image_file}"
    except ValueError as exc:
        return f"Error: {exc}"

    unload_ollama_model(llm_model_to_unload)
    gc.collect()

    device = _resolve_torch_device()
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    try:
        vae = AutoencoderKLWan.from_pretrained(
            model_id,
            subfolder="vae",
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        )

        pipe = WanImageToVideoPipeline.from_pretrained(
            model_id,
            vae=vae,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        )

        if device.type == "cuda":
            pipe.enable_model_cpu_offload()
        else:
            pipe.to(device)

        pipe.vae.enable_tiling()
        pipe.vae.enable_slicing()

        init_image = load_image(str(start_image_file)).convert("RGB")
        if init_image.size != (width, height):
            init_image = init_image.resize((width, height))

        negative_prompt = "blurry, static, frozen motion, watermark, distorted, low quality"

        frames = pipe(
            image=init_image,
            prompt=prompt,
            negative_prompt=negative_prompt,
            height=height,
            width=width,
            num_frames=num_frames,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
        ).frames[0]

        export_to_video(frames, str(out_path), fps=fps)
        return (
            f"Done: generated image-to-video clip {out_path.name} "
            f"({width}x{height}, {num_frames} frames, {fps} fps, device={device.type})."
        )
    except Exception as exc:
        return f"Error generating image-to-video with Wan 2.1 I2V: {exc}"
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
