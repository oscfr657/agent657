---
name: image-description-to-gif
description: Animate a single image in WORK_DIR into a GIF from a text description using create_gif_from_image_description (Wan + ffmpeg or Pillow fallback).
---

# Image Description to GIF Workflow

Use this skill when the user wants to animate a **single** image in `WORK_DIR` into a `.gif` based on a motion or scene description.

## Tool to Use

- `create_gif_from_image_description(image_path, description, output_path="animated.gif", fps=12, max_width=512, loop=0, backend="auto")`

## Steps

1. **Verify the source image:**
   - Confirm `image_path` exists inside `WORK_DIR` (`.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, `.tiff`, `.tif`).
   - If unsure of the filename, call `list_workspace_files` or `list_media_and_json_files` first.
2. **Tighten the motion description:**
   - Keep `description` concrete and focused on movement (e.g., *"gentle breeze swaying the trees, slow camera push-in, soft lighting"*).
   - For simple deterministic motions (`backend="pillow"`), use clear keywords like `zoom in`, `zoom out`, `pan left`, `pan right`, `pulse`, or `sway`.
3. **Select backend and parameters:**
   - `backend`: `"auto"` (tries `generate_video_with_wan` + `ffmpeg`, falls back to Pillow camera motion), `"wan"`, or `"pillow"`.
   - `fps`: `10–15` for smooth loops with reasonable file size (default `12`).
   - `max_width`: `512` px by default to keep GIF file sizes manageable.
   - `loop`: `0` for infinite loop.
   - `output_path`: Relative `.gif` path inside `WORK_DIR`.
4. **Run `create_gif_from_image_description`:**
   - Call only one tool at a time.
5. **Report the result:**
   - Include the output `.gif` path, `fps`, `max_width`, file size in KB, and which backend actually ran (`wan+ffmpeg` or `pillow`).