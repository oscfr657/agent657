---
name: image-to-gif
description: Combine ordered local images inside WORK_DIR into an animated GIF using create_gif_from_images.
---

# Image to GIF Workflow

Use this skill when the user wants to combine two or more existing image files in `WORK_DIR` into an animated `.gif`.

## Tool to Use

- `create_gif_from_images(image_paths, output_path="output.gif", duration_ms=200, max_width=640, loop=0, backend="auto")`

## Steps

1. **Confirm input frames exist in `WORK_DIR`:**
   - Verify the ordered list of image paths (`.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, `.tiff`, `.tif`).
   - If the user did not specify the exact filenames, call `list_workspace_files` or `list_media_and_json_files` first.
2. **Choose sensible defaults if omitted:**
   - `output_path`: Descriptive filename ending in `.gif` inside `WORK_DIR` (e.g., `preview.gif`).
   - `duration_ms`: `120–200` ms for smooth animations, `500–1000` ms for slideshows.
   - `max_width`: `640` px (or smaller like `480` px if keeping file size small).
   - `loop`: `0` for infinite loop.
   - `backend`: `"auto"` (prefers Pillow, falls back to `ffmpeg`).
3. **Run `create_gif_from_images`:**
   - Call only one tool at a time.
4. **Report the result clearly:**
   - Share the relative output `.gif` path, frame count, frame duration, dimensions (if returned), file size in KB, and backend used.