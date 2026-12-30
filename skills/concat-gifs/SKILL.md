---
name: concat-gifs
description: Stitch two or more animated GIFs inside WORK_DIR into a single GIF using concat_gifs.
---

# Concat GIFs Workflow

Use this skill when the user wants to combine two or more existing `.gif` files inside `WORK_DIR` into one continuous animated GIF.

## Tool to Use

- `concat_gifs(gif_paths, output_path="combined.gif", max_width=640, loop=0, backend="auto")`

## Steps

1. **Verify input GIFs exist in `WORK_DIR`:**
   - Confirm the ordered list contains at least 2 `.gif` files inside `WORK_DIR`.
   - If the user did not specify exact filenames, call `list_workspace_files` or `list_media_and_json_files` first.
2. **Choose sensible defaults if omitted:**
   - `output_path`: Descriptive filename ending in `.gif` inside `WORK_DIR` (e.g., `combined.gif`).
   - `max_width`: `640` px (or smaller like `480`–`512` px to keep file size small).
   - `loop`: `0` for infinite loop.
   - `backend`: `"auto"` (prefers Pillow to preserve per-frame durations, falls back to `ffmpeg`).
3. **Run `concat_gifs`:**
   - Call only one tool at a time.
4. **Report the result clearly:**
   - Share the relative output `.gif` path, number of input GIFs, dimensions and total frame count (if returned), file size in KB, and backend used.