# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- `generate_video_with_wan_from_image` in `video_create_tools.py` using `WanImageToVideoPipeline` and `DEFAULT_WAN_I2V_MODEL_ID` (`WAN_I2V_MODEL_ID` in `.env`) to animate a starting image inside `WORK_DIR`, while keeping the original text-to-video `generate_video_with_wan` unchanged.
- Documented `backend="pillow"` in `create_gif_from_image_description` for fast, low-memory deterministic GIF motion (zoom, pan, pulse, sway) without requiring Wan or heavy GPU/RAM budgets.

### Added
- `concat_gifs` in `gif_tools.py` to join two or more animated GIFs inside `WORK_DIR` into one GIF using Pillow (default) or `ffmpeg`.
- `skills/concat-gifs/SKILL.md` guiding frame ordering, output width, looping, and backend selection when concatenating GIFs.

### Added
- `gif_tools.py` adding `create_gif_from_images` and `create_gif_from_image_description` (integrating `generate_video_with_wan` + `ffmpeg` palette conversion with a Pillow fallback).
- `skills/image-to-gif/SKILL.md` guiding frame ordering, timing, dimensions, and backend selection for multi-image GIFs.
- `skills/image-description-to-gif/SKILL.md` guiding motion prompts and settings for animating a single workspace image into a GIF.

### Added
- `skill_tools.py` adding `load_skill(name)` to load read-only skill instructions from `skills/<name>/SKILL.md` with frontmatter stripping and path-traversal protection.

### Added
- `calendar_tools.py` adding `read_ics_events` and `summarize_ics_next_week` to read local workspace or remote `.ics` calendars, expand recurring events, and generate grounded weekly summaries with Ollama.

### Added
- `wikipedia_tools.py` adding `search_wikipedia`, `read_wikipedia_article`, and `answer_from_wikipedia` for grounded Wikipedia lookups and Ollama-backed Q&A with source URLs.

### Added
- `LICENSE.md` specifying the MIT License for the project.

### Added
- `requirements.txt` defining core Python dependencies (including `av<19` for `faster-whisper` compatibility).
- `scripts/setup_env.sh` to generate `.env` presets (`steam_deck`, `steam_machine`, `dell_xps`), optionally set up `.venv` and install dependencies, and run verification.
- `scripts/doctor.py` to check external binaries (`ffmpeg`, `ollama`, `aplay`), Python imports, PyAV version compatibility, local model weights, Ollama API reachability, audio input devices, workspace writability, and disk space.

### Changed
- Reorganized `README.md` with a dedicated Dependencies section (Ollama installation and local model weights), updated Quick Setup and manual setup flows, separate usage guides for CLI and Voice Loop modes, and categorized example prompts.

### Added
- Interactive CLI agent (`interactive_agent.py`) with Ollama tool calling and history trimming.
- Voice loop (`voice_loop.py`) with `faster-whisper` STT, Piper TTS, silence/Enter stop, and Enter-to-interrupt playback.
- Video agent tools (`video_agent_tools.py`) for transcription, FFmpeg concatenation, and tiled RealESRGAN 1080p upscaling.
- Video creation tools (`video_create_tools.py`) for Ollama prompt expansion and Wan 2.1 text-to-video generation.
- Environment-based hardware configuration in `utils.py` with presets for Steam Deck, Steam Machine, and Dell XPS 13 9360.
- `README.md` with setup, Ollama installation instructions, and example prompts.