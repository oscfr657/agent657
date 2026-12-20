# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- Interactive CLI agent (`interactive_agent.py`) with Ollama tool calling and history trimming.
- Voice loop (`voice_loop.py`) with `faster-whisper` STT, Piper TTS, silence/Enter stop, and Enter-to-interrupt playback.
- Video agent tools (`video_agent_tools.py`) for transcription, FFmpeg concatenation, and tiled RealESRGAN 1080p upscaling.
- Video creation tools (`video_create_tools.py`) for Ollama prompt expansion and Wan 2.1 text-to-video generation.
- Environment-based hardware configuration in `utils.py` with presets for Steam Deck, Steam Machine, and Dell XPS 13 9360.
- `README.md` with setup, Ollama installation instructions, and example prompts.