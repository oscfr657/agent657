# agent657

A local, hardware-agnostic voice and video AI agent framework designed to run offline across **Steam Deck**, **Steam Machine**, and **Dell XPS 13 9360** (Ubuntu 26.04). It combines **Ollama** (LLM + tool calling), **faster-whisper** (STT), **Piper** (TTS), **Wan 2.1** (text-to-video), **RealESRGAN** (1080p upscaling), and **FFmpeg** (clip concatenation).

## Project Structure

* `interactive_agent.py` — Interactive CLI agent with Ollama tool calling and RAM-friendly history trimming.
* `voice_loop.py` — Local voice loop with silence/Enter recording, `faster-whisper` STT, Piper TTS, and Enter-to-interrupt playback.
* `video_agent_tools.py` — Tools for audio/video transcription, FFmpeg concatenation, and tiled RealESRGAN 1080p upscaling.
* `video_create_tools.py` — Wan 2.1 text-to-video (`generate_video_with_wan`) and image-to-video (`generate_video_with_wan_from_image`) generation tools.
* `gif_tools.py` — Animated GIF creation from images, prompt-driven Wan/Pillow motion, and GIF concatenation (`concat_gifs`).
* `skills/image-to-gif/SKILL.md` — Workflow skill for multi-image GIF creation
* `skills/image-description-to-gif/SKILL.md` — Workflow skill for description-driven GIF animation
* `skills/concat-gifs/SKILL.md` — Workflow skill for merging multiple GIFs into a single animation.
* `utils.py` — `.env` loader (`python-dotenv`), workspace path safety, and Ollama model unloading helpers.
* `skill_tools.py` — Read-only skill loader (`load_skill`) for on-demand `SKILL.md` instructions.
* `wikipedia_tools.py` — Wikipedia search, article extract reader, and Ollama-grounded fact-answering tools.
* `calendar_tools.py` — ICS calendar reader and Ollama-grounded weekly schedule summarizer.
* `requirements.txt` — Core Python dependencies (including `av<19` for `faster-whisper` compatibility).
* `scripts/setup_env.sh` — Hardware preset generator (`.env`), optional `.venv` installer, and post-setup doctor runner.
* `scripts/doctor.py` — Readiness check for binaries, Python packages, models, Ollama reachability, audio devices, and disk space.
* `CHANGELOG.md` — Project changelog.
* `.gitignore` — Ignores `.venv`, `.env`, model weights, and generated media.

## Dependencies

### Installing and Running Ollama

#### Standard Linux / Ubuntu (e.g., Dell XPS 13 9360, Steam Machine)
```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama serve
```

#### Steam Deck (SteamOS read-only rootfs)
`/usr/local` is read-only on SteamOS, so install into `~/.local`:
```bash
mkdir -p ~/.local
curl -fL https://ollama.com/download/ollama-linux-amd64.tar.zst -o /tmp/ollama.tar.zst
tar --zstd -xvf /tmp/ollama.tar.zst -C ~/.local
rm -f /tmp/ollama.tar.zst
echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bashrc
source ~/.bashrc
ollama serve
```

#### Pull Models & Verify
```bash
# Steam Deck / Dell XPS default
ollama pull llama3.2:3b

# Steam Machine preset
ollama pull qwen3:8b

# Verify daemon
curl -sf http://localhost:11434/api/tags
```

### Local Model Weights

* **RealESRGAN (`RealESRGAN_x2plus.pth`)**: Download from `xinntao/Real-ESRGAN` (`v0.2.1`) into `models/RealESRGAN_x2plus.pth` (or `agent657/models/RealESRGAN_x2plus.pth` if configured in `.env` and `utils.py`).
* **Piper TTS**: Place your `.onnx` and `.onnx.json` voice files in `models/piper/` (default: `en_US-lessac-medium.onnx`).

## Quick Setup (Recommended)

1. Make the setup script executable:
   ```bash
   chmod +x scripts/setup_env.sh
   ```
2. Generate `.env` for your hardware profile, create `.venv`, install `requirements.txt`, and run the doctor:
   ```bash
   # Steam Deck (16 GB shared RAM, CPU fallback)
   ./scripts/setup_env.sh steam_deck --install-deps

   # Steam Machine (8 GB RDNA 3 VRAM / GPU offload)
   ./scripts/setup_env.sh steam_machine --install-deps

   # Dell XPS 13 9360 (Ubuntu 26.04, conservative CPU/RAM)
   ./scripts/setup_env.sh dell_xps --install-deps
   ```
3. Re-run verification anytime:
   ```bash
   .venv/bin/python scripts/doctor.py
   ```

> Note on Python 3.14 / SteamOS: If `torch` or `av` lacks a default PyPI wheel for your exact environment, install PyTorch first with the index URL for your hardware (CPU, CUDA, or ROCm), then install the remaining packages from `requirements.txt`.

## Manual Configuration Setup

If you prefer manual steps instead of `setup_env.sh`:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Then copy or create `.env` with your profile settings (`HARDWARE_PROFILE`, `OLLAMA_URL`, `OLLAMA_MODEL`, `OLLAMA_NUM_CTX`, `WHISPER_*`, `TORCH_DEVICE`, `REALESRGAN_TILE_SIZE`, `VIDEO_FPS`, `WAN_MODEL_ID`, `REALESRGAN_MODEL_PATH`, `PIPER_MODELS_DIR`, `DEFAULT_PIPER_VOICE`).

## Running `agent657`

```bash
source .venv/bin/activate
```

### Mode 1: Interactive CLI agent (text + tool calling)

```bash
python3 interactive_agent.py
```

**Built-in commands:**
* `clear` — Clears the conversation history and starts a fresh context.
* `exit` / `quit` (or `Ctrl+C`) — Exits the session.

### Mode 2: Voice Loop (Microphone + Whisper + Piper)

```bash
python3 voice_loop.py
```

**Controls:**
* Press **`Enter`** to start recording from your microphone.
* Speak your request; recording stops automatically after **1.5 seconds of silence** (or press **`Enter`** again to stop immediately).
* While the agent is speaking back, press **`Enter`** to interrupt playback immediately.
* Type `clear` to reset conversation history, or `exit` / `quit` to close.

## Example Prompts

### File & JSON Inspection
* *"List all files in the workspace."*
* *"Which mp4 and json files are in the workspace right now?"*
* *"Read `transition_prompts.json` and summarize the image pairs and prompts."*
* *"Read `notes.txt` and tell me what's inside."*

### Wikipedia Fact-Answering (Optional Online Tool):
* *"Search Wikipedia for 'SteamOS' and summarize the main article."*
* *"Answer from Wikipedia: When was the Dell XPS 13 9360 released?"*

### Calendar Summaries (Optional Online/Local Tool)
* *"Summarize my next week from schedule.ics."*
* *"Read this calendar URL and list all events for the next 7 days in `Europe/Stockholm`."*

### Speech-to-Text (Audio/Video Transcription)
* *"Transcribe `voice_note.wav` to text in English."*
* *"Transcribe `interview.mp4` in Swedish and save the result to a txt file."*
* *"Transcribe `clip.wav` using the `base` Whisper model."*

### Video Generation (Wan 2.1 & Prompt Engineering)
* *"Improve this video idea: A red fox sneaking through a snowy pine forest at dawn."*
* *"Generate a short video from the prompt 'A red fox walking slowly through a snowy pine forest at dawn, warm sunrise light filtering through tall trees, gentle tracking camera' and save it as `fox.mp4`."*
* *"First improve the idea 'waves crashing on a rocky shore at sunset', then generate a Wan 2.1 video saved as `waves.mp4`."*
* *"Use `generate_video_with_wan_from_image` to animate `hero.png` into `hero_clip.mp4` with the prompt 'gentle wind moving through the hair, subtle camera push in'."*

### Video Processing (FFmpeg & RealESRGAN)
* *"Concatenate `segment_00.mp4` and `segment_01.mp4` into `merged.mp4`."*
* *"Merge `clip1.mp4`, `clip2.mp4`, and `clip3.mp4` at 16 fps as `story.mp4`."*
* *"Upscale `merged.mp4` to 1080p and save it as `merged_1080p.mp4`."*
* *"List the mp4 files first, then upscale the newest test clip to 1080p with a tile size of 192."*

## Animated GIF Generation
* *"Use the `image-to-gif` skill to combine `frame_01.png`, `frame_02.png`, and `frame_03.png` into `preview.gif` at 120ms per frame."*
* *"Animate `hero.png` into `hero_wave.gif` using `create_gif_from_image_description` with the description 'gentle breeze swaying the trees, cinematic lighting' at 12 fps and 512px max width."*
* *"Load `image-description-to-gif` and create a looping `logo_pulse.gif` from `logo.png` using the `pillow` backend."*
* *"Animate `hero.png` into `hero_pan.gif` using `create_gif_from_image_description` with `backend=\"pillow\"`, a slow pan right, 16 frames, and 100ms per frame."*
* *"Use the `concat-gifs` skill to combine `intro.gif`, `demo.gif`, and `outro.gif` into `full_demo.gif` at 512px max width."*
