# agent657

**agent657** is a lightweight, fully local Python AI agent designed for **Linux / SteamOS** (tuned for a 16 GB RAM budget on Steam Deck, and easily scalable to GPU-accelerated systems like the Steam Machine). Powered by **Ollama** tool calling and configured via `.env`, it can manage workspace files, inspect JSON prompt files, expand video ideas, generate **Wan 2.1** text-to-video clips, concatenate videos with **FFmpeg**, upscale videos to 1080p with **RealESRGAN**, transcribe audio with **Faster-Whisper (STT)**, and hold spoken conversations using **Piper (TTS)**.

## Features

* **Interactive CLI Agent (`interactive_agent.py`)**: Multi-turn chat loop with tool calling, conversation memory trimming, and safe workspace sandboxing.
* **Voice Loop (`voice_loop.py`)**: Talk to the agent using your microphone with automatic silence detection (or manual `Enter` stop), local `faster-whisper` transcription, and interruptible `piper-tts` voice playback.
* **Video Creation Tools (`video_create_tools.py`)**:
  * `improve_prompt_with_ollama`: Expands a short idea into a concise, vivid English prompt tailored for Wan 2.1 text-to-video generation using `ollama.chat`.
  * `generate_video_with_wan`: Generates an `.mp4` clip using `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` (configured via `WAN_MODEL_ID` in `.env`) with VAE tiling/slicing, automatic Ollama unloading, and CPU (`float32`) or GPU (`float16` with model CPU offload) support.
* **Video & Audio Tools (`video_agent_tools.py`)**:
  * `concat_clips_ffmpeg`: Normalizes and merges multiple `.mp4` clips into one video.
  * `upscale_video_realesrgan_1080p`: Upscales videos frame-by-frame with tiling via `spandrel` + `RealESRGAN_x2plus.pth` and formats to `1920x1080`.
  * `transcribe_audio_to_text`: Transcribes speech from audio/video files to `.txt` using `faster-whisper`.
* **Workspace Safety & Configuration (`utils.py` & `.env`)**: Restricts all file access to `WORK_DIR`, loads hardware presets from `.env`, and automatically unloads Ollama models (`ollama stop`) before heavy tasks to preserve RAM/VRAM.

## Directory Layout

`utils.py` resolves `WORK_DIR` as the parent directory of the scripts folder (`Path(__file__).resolve().parent.parent`) unless overridden in `.env`:

```text
<workspace>/                        # WORK_DIR (your videos, audio, and JSON files)
└── agent657/                       # Project scripts folder
    ├── .env                        # Active hardware/model configuration
    ├── .env.steam_deck             # Preset for Steam Deck
    ├── .env.steam_machine          # Preset for Steam Machine (8 GB RDNA 3 VRAM)
    ├── interactive_agent.py
    ├── voice_loop.py
    ├── video_agent_tools.py
    ├── video_create_tools.py
    ├── utils.py
    └── models/
        ├── RealESRGAN_x2plus.pth   # Used by upscale_video_realesrgan_1080p
        └── piper/
            ├── en_US-lessac-medium.onnx
            └── en_US-lessac-medium.onnx.json
```

## Installing and Running Ollama

Ollama runs the local LLM that powers `agent657`'s tool calling and prompt engineering.

### 1. Install Ollama

On **SteamOS**, 

```bash
mkdir -p ~/.local
curl -fL https://ollama.com/download/ollama-linux-amd64.tar.zst -o /tmp/ollama.tar.zst
tar --zstd -xvf /tmp/ollama.tar.zst -C ~/.local
```


On **Linux**, run the official install script in a terminal:

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

Verify the installation:

```bash
ollama --version
```

### 2. Start the Ollama Server

On standard Linux desktops, Ollama usually runs automatically as a background `systemd` service. You can check its status with:

```bash
systemctl status ollama
```

If it is not running (or if you prefer to run it manually in a dedicated terminal tab, e.g., on SteamOS), start it with:

```bash
ollama serve
```

By default, Ollama listens on `http://localhost:11434`.

### 3. Pull a Model

Download the model matching your hardware profile in `.env`:

* **Steam Deck (default, 16 GB shared RAM / CPU):**
  ```bash
  ollama pull llama3.2:3b
  ```
* **Steam Machine (8 GB VRAM preset):**
  ```bash
  ollama pull qwen3:8b
  ```

### 4. Verify Ollama Is Ready

List installed models and test a quick response:

```bash
ollama list
ollama run llama3.2:3b "Say hello in one sentence."
```

## Prerequisites & Installation

### 1. System Dependencies

Make sure you have **Python 3.10+**, **FFmpeg**, and **Ollama** installed:

* **FFmpeg** (required for video concatenation and 1080p formatting):
  ```bash
  ffmpeg -version
  ```
* *(Optional for Linux audio fallback)*: `aplay` (`alsa-utils`) is used if `sounddevice`/PortAudio encounters an error during TTS playback.

### 2. Python Virtual Environment

Create and activate a virtual environment inside the `agent657/` folder:

```bash
cd agent657
python3 -m venv env
source env/bin/activate
```

Install the required Python packages:

```bash
pip install ollama python-dotenv numpy torch imageio imageio-ffmpeg spandrel \
            faster-whisper sounddevice scipy piper-tts diffusers transformers accelerate
pip install "av<19"
```

### 3. Download Required Models

1. **RealESRGAN Upscaler** (placed in `agent657/models/`):
   Download `RealESRGAN_x2plus.pth` and place it at:
   ```text
   agent657/models/RealESRGAN_x2plus.pth
   ```
  
   ```bash
   mkdir -p agent657/models
   curl -L -o agent657/models/RealESRGAN_x2plus.pth \
   https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth
  ```
   *(Ensure `REALESRGAN_MODEL_PATH=agent657/models/RealESRGAN_x2plus.pth` is set in `.env`, or adjust `utils.py` to resolve relative to the project folder.)*

2. **Piper Voice Model** (placed in `agent657/models/piper/`):
   ```bash
   mkdir -p models/piper
   python3 -m piper.download_voices --download-dir models/piper en_US-lessac-medium
   ```
3. **Wan 2.1 T2V 1.3B**: Automatically downloaded from Hugging Face (`Wan-AI/Wan2.1-T2V-1.3B-Diffusers`) the first time `generate_video_with_wan` is run.

## Usage

Make sure Ollama is running in the background and your virtual environment is activated.

### Mode 1: Text Chat (Interactive CLI)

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

### Speech-to-Text (Audio/Video Transcription)
* *"Transcribe `voice_note.wav` to text in English."*
* *"Transcribe `interview.mp4` in Swedish and save the result to a txt file."*
* *"Transcribe `clip.wav` using the `base` Whisper model."*

### Video Generation (Wan 2.1 & Prompt Engineering)
* *"Improve this video idea: A red fox sneaking through a snowy pine forest at dawn."*
* *"Generate a short video from the prompt 'A red fox walking slowly through a snowy pine forest at dawn, warm sunrise light filtering through tall trees, gentle tracking camera' and save it as `fox.mp4`."*
* *"First improve the idea 'waves crashing on a rocky shore at sunset', then generate a Wan 2.1 video saved as `waves.mp4`."*

### Video Processing (FFmpeg & RealESRGAN)
* *"Concatenate `segment_00.mp4` and `segment_01.mp4` into `merged.mp4`."*
* *"Merge `clip1.mp4`, `clip2.mp4`, and `clip3.mp4` at 16 fps as `story.mp4`."*
* *"Upscale `merged.mp4` to 1080p and save it as `merged_1080p.mp4`."*
* *"List the mp4 files first, then upscale the newest test clip to 1080p with a tile size of 192."*

## Configuration Tips

* **Switching Hardware Profiles (`.env`)**: Use `TORCH_DEVICE=cpu` on Steam Deck and `TORCH_DEVICE=cuda` (ROCm) on Steam Machine. Both `video_agent_tools.py` and `video_create_tools.py` automatically adapt precision and offloading.
* **Adjusting Silence Detection (`voice_loop.py`)**: If recording cuts off too early or never stops due to fan/background noise, adjust `SILENCE_THRESHOLD` (default `350`) and `SILENCE_DURATION` (default `1.5`) in `.env`.
* **Upgrading Models on Stronger Hardware**: On a system with dedicated VRAM (e.g., 8 GB RDNA 3 GPU), change `OLLAMA_MODEL=llama3.2:3b` to a larger model like `qwen3:8b` or `qwen2.5-coder:7b` for faster and more accurate tool calling, and bump `WHISPER_MODEL` from `base` to `small` or `medium`.