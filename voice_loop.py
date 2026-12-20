import queue
import re
import select
import subprocess
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel
from piper_tts import PiperVoice
from scipy.io.wavfile import write as wav_write

from interactive_agent import run_turn, trim_history
from utils import (
    WORK_DIR,
    DEFAULT_PIPER_VOICE,
    HARDWARE_PROFILE,
    MAX_RECORD_SECONDS,
    OLLAMA_MODEL,
    SAMPLE_RATE,
    SILENCE_DURATION,
    SILENCE_THRESHOLD,
    TTS_MAX_CHARS,
    WHISPER_COMPUTE_TYPE,
    WHISPER_DEVICE,
    WHISPER_LANGUAGE,
    WHISPER_MODEL,
    resolve_in_workspace,
)

_CACHED_VOICE: PiperVoice | None = None
_CACHED_VOICE_PATH: Path | None = None


def record_and_transcribe_prompt(
    duration: int = 6,
    sample_rate: int = SAMPLE_RATE,
    model_size: str = WHISPER_MODEL,
) -> str:
    """Records from the default microphone and translates speech to text."""
    print(f"Recording for {duration} seconds... Speak now!")
    audio = sd.rec(int(duration * sample_rate), samplerate=sample_rate, channels=1, dtype="int16")
    sd.wait()
    print("Transcribing...")
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        wav_write(str(tmp_path), sample_rate, audio)
        model = WhisperModel(model_size, device=WHISPER_DEVICE, compute_type=WHISPER_COMPUTE_TYPE)
        segments, _ = model.transcribe(str(tmp_path), language=WHISPER_LANGUAGE, vad_filter=True)
        return " ".join(s.text.strip() for s in segments if s.text.strip())
    finally:
        tmp_path.unlink(missing_ok=True)


def _clean_text_for_speech(text: str, max_chars: int = TTS_MAX_CHARS) -> str:
    """Removes code blocks, Markdown characters, and overly long explanations before playback."""
    cleaned = re.sub(r"```.*?```", " code block omitted ", text, flags=re.DOTALL)
    cleaned = re.sub(r"[*_`#>-]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rsplit(" ", 1)[0] + "."
    return cleaned


def _get_piper_voice(model_path: Path = DEFAULT_PIPER_VOICE) -> PiperVoice:
    """Loads and reuses the Piper voice so it is not reloaded on every reply."""
    global _CACHED_VOICE, _CACHED_VOICE_PATH
    if _CACHED_VOICE is None or _CACHED_VOICE_PATH != model_path:
        _CACHED_VOICE = PiperVoice.load(str(model_path))
        _CACHED_VOICE_PATH = model_path
    return _CACHED_VOICE


def _wait_or_interrupt_playback(proc: subprocess.Popen | None = None) -> bool:
    """Waits until audio finishes, or stops immediately if the user presses Enter.
    Returns True if playback was interrupted.
    """
    print("Playing... (press [Enter] to interrupt)", flush=True)
    while True:
        if proc is not None:
            if proc.poll() is not None:
                return False
        else:
            stream = sd.get_stream()
            if stream is None or not stream.active:
                return False
        readable, _, _ = select.select([sys.stdin], [], [], 0.05)
        if readable:
            sys.stdin.readline()
            if proc is not None:
                proc.terminate()
                try:
                    proc.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    proc.kill()
            else:
                sd.stop()
            print("Playback interrupted.")
            return True


def speak_text_local(
    text: str,
    model_path: Path = DEFAULT_PIPER_VOICE,
    save_wav_filename: str | None = None,
) -> str:
    """Synthesizes text to speech locally with Piper and plays it back."""
    spoken = _clean_text_for_speech(text)
    if not spoken:
        return "Nothing to read aloud."
    if not model_path.is_file():
        return f"Could not find the Piper voice model at {model_path}."
    voice = _get_piper_voice(model_path)
    if save_wav_filename:
        wav_path = resolve_in_workspace(save_wav_filename)
    else:
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp.close()
        wav_path = Path(tmp.name)
    try:
        with wave.open(str(wav_path), "wb") as wav_file:
            voice.synthesize_wav(spoken, wav_file)
        with wave.open(str(wav_path), "rb") as wf:
            sample_rate = wf.getframerate()
            channels = wf.getnchannels()
            frames = wf.readframes(wf.getnframes())
            audio = np.frombuffer(frames, dtype=np.int16)
            if channels > 1:
                audio = audio.reshape(-1, channels)
        try:
            sd.play(audio, samplerate=sample_rate)
            aborted = _wait_or_interrupt_playback(proc=None)
        except Exception:
            proc = subprocess.Popen(["aplay", "-q", str(wav_path)])
            aborted = _wait_or_interrupt_playback(proc=proc)
        if aborted:
            return "Playback was interrupted by the user."
        return f"Read aloud reply ({len(spoken)} characters)."
    finally:
        if not save_wav_filename:
            wav_path.unlink(missing_ok=True)


def record_until_enter_or_silence(
    silence_threshold: int = SILENCE_THRESHOLD,
    silence_duration: float = SILENCE_DURATION,
    max_seconds: float = MAX_RECORD_SECONDS,
) -> Path | None:
    """Records from the microphone and stops on [Enter] or on silence after speech."""
    audio_chunks: list[np.ndarray] = []
    q: queue.Queue[np.ndarray] = queue.Queue()
    stop_event = threading.Event()
    state = {
        "speech_detected": False,
        "last_voice_time": time.monotonic(),
        "start_time": time.monotonic(),
    }
    state_lock = threading.Lock()

    def audio_callback(indata, frames, time_info, status):
        if stop_event.is_set():
            return
        chunk = indata.copy()
        q.put(chunk)
        rms = float(np.sqrt(np.mean(chunk.astype(np.float32) ** 2)))
        now = time.monotonic()
        with state_lock:
            if rms >= silence_threshold:
                state["speech_detected"] = True
                state["last_voice_time"] = now
            elif state["speech_detected"] and (now - state["last_voice_time"]) >= silence_duration:
                stop_event.set()
            elif (now - state["start_time"]) >= max_seconds:
                stop_event.set()

    def wait_for_enter():
        try:
            input()
            stop_event.set()
        except (KeyboardInterrupt, EOFError):
            stop_event.set()

    print(
        f"Recording... Speak now! Stops automatically after {silence_duration:.1f}s of silence "
        "or press [Enter] to stop immediately.",
        flush=True,
    )
    enter_thread = threading.Thread(target=wait_for_enter, daemon=True)
    try:
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="int16",
            callback=audio_callback,
        ):
            enter_thread.start()
            while not stop_event.is_set():
                time.sleep(0.05)
    except Exception as exc:
        print(f"Could not start microphone recording: {exc}")
        return None
    finally:
        stop_event.set()
    while not q.empty():
        audio_chunks.append(q.get_nowait())
    if not audio_chunks:
        return None
    audio = np.concatenate(audio_chunks, axis=0)
    if audio.size == 0:
        return None
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.close()
    tmp_path = Path(tmp.name)
    wav_write(str(tmp_path), SAMPLE_RATE, audio)
    return tmp_path


def record_until_enter() -> Path | None:
    """Starts microphone recording immediately and stops when the user presses Enter."""
    audio_chunks: list[np.ndarray] = []
    q: queue.Queue[np.ndarray] = queue.Queue()

    def audio_callback(indata, frames, time_info, status):
        if status:
            pass
        q.put(indata.copy())

    print("Recording... Speak now and press [Enter] to stop.")
    try:
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="int16",
            callback=audio_callback,
        ):
            try:
                input()
            except (KeyboardInterrupt, EOFError):
                print("\nCancelled recording.")
                return None
    except Exception as exc:
        print(f"Could not start microphone recording: {exc}")
        return None

    while not q.empty():
        audio_chunks.append(q.get_nowait())

    if not audio_chunks:
        return None

    audio = np.concatenate(audio_chunks, axis=0)
    if audio.size == 0:
        return None

    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.close()
    tmp_path = Path(tmp.name)
    wav_write(str(tmp_path), SAMPLE_RATE, audio)
    return tmp_path


def run_voice_loop(
    llm_model: str = OLLAMA_MODEL,
    whisper_size: str = WHISPER_MODEL,
    language: str = WHISPER_LANGUAGE,
) -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Loading Whisper ({whisper_size}, {WHISPER_DEVICE}/{WHISPER_COMPUTE_TYPE})...")
    stt_model = WhisperModel(whisper_size, device=WHISPER_DEVICE, compute_type=WHISPER_COMPUTE_TYPE)

    system_prompt = (
        f"You are a local voice assistant running on a {HARDWARE_PROFILE} profile, working in the folder {WORK_DIR}. "
        "Answer briefly, naturally, and without long lists or code blocks so the reply sounds good when read aloud."
    )
    messages = [{"role": "system", "content": system_prompt}]

    print(f"\nVoice loop ready! (LLM={llm_model}, profile={HARDWARE_PROFILE})")
    print("  [Enter] = start speaking")
    print("  'clear' = clear conversation history")
    print("  'exit'  = quit the program\n")

    while True:
        try:
            cmd = input("Press Enter to speak (or type a command) > ").strip().lower()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting voice loop.")
            break

        if cmd in {"exit", "quit"}:
            print("Exiting voice loop.")
            break
        if cmd == "clear":
            messages = [{"role": "system", "content": system_prompt}]
            print("Conversation history cleared.\n")
            continue

        wav_path = record_until_enter_or_silence()
        if wav_path is None:
            print("No audio saved. Please try again.\n")
            continue

        try:
            print("Transcribing...")
            segments, _ = stt_model.transcribe(
                str(wav_path),
                language=language,
                vad_filter=True,
            )
            user_text = " ".join(seg.text.strip() for seg in segments if seg.text.strip())
        finally:
            wav_path.unlink(missing_ok=True)

        if not user_text:
            print("No speech detected. Please try again.\n")
            continue

        print(f"You (voice) > {user_text}")

        messages.append({"role": "user", "content": user_text})
        messages = trim_history(messages)
        try:
            reply = run_turn(messages, model=llm_model)
        except Exception as exc:
            print(f"Error from agent: {exc}\n")
            continue

        print(f"\nAgent > {reply}\n")
        speak_text_local(reply)


if __name__ == "__main__":
    run_voice_loop()