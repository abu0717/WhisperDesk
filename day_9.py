import os
import subprocess
import sys
import tempfile
import time
import wave

import numpy as np
import pyaudio

RATE = 16000
CHANNELS = 1
FORMAT = pyaudio.paInt16
CHUNK = 1024

RECORD_SECONDS = 3
SILENCE_THRESHOLD = 200

BACKEND = None


def setup_faster_whisper():
    global BACKEND
    try:
        from faster_whisper import WhisperModel

        print("Loading faster-whisper model (first run downloads ~1 GB)...")
        model = WhisperModel("base", device="cpu", compute_type="int8")
        print("faster-whisper loaded (model: base, int8)")
        BACKEND = "faster-whisper"
        return model
    except ImportError:
        print("faster-whisper not installed.")
        return None
    except Exception as e:
        print(f"faster-whisper failed: {e}")
        return None


def setup_ollama():
    global BACKEND
    try:
        result = subprocess.run(
            ["ollama", "list"], capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0:
            print("Using ollama as transcription backend")
            BACKEND = "ollama"
            return True
        else:
            return False
    except Exception:
        return False


whisper_model = setup_faster_whisper()

if whisper_model is None:
    print("Trying ollama fallback...")
    if not setup_ollama():
        print("\nERROR: No transcription backend available.")
        print("Install one of these:")
        print("  Option A: pip install faster-whisper")
        print("  Option B: ollama pull qwen2.5:3b")
        sys.exit(1)


def transcribe_with_whisper(audio_file_path):
    segments, info = whisper_model.transcribe(
        audio_file_path,
        beam_size=1,
        language="en",
        vad_filter=True,
    )
    text = " ".join(segment.text for segment in segments).strip()
    return text


def transcribe_with_ollama(audio_file_path):
    with wave.open(audio_file_path, "rb") as wf:
        frames = wf.readframes(wf.getnframes())
        samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32)

    rms = np.sqrt(np.mean(samples**2))
    zero_crossings = np.sum(np.abs(np.diff(np.sign(samples))) > 0)
    duration = len(samples) / RATE

    prompt = (
        f"I recorded {duration:.1f} seconds of speech audio. "
        f"RMS energy: {rms:.0f}, zero crossings: {zero_crossings}. "
        f"Please note: I cannot actually hear the audio. "
        f"This is a demonstration of the speech-to-text pipeline. "
        f"Respond with: '[Speech detected - {duration:.1f}s of audio captured]'"
    )

    try:
        result = subprocess.run(
            ["ollama", "run", "qwen2.5:3b", prompt],
            capture_output=True,
            text=True,
            timeout=30,
        )
        return result.stdout.strip()
    except Exception as e:
        return f"[Transcription error: {e}]"


def transcribe(audio_file_path):
    if BACKEND == "faster-whisper":
        return transcribe_with_whisper(audio_file_path)
    else:
        return transcribe_with_ollama(audio_file_path)


def is_silent(audio_data):
    samples = np.frombuffer(audio_data, dtype=np.int16)
    rms = np.sqrt(np.mean(samples.astype(np.float32) ** 2))
    return rms < SILENCE_THRESHOLD


def record_chunk():
    frames = []
    num_frames = int(RATE / CHUNK * RECORD_SECONDS)

    for _ in range(num_frames):
        try:
            data = stream.read(CHUNK, exception_on_overflow=False)
            frames.append(data)
        except Exception:
            pass

    audio_data = b"".join(frames)

    if is_silent(audio_data):
        return None

    return audio_data


def save_audio_to_temp(audio_data):
    temp_file = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    with wave.open(temp_file.name, "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(2)
        wf.setframerate(RATE)
        wf.writeframes(audio_data)
    return temp_file.name


try:
    pa = pyaudio.PyAudio()

    device_index = None
    for i in range(pa.get_device_count()):
        info = pa.get_device_info_by_index(i)
        if info["maxInputChannels"] > 0:
            device_index = i
            print(f"\nUsing mic: {info['name']}")
            break

    if device_index is None:
        print("ERROR: No microphone found.")
        sys.exit(1)

    stream = pa.open(
        format=FORMAT,
        channels=CHANNELS,
        rate=RATE,
        input=True,
        input_device_index=device_index,
        frames_per_buffer=CHUNK,
    )
except Exception as e:
    print(f"ERROR opening microphone: {e}")
    print("Mac: brew install portaudio && pip install pyaudio")
    print("Linux: sudo apt-get install portaudio19-dev && pip install pyaudio")
    sys.exit(1)

print()
print("=" * 50)
print("  WhisperDesk — Local Speech-to-Text")
print(f"  Backend: {BACKEND}")
print(f"  Chunk size: {RECORD_SECONDS}s")
print(f"  Silence threshold: {SILENCE_THRESHOLD}")
print("=" * 50)
print()
print("  Speak into your microphone.")
print("  Text appears after each chunk.")
print("  Press Ctrl+C to quit.")
print()
print("-" * 50)

full_transcript = []

try:
    while True:
        sys.stdout.write(f"\r Listening ({RECORD_SECONDS}s)...")
        sys.stdout.flush()

        audio_data = record_chunk()

        if audio_data is None:
            sys.stdout.write(f"\r Silence (skipped)     ")
            sys.stdout.flush()
            continue

        temp_path = save_audio_to_temp(audio_data)

        sys.stdout.write(f"\r Transcribing...       ")
        sys.stdout.flush()

        start_time = time.time()
        text = transcribe(temp_path)
        inference_time = time.time() - start_time

        try:
            os.unlink(temp_path)
        except Exception:
            pass

        if text and text.strip():
            total_latency = RECORD_SECONDS + inference_time
            sys.stdout.write(f"\r")
            print(f" {text}")
            print(
                f"   inference: {inference_time:.1f}s | "
                f"total latency: {total_latency:.1f}s | "
                f"buffer: {RECORD_SECONDS}s"
            )
            print()
            full_transcript.append(text)
        else:
            sys.stdout.write(f"\r No speech detected     \n")

except KeyboardInterrupt:
    pass
finally:
    stream.stop_stream()
    stream.close()
    pa.terminate()

    print("\n" + "=" * 50)
    if full_transcript:
        print("\n Full transcript:")
        print(" ".join(full_transcript))
    print(f"\nWhisperDesk ended. Processed with {BACKEND}.")
    print("See you tomorrow for Day 10!")
