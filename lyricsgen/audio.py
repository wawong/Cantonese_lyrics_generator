"""Vocal separation (Demucs), speech recognition (Whisper) and pitch tracking (torchcrepe)."""
import numpy as np
import torch

SR = 16000  # working sample rate for Whisper and torchcrepe
HOP = 160   # 10 ms pitch frames


def load_audio(path, sr, mono=True):
    """Load a WAV/FLAC/MP3 file (via soundfile). Other formats go through convert_to_wav first."""
    import librosa

    wav, _ = librosa.load(str(path), sr=sr, mono=mono)
    return wav


# --- Conversion -----------------------------------------------------------
def ffmpeg_exe():
    """The ffmpeg binary bundled with imageio-ffmpeg, or a system ffmpeg on PATH."""
    import shutil

    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001
        exe = shutil.which("ffmpeg")
        if exe:
            return exe
        raise RuntimeError("ffmpeg not found. Run: pip install imageio-ffmpeg")


def convert_to_wav(src, dst, sr=44100):
    """Extract the audio track of any audio/video file (mp4, m4a, mkv, ...) to stereo WAV."""
    import subprocess
    from pathlib import Path

    dst = Path(dst)
    tmp = dst.with_name(dst.stem + ".part.wav")  # rename at the end so a crash leaves no half file
    r = subprocess.run(
        [ffmpeg_exe(), "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
         "-i", str(src), "-vn", "-ac", "2", "-ar", str(sr), "-c:a", "pcm_s16le", str(tmp)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if r.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg failed on {src}: {r.stderr.strip()[-500:]}")
    tmp.replace(dst)


# --- Demucs ---------------------------------------------------------------
def load_demucs(device):
    from demucs.pretrained import get_model

    model = get_model("htdemucs")
    model.to(device).eval()
    return model


@torch.no_grad()
def separate_vocals(model, path, device):
    """Return the vocal stem as mono float32 at SR (16 kHz)."""
    import librosa
    from demucs.apply import apply_model

    wav = load_audio(path, model.samplerate, mono=False)
    if wav.ndim == 1:
        wav = np.stack([wav, wav])
    wav = torch.from_numpy(wav).float()
    ref = wav.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    out = apply_model(model, ((wav - mean) / std)[None].to(device),
                      device=device, split=True, overlap=0.25, progress=False)[0]
    vocals = (out[model.sources.index("vocals")] * std + mean).mean(0).cpu().numpy()
    return librosa.resample(vocals, orig_sr=model.samplerate, target_sr=SR).astype(np.float32)


# --- Whisper --------------------------------------------------------------
def load_whisper(name, device):
    import whisper

    return whisper.load_model(name, device=device)


def transcribe(model, vocals, prompt=""):
    """Return a list of (char, start, end) for every recognised Chinese character."""
    from .cantonese import CJK

    result = model.transcribe(
        vocals.astype(np.float32),
        language="yue",
        word_timestamps=True,
        condition_on_previous_text=False,  # reduces repetition loops on songs
        initial_prompt=prompt or None,     # a peek at the real lyrics improves recognition
        fp16=torch.cuda.is_available(),
        verbose=None,
    )
    chars = []
    for seg in result["segments"]:
        for w in seg.get("words", []):
            cs = CJK.findall(w["word"])
            if not cs:
                continue
            step = (w["end"] - w["start"]) / len(cs)
            for k, c in enumerate(cs):
                s = w["start"] + k * step
                chars.append((c, round(s, 3), round(s + step, 3)))
    return chars


# --- Pitch ----------------------------------------------------------------
@torch.no_grad()
def pitch_track(vocals, device, voicing_threshold=0.5):
    """Return MIDI pitch per 10 ms frame (NaN where unvoiced)."""
    import torchcrepe

    audio = torch.from_numpy(vocals)[None].to(device)
    kwargs = dict(fmin=65.0, fmax=1000.0, model="full", batch_size=1024, device=device)
    try:
        f0, per = torchcrepe.predict(audio, SR, HOP, return_periodicity=True, **kwargs)
    except TypeError:  # older torchcrepe
        f0, per = torchcrepe.predict(audio, SR, HOP, return_harmonicity=True, **kwargs)
    per = torchcrepe.filter.median(per, 3)
    f0 = torchcrepe.filter.mean(f0, 3)
    f0 = f0[0].cpu().numpy()
    per = per[0].cpu().numpy()
    midi = 69 + 12 * np.log2(np.maximum(f0, 1e-6) / 440.0)
    midi[per < voicing_threshold] = np.nan
    return midi.astype(np.float32)


def note_of(midi_frames, start, end, min_voiced=0.3):
    """Median MIDI pitch over [start, end] seconds, or None if mostly unvoiced."""
    a = int(start * SR / HOP)
    b = max(a + 1, int(end * SR / HOP))
    seg = midi_frames[a:b]
    if seg.size == 0:
        return None
    voiced = seg[~np.isnan(seg)]
    if voiced.size < min_voiced * seg.size:
        return None
    return round(float(np.median(voiced)), 2)
