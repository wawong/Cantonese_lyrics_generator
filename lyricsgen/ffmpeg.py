"""ffmpeg helpers (no numpy/torch needed)."""
import shutil
import subprocess
from pathlib import Path


def ffmpeg_exe():
    """The ffmpeg binary bundled with imageio-ffmpeg, or a system ffmpeg on PATH."""
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001
        exe = shutil.which("ffmpeg")
        if exe:
            return exe
        raise RuntimeError("ffmpeg not found. Run: pip install imageio-ffmpeg")


def _run(args, src):
    r = subprocess.run([ffmpeg_exe(), "-nostdin", "-hide_banner", "-loglevel", "error", "-y", *args],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed on {src}: {r.stderr.strip()[-500:]}")


def _atomic(dst, build):
    dst = Path(dst)
    tmp = dst.with_name(dst.stem + ".part" + dst.suffix)  # a crash never leaves a half file
    try:
        build(tmp)
        tmp.replace(dst)
    finally:
        tmp.unlink(missing_ok=True)


def convert_to_wav(src, dst, sr=44100):
    """Decode the audio of any audio/video file to stereo 16-bit WAV."""
    _atomic(dst, lambda tmp: _run(
        ["-i", str(src), "-vn", "-ac", "2", "-ar", str(sr), "-c:a", "pcm_s16le", str(tmp)], src))


def extract_audio_track(src, dst):
    """Copy the first audio track out of a video file without re-encoding (lossless).

    dst should end in .mka (Matroska audio), which can hold any audio codec.
    """
    _atomic(dst, lambda tmp: _run(
        ["-i", str(src), "-vn", "-map", "0:a:0", "-c:a", "copy", str(tmp)], src))
