# Cantonese Lyrics Generator

Goal: take a melody and generate Cantonese lyrics whose word tones fit it (協音 / 0243).
The model learns how melody and word tones relate from songs you provide as video/audio files (MP4, MP3, ...) plus their plain-text lyrics.

## Preparing training data

1. Put each song in its own folder under `songs/`. The folder name becomes the song's ID; keep it short and use ASCII characters.
   ```
   songs/king_of_karaoke/陳奕迅 K歌之王 Official MV.mp4
   songs/king_of_karaoke/lyrics.txt
   ```
   - **Song file:** any name. It can be `.mp4` (a music video is fine, only the audio is used), `.mp3`, `.m4a`, `.mkv`, `.webm`, `.mov`, `.wav`, `.flac` and so on.
   - **Lyrics:** `lyrics.txt`, or any single `.txt` in the folder. Saved as UTF-8 or Big5.

   Lyrics copied from the web work as they are:
   - A title and credits header at the top (`曲：` `詞：` `編：` …) is removed.
   - Repeat marks are expanded. `Repeat ＊`, `重唱＊` or a lone `＊` re-insert the block that started with `＊`, and `x2` repeats it twice. `#`, `△`, `※` and similar marks work too.
   - Spaces inside a line (including full-width `　`) split it into separate sung phrases.
   - English words and punctuation are dropped.

   If a title line has no credit lines under it, delete the title yourself, because it can't be told apart from a lyric line.

2. Run (inside the venv):
   ```bat
   python prepare_data.py
   python tone_stats.py
   ```
   `prepare_data.py` runs four stages, and each one caches its results in `data/cache/`, so you can stop it and start it again:

   | Stage | What it does | Approx. time per song (RTX 5080) |
   |---|---|---|
   | `convert` | Extracts the audio to WAV with ffmpeg. ffmpeg comes from the `imageio-ffmpeg` package, so nothing extra needs installing. | ~2 s |
   | `separate` | Separates the vocals with Demucs | ~10 s |
   | `asr` | Times each sung character with Whisper large-v3 | ~30–60 s |
   | `extract` | Matches the lyrics to those timings, then gets each character's pitch with torchcrepe | ~5 s |

   The first run also downloads the models: about 3 GB for Whisper and 80 MB for Demucs.
   Output: one `data/processed/<song>.json` per song, giving each character's Jyutping, tone, 0243 level, timing and MIDI pitch.

3. Check quality with `tone_stats.py`.
   - Each song's **match** % is how much of its lyrics was matched to the singing. Below 50% usually means the `.txt` file doesn't match the recording.
   - The overall **agreement** score should be well above the shuffled baseline. That shows the melody follows the word tones, as it does in real Cantopop, and that the timing and pitch steps are working.

`songs/` and `data/` are listed in `.gitignore`, so songs and lyrics are never pushed to GitHub. Use songs only for your own training, and don't redistribute them.

Aim for at least 100–200 songs before training. More songs means better learning of how melody and tones fit.

## Checking a GPU machine

`check_gpu.py` checks that the NVIDIA driver, PyTorch (CUDA build) and cuDNN work on a machine. It ends with exit code 0 when every check passes and 1 otherwise.

These steps install everything into a virtual environment (`.venv`) inside the project folder. They leave the PC's own Python, any installed packages and the NVIDIA driver alone, so they are safe to run on a shared PC such as a game room.

### 1. Check the driver

```bash
nvidia-smi
```

The header shows `CUDA Version: X.Y`. This is the newest CUDA version the driver supports, and it must be **12.8 or higher** for the `cu128` build below. RTX 50-series (Blackwell) GPUs require cu128 or newer, which needs driver 570+.
On a shared PC, ask the staff rather than updating the driver yourself.

### 2. Set up and run

The setup script does the following:
1. creates `.venv`, if it doesn't exist yet;
2. installs the CUDA build of PyTorch;
3. installs everything in `requirements.txt`;
4. runs `check_gpu.py --quick`.

It is safe to run again: the existing `.venv` is reused.

**Windows**
```bat
git clone https://github.com/wawong/Cantonese_lyrics_generator.git
cd Cantonese_lyrics_generator
setup.bat
.venv\Scripts\activate
```

**Linux**
```bash
git clone https://github.com/wawong/Cantonese_lyrics_generator.git
cd Cantonese_lyrics_generator
./setup.sh
source .venv/bin/activate
```

The default PyTorch build is `cu128`. To use a different one, set `TORCH_CUDA` before running the script: `set TORCH_CUDA=cu129` on Windows, or `TORCH_CUDA=cu129 ./setup.sh` on Linux.

To also test a large VRAM allocation and measure throughput, run `python check_gpu.py` without `--quick`.

Add the project's other libraries to `requirements.txt`. Do not put `torch` there, because the scripts install it from the CUDA index.

#### Offline install from a USB drive

PCs that wipe on reboot need about 3 GB downloaded on every visit. To avoid that, download the wheels once onto a USB drive.
Do this on a machine with the **same OS and Python version** as the target PC:

```bat
pip download torch torchaudio --index-url https://download.pytorch.org/whl/cu128 -d E:\wheels
pip download -r requirements.txt -d E:\wheels
```

Then install on the target PC without internet:

```bat
setup.bat E:\wheels
```
(On Linux: `./setup.sh /path/to/wheels`.)

To confirm the install by hand:
```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
# expect e.g.: 2.x.x+cu128 12.8 True
```

### 3. Clean up

The CUDA build of PyTorch takes about 3–4 GB, plus a similar amount of pip download cache.

**Windows**
```bat
deactivate
pip cache purge
cd ..
rmdir /s /q Cantonese_lyrics_generator
```

**Linux**
```bash
deactivate
pip cache purge
cd ..
rm -rf Cantonese_lyrics_generator
```

### Notes for shared PCs

- Do not `pip uninstall` anything outside the venv. Another user may depend on it.
- Do not save your GitHub credentials on the machine.
- Many game-room PCs restore themselves on reboot (e.g. Deep Freeze), so you may need to repeat the setup on each visit.

### Troubleshooting

| Failure | Likely cause / fix |
|---|---|
| `CUDA-enabled torch build` | You got a CPU-only build. Make sure the venv is active, then reinstall with `--index-url .../whl/cu128`. |
| `torch.cuda.is_available()` | The driver is too old for the torch CUDA version, or `CUDA_VISIBLE_DEVICES` hides the GPU. |
| `GPU arch supported by torch build` | The torch build is too old for the GPU. Use cu128 or newer for RTX 50-series. |
| `nvidia-smi found` | The NVIDIA driver is not installed or not on PATH. |
