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

   Optionally add **`info.txt`** for credits that the lyrics file doesn't have:
   ```
   singer: 陳奕迅
   album: Shall We Dance? Shall We Talk!
   year: 2000
   ```
   Keys: `title`, `singer`, `composer`, `lyricist`, `arranger`, `producer`, `album`, `year`, `notes`. Chinese labels such as `主唱` `曲` `詞` `專輯` also work.
   For several names in one role, separate them with `/` or `、`.

2. The database is **`lyrics.db.enc`** in the repo folder. It's encrypted with your password and committed to GitHub; see [Encrypted database](#encrypted-database).
   The first run asks you to choose a password. After that, each run asks for it unless you let a computer remember it.
   To use a different file, pass `--db PATH` or set `LYRICS_DB`.
   - **Relative paths count from the repo folder**, not from the directory you run the command in.
   - A path ending in `.enc` is encrypted; any other path, such as `data/lyrics.db`, is a plain SQLite file.

3. **On the PC that has the `songs/` folder** (no GPU needed), register the songs:
   ```bash
   TORCH_CUDA=none ./setup.sh        # Windows: set TORCH_CUDA=none  then  setup.bat
   source .venv/bin/activate         # Windows: .venv\Scripts\activate
   python prepare_data.py --stage register
   git add lyrics.db.enc audio/
   git commit -m "Add songs"
   git push
   ```
   `TORCH_CUDA=none` installs only `cryptography`, `keyring` and `imageio-ffmpeg` (a few MB, no PyTorch).
   `register` saves the lyrics and credits to `lyrics.db.enc`. It also saves each song's audio, encrypted, as `audio/<song>.enc`:
   - for a video file, the soundtrack is copied out losslessly and the video dropped;
   - audio files are stored as they are.

4. **On the GPU PC**, which needs only the repo and not `songs/`:
   ```bat
   git pull
   setup.bat
   python prepare_data.py
   python tone_stats.py
   python train.py
   ```
   `prepare_data.py` takes the song list and lyrics from the database and decrypts the audio as it goes. It runs these stages, and each one skips work that's already done, so you can stop it and start it again:

   | Stage | What it does | Approx. time per song (RTX 5080) |
   |---|---|---|
   | `register` | Saves the song, lyrics, credits and encrypted audio. Runs only where `songs/` exists. | ~1 s |
   | `convert` | Decrypts the audio and decodes it to WAV with ffmpeg. ffmpeg comes from the `imageio-ffmpeg` package, so nothing extra needs installing. | ~2 s |
   | `separate` | Separates the vocals with Demucs | ~10 s |
   | `asr` | Times each sung character with Whisper large-v3 | ~30–60 s |
   | `extract` | Gets the pitch track with torchcrepe, matches the lyrics to the timings, and saves each sung character to the database | ~5 s |

   The first run also downloads the models: about 3 GB for Whisper and 80 MB for Demucs.

   After `extract`, the database holds the Whisper output and the pitch track. You can then delete `data/cache/`, or lose it when the PC resets, without redoing any GPU work.
   If you **edit a `lyrics.txt`**, the next run notices the change and re-matches that song from the database, without the GPU.

5. Check quality with `tone_stats.py`.
   - Each song's **match** % is how much of its lyrics was matched to the singing. Below 50% usually means the `.txt` file doesn't match the recording.
   - The overall **fit** should be clearly above the shuffled baseline shown next to it. Fit is the share of neighbouring notes where the melody and the word tones don't move in opposite directions (pairs across a rest are skipped). For example, the test song scores 83% against 72%. That shows the melody follows the word tones, as it does in real Cantopop, and that the timing and pitch steps are working.
   - **agree** is stricter (melody and tones must move exactly the same way), so it's always lower.

   **How timing works:** Whisper gives each character a rough time. `extract` then finds the actual sung notes in the pitch track and snaps each character onto them, in order. A character can be held over several notes, and several characters can share one long note. This also finds the **rests** between musical phrases, which the training prompt marks.
   Re-running `python prepare_data.py --stage extract --force` re-times every song from the database, with no GPU needed.

`songs/`, `data/`, `models/` and plain `*.db` files are listed in `.gitignore`, so the original song files, the working cache and trained models are never pushed to GitHub. Only the encrypted `lyrics.db.enc` and `audio/*.enc` are committed. Use songs only for your own training, and don't redistribute them.

## Moving the database between PCs without a login

When you can't push from the GPU PC (no GitHub login, no USB), send the encrypted database through tmpfiles.org. It's anonymous, and the file expires after 60 minutes:

```bat
python share_db.py
```
On the GPU PC, this prints a short **code**, such as `w3AyC0JwXDv1`. Then on your own PC:
```bash
python fetch_db.py w3AyC0JwXDv1
git add lyrics.db.enc && git commit -m "Database from GPU PC" && git push
```
`fetch_db.py` checks that the download opens with your password before replacing anything, and it keeps the previous database as `lyrics.db.enc.bak-<time>`. It also accepts the whole link, even with typos, like `https//tmpfiles/org/<code>/lyrics.db.enc`.

## Encrypted database

`lyrics.db.enc` and `audio/*.enc` are safe to commit to this public repo. Without the password, nothing in them can be read: not the lyrics, the credits, the audio, or even the song names.

The audio files are encrypted with a random key stored *inside* the database, so the password protects them too. Changing the password re-encrypts only `lyrics.db.enc`; the audio files stay as they are. Audio files are about 3–4 MB per song and are added to Git once, since they rarely change.

**How it works**
- The SQLite database is compressed, then encrypted with **AES-256-GCM**. The key is made from your password with **scrypt** (about 0.5 s per unlock), so each password guess is slow for an attacker too.
- Any change to the file is detected; a damaged or tampered file won't open.
- The database is decrypted **into memory only**; a readable copy is never written to disk.
- Every save re-encrypts the whole file. A run that changes nothing leaves the file byte-for-byte identical, so Git shows no change.

**Remembering the password**
After you enter the password correctly, you're asked whether to remember it on that computer. What's stored is the derived key, not the password itself:
- in Windows Credential Manager (or the OS keychain on Mac and Linux);
- otherwise in `~/.cantonese_lyrics/keys.json`.

**On a shared PC such as a game room, answer no,** or run `python songdb.py forget-password` before you leave. Anyone using that Windows account could otherwise open the database until the PC resets.

For scripts with no terminal to type into, you can set the `LYRICS_DB_PASSWORD` environment variable instead.

**Commands**
```bat
python songdb.py forget-password      # remove the remembered key from this computer
python songdb.py change-password      # re-encrypt with a new password
python songdb.py import-plain data/lyrics.db   # move an unencrypted database into lyrics.db.enc
```

**Things to know**
- **Choose a strong password**: at least 12 characters, ideally 4–5 random words. Anyone can download the file and try passwords offline, as many times as they like. scrypt slows each guess down, but a weak password will still fall.
- **There's no recovery.** If you forget the password, the data is gone. Keep it in a password manager.
- **Git history keeps every version.** `change-password` protects only future commits; old versions still open with the old password. If a password leaks, assume everything committed under it is readable.
- **The repo grows by the whole file on every commit,** because encrypted files can't be stored as small differences. Commit `lyrics.db.enc` at milestones, not after every run.
- **Size:** about 45 KB per song compressed, or roughly 10–15 MB for 200 songs; most of it is the pitch track. GitHub warns about files over 50 MB and rejects files over 100 MB.
- **Edit on one computer at a time.** If two computers both change the file, Git can't merge it, and you'll have to keep one version.
- Requires Python 3.11 or newer.

## The database

| Table | Holds |
|---|---|
| `songs` | Title, album, year, source file and its SHA-256, duration, raw lyrics, `excluded` flag |
| `people`, `credits` | Singers, composers, lyricists, arrangers and producers. Each person appears once, however many songs they're credited on. |
| `alignments` | Per song: match %, the Whisper output, and the pitch track (10 ms frames) |
| `phrases`, `syllables` | Each sung character: Jyutping, tone, 0243 level, start/end time, MIDI pitch |
| `training_runs`, `training_run_songs` | Each training run: settings, scores, output folder, and which songs were used for training and validation |

Credits are filled in automatically from the lyrics header and `info.txt`. Names in `info.txt` replace existing ones; the lyrics header only fills roles that are still empty. To browse or edit, use `songdb.py`:

```bat
python songdb.py list
python songdb.py show king_of_karaoke --phrases
python songdb.py set king_of_karaoke singer=陳奕迅 year=2000
python songdb.py set king_of_karaoke excluded=1      # leave a bad song out of training
python songdb.py people --role lyricist
python songdb.py person 林夕
python songdb.py runs
```

You can also open the file with any SQLite tool, such as DB Browser for SQLite.

## Training

```bat
python train.py --dry-run                 # show the dataset, no GPU needed
python train.py --notes "first 120 songs"
```

`train.py` always retrains from scratch using everything currently in the database. It:
1. takes songs that aren't excluded and have a match of at least `--min-match` (default 0.5);
2. holds out about 10% of songs for validation;
3. fine-tunes a LoRA adapter on `Qwen/Qwen2.5-3B` (about 6 GB download on first use);
4. writes lyrics for the held-out melodies and scores them.

Each training example is one sung phrase. The prompt gives:
- the previous line of lyrics;
- the number of notes;
- each note's pitch (`音高`) and its step from the previous note (`走向`);
- rests between musical phrases (`|`), where the tone rule doesn't apply;
- each note's length (`時值`: short, medium or long).

The model learns to write one character per note.

Scores are stored in `training_runs` and listed by `python songdb.py runs`:
- `length_match`: share of generated lines with exactly one character per note.
- `length_match`: share of generated lines with exactly one character per note. Generation is constrained to allow only single-character tokens for each note, then end the line (`lyricsgen/constrained.py`), so this is always 1.0.
- `tone_fit`: how often the generated lyrics' 0243 tones don't move against the melody, skipping pairs across rests. This is the main score.
- `tone_fit_ref`: the same score for the real lyrics, which is the target to reach.
- `tone_fit_raw`: the same as `tone_fit`, but generated **without tone steering**. This shows what the model has learned on its own.

**Tone steering** (`--tone-weight`, default 1.0; 0 turns it off): while generating, each candidate character's score is adjusted by how its 0243 tone moves compared with the melody. Moving against the melody gets a strong penalty, moving with it a small bonus, and oblique motion nothing. Nothing is steered across a rest. `samples.txt` shows the real, raw and steered lines side by side.
- `tone_agreement` / `tone_agreement_ref`: stricter versions (tones must move exactly with the melody).

The adapter, `samples.txt` (real lyrics next to generated ones) and `run.json` are saved in `models/run_<timestamp>/`.

The sample lines are also stored in the database (`training_samples`), so they travel with `share_db.py`. To view them:
```bat
python songdb.py show-run 7
```
This shows the melody's steps and the real, raw and steered lines. Under each line are the characters' 0243 levels, with an `x` wherever a tone moves against the melody.

Aim for at least 100–200 songs before training expecting useful results. With a handful of songs, a run only proves the pipeline works.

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
