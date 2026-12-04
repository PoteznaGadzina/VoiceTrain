# VoiceTrain

Real-time acoustic voice training and feedback studio for **Windows** and **Chromebook (ChromeOS Linux)**.

## Features
- **Live Acoustic Feedback**: Real-time spectrogram, F1/F2/F3 formants, YIN pitch contour with harmonic refinement, spectral brightness (`voiced` and `whole_speech` modes), vocal weight (`H1-H2` / `H1*-H2*`), breathiness/HNR, CPP, and 2D resonance-vs-pitch scatter tracking.
- **Calibration & Target Profiles**: Guided vowel (`/a/`, `/i/`, `/u/`) and speaking calibration wizard, per-microphone baseline profile auto-switching, and customizable target profiles.
- **Practice Drills & Pitch Pipe**: Target-hold, SOVT, vowel sweep, and decoupling drills; interactive pitch pipe (`pulse`, `hold`, `drone`, `glide`), reading prompts, and echo practice.
- **Recordings Library & A/B Comparison**: Time-stretched scrubbing/looping playback, manual/DTW alignment, formant/vowel trajectory inspection, trends, and zip backup/restore.

## Download & Install
Download prebuilt installers from the **[GitHub Releases](https://github.com/PoteznaGadzina/VoiceTrain/releases)** page:

- **Windows 10 / 11 (x64)**: Run `VoiceTrain.exe`
- **Chromebook (Intel/AMD & ARM64)**: Double-click `voicetrain_1.0.0_all.deb` in the ChromeOS Files app → **Install with Linux** (or use `VoiceTrain-Chromebook.tar.gz`). See [docs/CHROMEBOOK.md](docs/CHROMEBOOK.md) for microphone setup and troubleshooting.

## Run from Source
```bash
pip install -r app/requirements.txt
python app/main.py
```

## Run Tests
```bash
python -m pytest tests
```
