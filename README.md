# SongHealer Recovery

A reconstructed command line audio remix pipeline. It accepts four pre-separated WAV stems, applies an envelope-following gate to the drum and bass stems, raises or lowers the backing, and writes a peak-limited 24-bit WAV. It can also call Demucs to separate a whole song first.

This repository is a partial recovery of an earlier SongHealer project. The gate and Demucs runner were reconstructed from surviving pipeline excerpts; the remix and CLI were rebuilt around them. Peak normalization is a reconstruction choice. The original web frontend, API, and deployment files are not present.

## Pipeline

| Step | Implementation | Output |
| :--- | :--- | :--- |
| Input | `heal.py` reads four WAV stems or asks Demucs to separate a whole song. | Aligned `drums`, `bass`, `other`, and `vocals` arrays. |
| Gate | `intelligent_gate` estimates each drum and bass stem's envelope and noise floor. A hysteresis gate attenuates gaps and smooths transitions. | Gated drums and bass. |
| Remix | The gated stems and `other` form the backing. A gain in decibels adjusts it beneath the vocals. | Floating point mix. |
| Export | A peak check scales down the mix if needed. SoundFile writes 24-bit PCM. | New WAV file. |

The gate does not fully silence gaps: it applies a -14 dB floor, then smooths the gain over roughly 15 ms. Demucs runs on CUDA when PyTorch reports an available GPU, otherwise on CPU with short segments. Model choice is fixed to `htdemucs`.

## Install

Use a Python environment with the packages in `requirements.txt`. Demucs is needed only for whole-song input; pre-separated stems use NumPy and SoundFile.

```powershell
python -m pip install numpy soundfile
```

For whole-song separation, install Demucs and make FFmpeg available on `PATH` or set `FFMPEG_BINARY` to its executable. Demucs model files are downloaded by that package when needed; none are included here.

## Run

Put `drums.wav`, `bass.wav`, `other.wav`, and `vocals.wav` in one directory. They must have matching sample rates, lengths, and channel counts.

```powershell
python heal.py --stems path/to/stems --output healed.wav
python heal.py --input path/to/song.mp3 --output healed.wav
```

The default backing gain is +6 dB. Use `--backing-db` to choose a value from -60 to +24. The output must be a new `.wav` file.

## Verify

```powershell
python -m unittest discover -s .
```

The included test uses synthetic stems to check the CLI output format, dimensions, and peak limit. Audio quality and whole-song Demucs behavior require listening and a separate environment with model weights. The reconstructed pipeline has no recovered frontend, API, preset management, or deployment system. It also does not measure perceptual restoration or guarantee that gating improves every source. Use audio you are permitted to process.
