"""Reconstructed SongHealer command-line entry point."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from recovered_pipeline import _sh, intelligent_gate, run_demucs


def remix(stem_directory, backing_db):
    stems = {}
    rates = set()
    for name in ("drums", "bass", "other", "vocals"):
        audio, sample_rate = sf.read(stem_directory / f"{name}.wav", always_2d=True, dtype="float32")
        rates.add(sample_rate)
        stems[name] = audio
    if len(rates) != 1 or len({audio.shape for audio in stems.values()}) != 1:
        raise ValueError("The four stems must have the same sample rate, length, and channel count.")
    sample_rate = rates.pop()
    if len(stems["vocals"]) < 2 * int(0.015 * sample_rate) + 1:
        raise ValueError("The stems are too short for the recovered gate.")
    backing = intelligent_gate(stems["drums"], sample_rate)
    backing += intelligent_gate(stems["bass"], sample_rate) + stems["other"]
    mixed = stems["vocals"] + 10 ** (backing_db / 20) * backing
    peak = float(np.max(np.abs(mixed)))
    if peak > 0.999:
        mixed *= 0.999 / peak
    return mixed, sample_rate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input", type=Path, help="Song to separate with Demucs")
    inputs.add_argument("--stems", type=Path, help="Directory with four pre-separated WAV files")
    parser.add_argument("--output", type=Path, required=True, help="New output WAV file")
    parser.add_argument("--backing-db", type=float, default=6.0)
    args = parser.parse_args()
    if args.output.suffix.lower() != ".wav" or args.output.exists():
        parser.error("--output must be a new .wav file")
    if not np.isfinite(args.backing_db) or not -60 <= args.backing_db <= 24:
        parser.error("--backing-db must be finite and between -60 and 24")
    if args.input:
        import importlib.util
        if importlib.util.find_spec("demucs") is None:
            parser.error("Demucs is missing from this Python environment. Install it with: python -m pip install demucs; or use --stems with four existing WAV stems.")
    with TemporaryDirectory(prefix="songhealer-") as temporary:
        directory = args.stems
        if args.input:
            wav = Path(temporary) / "source.wav"
            _sh(["ffmpeg", "-nostdin", "-i", str(args.input.resolve()), "-vn", "-ac", "2",
                 "-ar", "44100", "-c:a", "pcm_s16le", str(wav)])
            directory = run_demucs(wav, Path(temporary), progress=print)
        mixed, rate = remix(directory, args.backing_db)
        with args.output.open("xb") as output:
            sf.write(output, mixed, rate, format="WAV", subtype="PCM_24")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
