from pathlib import Path
import sys

import numpy as np


def resolve_ffmpeg():
    import os
    import shutil
    configured = os.environ.get("FFMPEG_BINARY")
    if configured:
        executable = shutil.which(configured)
        if executable:
            return executable
        raise RuntimeError("FFMPEG_BINARY does not point to an executable.")
    executable = shutil.which("ffmpeg")
    if executable:
        return executable
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError as error:
        raise RuntimeError("FFmpeg is missing. Install imageio-ffmpeg with: python -m pip install imageio-ffmpeg") from error


def _sh(cmd, progress=None, **k):
    import subprocess
    if cmd and cmd[0] == "ffmpeg":
        cmd = [resolve_ffmpeg(), *cmd[1:]]
    # Demucs emits UTF-8 progress characters. Windows may otherwise decode the
    # merged stream with the active ``charmap`` codec and abort the job midway.
    stream_options = {"text": True, "encoding": "utf-8", "errors": "replace"}
    if progress is None:
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           **stream_options, **k)
        if r.returncode:
            raise RuntimeError((r.stdout or "")[-3000:])
        return r.stdout

    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         bufsize=1, **stream_options, **k)
    lines = []
    while True:
        line = p.stdout.readline()
        if not line and p.poll() is not None:
            break
        if line:
            clean_line = line.strip()
            if clean_line:
                progress(clean_line)
                lines.append(line)
    rc = p.wait()
    if rc != 0:
        output = "".join(lines)[-2000:]
        raise RuntimeError(f"Command failed with exit code {rc}\n{output}")
    return "".join(lines)



def intelligent_gate(a: np.ndarray, sr: int) -> np.ndarray:
    """Envelope-following gate: keep audio wherever it's genuinely audible; release only
    when the note decays to the stem's own noise floor. Sustained/loud notes never ducked.
    """
    mono = a.mean(1) if a.ndim > 1 else a
    win = int(0.010 * sr)
    k = np.ones(win) / win
    env = np.sqrt(np.convolve(mono ** 2, k, mode="same")) + 1e-9
    env_db = 20 * np.log10(env / (np.max(env) + 1e-9))
    floor_db = np.percentile(env_db, 20)      # learn the stem's noise floor
    open_db = floor_db + 12.0                 # open clearly above the floor
    close_db = floor_db + 4.0                 # hysteresis: stay open until near floor
    gain_floor = 10 ** (-14 / 20)             # gaps attenuate to -14 dB (never hard-silent)
    g = np.empty(len(mono), dtype=np.float32)
    state = False
    for i in range(len(mono)):
        if not state and env_db[i] >= open_db:
            state = True
        elif state and env_db[i] < close_db:
            state = False
        g[i] = 1.0 if state else gain_floor
    sm = int(0.015 * sr)                       # click-free attack/release (~15 ms)
    kk = np.hanning(sm * 2 + 1)
    kk /= kk.sum()
    g = np.clip(np.convolve(g, kk, mode="same"), gain_floor, 1.0)
    return (a * g[:, None]).astype(np.float32) if a.ndim > 1 else (a * g).astype(np.float32)


def run_demucs(src_wav: Path, out_dir: Path, python_exe: str = sys.executable, progress=None) -> Path:
    """Separate into 4 stems on CPU or GPU (if CUDA is available). Returns the stem directory.

    Low-memory mode: ``--segment`` processes the track in short chunks so peak RAM stays
    small (fits constrained containers), and a single thread avoids parallel copies.
    ``DEMUCS_SEGMENT`` (seconds) is tunable via env; smaller = less RAM, a bit slower.
    """
    import os
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if progress is not None:
        progress(f"Demucs device: {torch.cuda.get_device_name() if device == 'cuda' else 'CPU'} ({device})")
    segment = os.environ.get("DEMUCS_SEGMENT", "7")
    cmd = [python_exe, "-m", "demucs", "-n", "htdemucs", "-d", device]
    if device == "cpu":
        cmd.extend(["--segment", str(segment), "-j", "1"])
    cmd.extend(["-o", str(out_dir), str(src_wav)])
    
    _sh(cmd, progress=progress)
    return out_dir / "htdemucs" / src_wav.stem


