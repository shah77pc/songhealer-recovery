"""Chart SongHealer's gate on deterministic, generated drum-like audio."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recovered_pipeline import intelligent_gate  # noqa: E402


def main():
    rate = 8000
    t = np.arange(rate * 2, dtype=np.float32) / rate
    rng = np.random.default_rng(17)
    before = (rng.normal(0, .002, len(t))).astype(np.float32)
    for start in (.20, 1.10):
        local = t - start
        active = (local >= 0) & (local < .25)
        before[active] += (.34 * np.exp(-15 * local[active])
                           * np.sin(2 * np.pi * 185 * local[active])).astype(np.float32)
    after = intelligent_gate(before, rate)

    frame = rate // 100
    def rms_db(audio):
        frames = audio.reshape(-1, frame)
        rms = np.sqrt(np.mean(frames ** 2, axis=1))
        return 20 * np.log10(np.maximum(rms, 1e-7))

    before_db, after_db = rms_db(before), rms_db(after)
    quiet = ((np.arange(len(before_db)) * frame / rate > .55)
             & (np.arange(len(before_db)) * frame / rate < .95))
    quiet_change = float(np.median(after_db[quiet] - before_db[quiet]))
    if not -16 < quiet_change < -12:
        raise AssertionError(f"Unexpected gate attenuation: {quiet_change:.1f} dB")

    width, height = 1200, 490
    left, right, top, bottom = 90, 32, 100, 75
    plot_width = width - left - right
    plot_height = height - top - bottom
    def line(values):
        points = []
        for i, value in enumerate(values):
            x = left + i / (len(values) - 1) * plot_width
            y = top + (0 - max(-80, min(0, value))) / 80 * plot_height
            points.append(f"{x:.1f},{y:.1f}")
        return " ".join(points)

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="#0d1117"/>',
             '<style>text{font-family:Arial,sans-serif;fill:#e6edf3} .muted{fill:#a9b6c4}</style>',
             '<text x="28" y="42" font-size="28" font-weight="700">Synthetic drum signal: envelope gate</text>',
             '<text class="muted" x="28" y="72" font-size="17">Deterministic noise and decaying tone bursts; 10 ms RMS windows</text>']
    for tick in (-80, -60, -40, -20, 0):
        y = top + (0 - tick) / 80 * plot_height
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" stroke="#30363d"/>')
        parts.append(f'<text class="muted" x="{left-12}" y="{y+5:.1f}" text-anchor="end" font-size="15">{tick}</text>')
    for second in (0, .5, 1, 1.5, 2):
        x = left + second / 2 * plot_width
        parts.append(f'<text class="muted" x="{x:.1f}" y="{height-bottom+25}" text-anchor="middle" font-size="15">{second:g}</text>')
    parts.append(f'<polyline fill="none" stroke="#5AA9E6" stroke-width="2.5" points="{line(before_db)}"/>')
    parts.append(f'<polyline fill="none" stroke="#E6A000" stroke-width="2.5" points="{line(after_db)}"/>')
    parts += ['<line x1="760" y1="43" x2="795" y2="43" stroke="#5AA9E6" stroke-width="3"/>',
              '<text x="804" y="49" font-size="16">Input</text>',
              '<line x1="900" y1="43" x2="935" y2="43" stroke="#E6A000" stroke-width="3"/>',
              '<text x="944" y="49" font-size="16">After gate</text>',
              f'<text class="muted" x="{width/2}" y="{height-12}" text-anchor="middle" font-size="17">Time (seconds)</text>',
              '<text class="muted" transform="translate(24,290) rotate(-90)" text-anchor="middle" font-size="17">RMS level (dBFS)</text>',
              '</svg>']
    output = Path(__file__).with_name("synthetic-gate-response.svg")
    output.write_text("\n".join(parts) + "\n", encoding="utf-8")
    print(output, "median quiet-region change", f"{quiet_change:.1f} dB")


if __name__ == "__main__":
    main()
