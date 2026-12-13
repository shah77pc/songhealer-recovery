"""Small end-to-end CLI check using generated audio, not copyrighted media."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import soundfile as sf


class HealCliTests(unittest.TestCase):
    def test_synthetic_stems_write_peak_limited_pcm24(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            stems = root / "stems"
            stems.mkdir()
            sample_rate = 8000
            time = np.arange(sample_rate // 4, dtype=np.float32) / sample_rate
            tone = np.sin(2 * np.pi * 220 * time).astype(np.float32)
            for name, scale in (("drums", 0.4), ("bass", 0.4),
                                ("other", 0.2), ("vocals", 0.8)):
                sf.write(stems / f"{name}.wav", tone * scale, sample_rate)
            output = root / "mixed.wav"
            completed = subprocess.run(
                [sys.executable, str(Path(__file__).with_name("heal.py")),
                 "--stems", str(stems), "--output", str(output)],
                capture_output=True, text=True, timeout=20,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            info = sf.info(output)
            self.assertEqual((info.samplerate, info.channels, info.subtype),
                             (sample_rate, 1, "PCM_24"))
            samples, _ = sf.read(output, dtype="float32")
            self.assertEqual(len(samples), len(time))
            self.assertTrue(np.all(np.isfinite(samples)))
            self.assertLessEqual(np.max(np.abs(samples)), 0.9991)


if __name__ == "__main__":
    unittest.main()
