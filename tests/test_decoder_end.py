import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from pushup_counter.count_pushups import frames


@unittest.skipUnless(shutil.which("ffmpeg"), "requires ffmpeg")
class FinalFrameTest(unittest.TestCase):
    def test_retains_a_real_terminal_frame_for_opted_in_pose_sampling(self):
        # At 30 Hz the 31st image starts exactly at the ninth 8 Hz sample.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "endpoint.mkv"
            dark = bytes(16 * 16 * 3)
            light = bytes([255]) * len(dark)
            subprocess.run(
                ["ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                 "-s", "16x16", "-r", "30", "-i", "-", "-c:v", "ffv1", str(path)],
                input=dark * 30 + light, check=True,
            )
            ordinary = list(frames(path))
            retained = list(frames(path, include_last_frame=True))
            self.assertEqual(len(ordinary), 8)
            self.assertEqual(ordinary, retained[:-1])
            self.assertLess(max(ordinary[-1]), 8)
            self.assertGreater(min(retained[-1]), 245)
