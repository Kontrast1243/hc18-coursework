import math
import re
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw


class SingleImageTests(unittest.TestCase):
    def test_cli_measures_supplied_mask_and_saves_png(self):
        script = Path(__file__).resolve().parents[1] / "single_image.py"
        mask_radius = 50
        pixel_size = 0.2
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            frame = Image.new("L", (128, 128), 64)
            frame.save(folder / "frame.png")

            annotation = Image.new("L", frame.size)
            ImageDraw.Draw(annotation).circle((64, 64), 30, outline=255)
            annotation.save(folder / "frame_Annotation.png")

            mask = Image.new("L", frame.size)
            ImageDraw.Draw(mask).circle((64, 64), mask_radius, fill=255)
            mask.save(folder / "mask.png")

            result = subprocess.run(
                [sys.executable, str(script), "frame.png", "--mask", "mask.png",
                 "--pixel-size", str(pixel_size), "--data-dir", ".", "--output", "report.png"],
                cwd=folder, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            measurement = re.search(r"\bHC = ([0-9.]+) мм\b", result.stdout)
            self.assertIsNotNone(measurement, result.stdout)
            expected_mm = 2 * math.pi * mask_radius * pixel_size
            self.assertAlmostEqual(float(measurement[1]), expected_mm, delta=2 * math.pi * pixel_size)
            with Image.open(folder / "report.png") as report:
                self.assertEqual(report.format, "PNG")
                report.load()
