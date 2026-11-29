import math
import re
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw


def run_single_image(folder, image, *args):
    script = Path(__file__).resolve().parents[1] / "single_image.py"
    return subprocess.run(
        [sys.executable, str(script), image, "--data-dir", ".", "--output", "report.png", *args],
        cwd=folder, capture_output=True, text=True,
    )


class SingleImageTests(unittest.TestCase):
    def test_cli_measures_supplied_mask_and_saves_png(self):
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

            result = run_single_image(folder, "frame.png", "--mask", "mask.png",
                                      "--pixel-size", str(pixel_size))
            self.assertEqual(result.returncode, 0, result.stderr)
            measurement = re.search(r"\bHC = ([0-9.]+) мм\b", result.stdout)
            self.assertIsNotNone(measurement, result.stdout)
            expected_mm = 2 * math.pi * mask_radius * pixel_size
            self.assertAlmostEqual(float(measurement[1]), expected_mm, delta=2 * math.pi * pixel_size)
            with Image.open(folder / "report.png") as report:
                self.assertEqual(report.format, "PNG")
                report.load()

    def test_metadata_belongs_only_to_the_dataset_image(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "training_set").mkdir()
            (folder / "external").mkdir()
            name = "001_HC.png"
            frame = Image.new("L", (64, 64))
            frame.save(folder / "training_set" / name)
            frame.save(folder / "external" / name)
            mask = Image.new("L", frame.size)
            ImageDraw.Draw(mask).circle((32, 32), 20, fill=255)
            mask.save(folder / "mask.png")
            (folder / "training_set_pixel_size_and_HC.csv").write_text(
                "filename,pixel size(mm),head circumference (mm)\n001_HC.png,0.1,42.3\n"
            )

            for image in (name, folder / "training_set" / name):
                with self.subTest(image=image):
                    result = run_single_image(folder, image, "--mask", "mask.png")
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn("Эталон = 42.30 мм", result.stdout)

            external = folder / "external" / name
            result = run_single_image(folder, external, "--mask", "mask.png")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("--pixel-size", result.stderr)
            result = run_single_image(folder, external, "--mask", "mask.png", "--pixel-size", "0.2")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertNotIn("Эталон", result.stdout)

    def test_supplied_mask_can_be_measured_with_an_unusable_annotation(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            frame = Image.new("L", (64, 64))
            frame.save(folder / "frame.png")
            mask = Image.new("L", frame.size)
            ImageDraw.Draw(mask).circle((32, 32), 20, fill=255)
            mask.save(folder / "mask.png")
            annotation = folder / "frame_Annotation.png"
            for issue in ("size", "corrupt"):
                with self.subTest(issue=issue):
                    if issue == "size":
                        Image.new("L", (32, 32)).save(annotation)
                    else:
                        annotation.write_bytes(b"invalid PNG")
                    result = run_single_image(folder, "frame.png", "--mask", "mask.png",
                                              "--pixel-size", "0.2")
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn("HC =", result.stdout)
                    self.assertIn("Пропущена панель", result.stderr)
                    self.assertTrue((folder / "report.png").is_file())

                    result = run_single_image(folder, "frame.png", "--pixel-size", "0.2")
                    self.assertNotEqual(result.returncode, 0)
