import csv
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image

from build_index import METADATA_COLUMNS, METADATA_FILE
from evaluate_hc import fit_ellipse
from hc_metrics import calculate_circumference_mm


class EvaluateHCTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.data_dir = Path(temporary.name)
        self.images = self.data_dir / "training_set"
        self.images.mkdir()
        self.filename = "001_HC.png"
        line = np.zeros((100, 160), dtype=np.uint8)
        cv2.ellipse(line, (70, 50), (45, 30), 0, 0, 360, 255, 1)
        annotation = Image.fromarray(line[:, 48:])
        self.annotation_path = self.images / "001_HC_Annotation.png"
        annotation.save(self.annotation_path)
        self.size = annotation.size

        pixel_size = 0.2
        reference = calculate_circumference_mm(fit_ellipse(annotation), pixel_size)
        with (self.data_dir / METADATA_FILE).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(METADATA_COLUMNS)
            writer.writerow([self.filename, pixel_size, reference])

    def run_cli(self, *args):
        script = Path(__file__).resolve().parents[1] / "evaluate_hc.py"
        return subprocess.run([sys.executable, str(script), "--data-dir", str(self.data_dir), *args],
                              capture_output=True, text=True)

    def test_annotation_only_measurement_with_bom_and_zero_error(self):
        result = self.run_cli("--filename", self.filename)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("MAE: 0.000 мм", result.stdout)
        self.assertIn(f"Снимок с максимальной ошибкой: {self.filename}", result.stdout)

    def test_missing_filename_and_unmeasurable_annotation_fail(self):
        for flags in ([], ["--check-padding"]):
            with self.subTest(flags=flags):
                result = self.run_cli("--filename", "typo.png", *flags)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("typo.png", result.stderr)

        Image.new("L", self.size).save(self.annotation_path)
        result = self.run_cli("--filename", self.filename)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Не удалось обработать ни одного снимка", result.stdout)

    def test_padding_preserves_hc_for_clipped_frame(self):
        Image.new("L", self.size).save(self.images / self.filename)
        result = self.run_cli("--filename", self.filename, "--check-padding")
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        self.assertIn("Проверено кадров: 1. Ошибок: 0.", result.stdout)
