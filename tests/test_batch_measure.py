import csv
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw

from batch_measure import run_batch


class BatchMeasureTests(unittest.TestCase):
    def test_invalid_masks_directory_preserves_previous_report(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            split = root / "split.txt"
            split.write_text("frame.png\n")
            (root / "frame_index.csv").write_text("filename,image_path,annotation_path,pixel_size_mm,hc_true_mm\n")
            output = root / "results.csv"
            previous = b"filename,status\nold.png,ok\n"
            output.write_bytes(previous)
            for invalid_path in (root / "missing", output):
                with self.subTest(path=invalid_path), self.assertRaisesRegex(ValueError, "--masks-dir"):
                    run_batch(root, split, invalid_path, output)
                self.assertEqual(output.read_bytes(), previous)

    def test_csv_preserves_failed_frames_and_measures_external_masks(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            masks = root / "masks"
            masks.mkdir()
            names = ["empty.png", "missing.png", "circle.png", "close.png", "unlabeled.png"]
            split = root / "split.txt"
            split.write_text("\n".join(names))
            frame = Image.new("L", (128, 128))
            frame.save(masks / names[0])
            circle = frame.copy()
            ImageDraw.Draw(circle).circle((64, 64), 40, fill=255)
            for name in names[2:]:
                circle.save(masks / name)
            annotation = frame.copy()
            ImageDraw.Draw(annotation).circle((64, 64), 25, outline=255)
            annotation.save(root / "annotation.png")
            with (root / "frame_index.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["filename", "image_path", "annotation_path", "pixel_size_mm", "hc_true_mm"])
                for name, reference in zip(names, [60, 60, 60, 50, ""], strict=True):
                    frame.save(root / name)
                    writer.writerow([name, name, "annotation.png", 0.2, reference])

            output = root / "results.csv"
            run_batch(root, split, masks, output)
            with output.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([row["filename"] for row in rows], names)
            self.assertEqual([row["status"] for row in rows], ["empty_mask", "mask_error", "ok", "ok", "ok"])
            for row in rows[:2]:
                self.assertTrue(row["detail"])
                self.assertEqual(float(row["penalized_hc_error_pct"]), 5.0)
                self.assertEqual(float(row["hc_true_mm"]), 60)
                self.assertEqual(float(row["pixel_size_mm"]), 0.2)
                for key in ("hc_pred_mm", "error_mm", "abs_error_mm", "major_axis_px", "minor_axis_px"):
                    self.assertEqual(row[key], "")
            self.assertEqual(float(rows[0]["dice"]), 0)
            self.assertEqual(rows[1]["dice"], "")
            measured = rows[2]
            self.assertEqual(measured["mask_source"], "external")
            self.assertLess(float(measured["iou"]), float(measured["dice"]))
            self.assertLess(float(measured["dice"]), 1)
            for key in ("major_axis_px", "minor_axis_px"):
                self.assertAlmostEqual(float(measured[key]), 80, delta=2)
            hc = float(measured["hc_pred_mm"])
            self.assertAlmostEqual(hc, 2 * math.pi * 40 * 0.2, delta=1)
            self.assertAlmostEqual(float(measured["error_mm"]), hc - 60)
            self.assertAlmostEqual(float(measured["abs_error_mm"]), abs(hc - 60))

            self.assertGreater(abs(hc - 60) / 60, 0.05)
            self.assertEqual(float(measured["penalized_hc_error_pct"]), 5.0)
            expected_pct = 100 * abs(hc - 50) / 50
            self.assertLess(expected_pct, 5.0)
            self.assertAlmostEqual(float(rows[3]["penalized_hc_error_pct"]), expected_pct)
            self.assertEqual(float(rows[4]["hc_pred_mm"]), hc)
            self.assertEqual(rows[4]["penalized_hc_error_pct"], "")
