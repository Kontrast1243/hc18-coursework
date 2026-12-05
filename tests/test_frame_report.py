import csv
import json
import unittest
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import cv2
import numpy as np
from PIL import Image, ImageDraw

from postprocess_mask import dice_score, measure_frame, postprocess_mask
from read_data import fill_contour, read_gray


NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "compare_models.ipynb"


class FrameReportTests(unittest.TestCase):
    def test_segmentation_report_preserves_measurements_and_missed_frames(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            contour = Image.new("L", (80, 80))
            ImageDraw.Draw(contour).ellipse((16, 20, 64, 60), outline=255)
            contour.save(root / "annotation.png")
            mask = np.asarray(fill_contour(contour))
            probabilities = mask.astype(np.float32) / 255
            names = ["measured.png", "missing_annotation.png", "empty.png"]
            np.save(root / "measured.png.npy", probabilities)
            np.save(root / "missing_annotation.png.npy", probabilities)
            np.save(root / "empty.png.npy", np.zeros_like(probabilities))
            index = {name: dict(annotation_path="annotation.png", pixel_size_mm=0.2, hc_true_mm=28)
                     for name in names}
            index["missing_annotation.png"].update(annotation_path="missing.png", hc_true_mm=40)

            ns = dict(product=product, csv=csv, Path=Path, TemporaryDirectory=TemporaryDirectory,
                      np=np, cv2=cv2, postprocess_mask=postprocess_mask, measure_frame=measure_frame,
                      fill_contour=fill_contour, read_gray=read_gray, dice_score=dice_score,
                      index=index, DATA_DIR=root, result_root=root)
            cells = {c["id"]: c for c in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]}
            for key in ("frame-errors", "evaluation-files"):
                exec(compile("".join(cells[key]["source"]), key, "exec"), ns)
            report = ns["write_report"]("unet_base", "validation", "baseline", ns["BASELINE"], names, (root, {}))
            with report.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            report_mae, n_measured = ns["report_score"](report, names)
            ns["save_json"] = Mock()
            ns["GRID"] = [ns["BASELINE"], dict(ns["BASELINE"], min_area_px=80 * 80 + 1)]
            scores = ns["grid_scores"]("unet_base", names, (root, {}))

        self.assertEqual([row["filename"] for row in rows], names)
        measured, unannotated, empty = rows
        self.assertEqual([row["status"] for row in rows], ["ok", "ok", "empty_mask"])
        self.assertEqual(float(measured["dice"]), 1.0)
        ellipse, hc = measure_frame(mask, 0.2)
        self.assertAlmostEqual(float(measured["hc_pred_mm"]), hc)
        self.assertEqual((float(measured["axis1_px"]), float(measured["axis2_px"])), ellipse[1])
        self.assertAlmostEqual(float(measured["abs_error_mm"]), abs(hc - 28))
        self.assertEqual(unannotated["hc_pred_mm"], measured["hc_pred_mm"])
        self.assertEqual(unannotated["dice"], "")
        self.assertAlmostEqual(float(unannotated["abs_error_mm"]), abs(hc - 40))
        self.assertEqual(float(empty["dice"]), 0.0)
        self.assertEqual(empty["hc_pred_mm"], "")
        self.assertEqual(empty["abs_error_mm"], "")
        expected_mae = (abs(hc - 28) + abs(hc - 40)) / 2
        self.assertGreater(abs(hc - 40), 0.05 * 40)
        self.assertEqual(n_measured, 2)
        self.assertAlmostEqual(report_mae, expected_mae)
        self.assertAlmostEqual(scores[0]["mae_mm"], expected_mae)
        self.assertEqual(scores[0]["measured"], 2)
        self.assertEqual(scores[1], {"mae_mm": None, "measured": 0})
        self.assertEqual(ns["best_grid_index"](scores), 0)
        self.assertIsNone(ns["best_grid_index"]([scores[1]]))
