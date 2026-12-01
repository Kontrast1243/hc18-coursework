import csv
import json
import time
import unittest
from functools import partial
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import cv2
import numpy as np
from PIL import Image, ImageDraw

from read_data import fill_contour, pad_image, pad_pair, read_gray

TRAINING_INSTALLED = all(find_spec(name) is not None for name in ("torch", "segmentation_models_pytorch"))
if TRAINING_INSTALLED:
    import torch

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "compare_models.ipynb"


@unittest.skipUnless(TRAINING_INSTALLED, "Для тестов обучения нужны пакеты группы train из config.yaml")
class TrainingTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.sides = (3, 5, 7)
        index = {}
        for number, side in enumerate(self.sides * 2, start=1):
            name = f"{number:03d}_HC.png"
            annotation = f"{number:03d}_HC_Annotation.png"
            Image.new("L", (16, 12), color=number).save(self.root / name)
            outline = Image.new("L", (16, 12))
            ImageDraw.Draw(outline).rectangle((2, 2, 2 + side - 1, 2 + side - 1), outline=255)
            outline.save(self.root / annotation)
            index[name] = dict(image_path=name, annotation_path=annotation, group=f"{number:03d}",
                               pixel_size_mm=0.2, hc_true_mm=8.0)
        names = list(index)
        plans = {"unet_base": {"arch": "Unet", "task": "seg", "augmented": False},
                 "unet_aug": {"arch": "Unet", "task": "seg", "augmented": True},
                 "resnet18_reg": {"arch": "ResNet18", "task": "reg", "augmented": False}}
        self.ns = dict(csv=csv, json=json, time=time, np=np, Path=Path, torch=torch,
                       cv2=cv2, Image=Image, show_examples=False,
                       index=index, DATA_DIR=self.root, run_root=self.root / "runs", result_root=self.root / "results",
                       epochs=2, seed=42, batch_size=2, smoke=True, device=torch.device("cpu"),
                       plans=plans, train_names=names[:3], val_names=names[3:],
                       read_gray=read_gray, fill_contour=fill_contour,
                       pad_pair=partial(pad_pair, target_size=(32, 32)),
                       pad_image=partial(pad_image, target_size=(32, 32)))
        cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
        by_id = {cell["id"]: cell for cell in cells}
        for key in ("augmentation", "training-data", "model-factory", "epoch-steps", "train-run",
                    "predict-cache", "frame-errors", "evaluation-files"):
            exec(compile("".join(by_id[key]["source"]), f"{NOTEBOOK.name}#{key}", "exec"), self.ns)
        for name in plans:
            (self.ns["run_root"] / name).mkdir(parents=True)
        self.output = self.ns["run_root"] / "unet_base"

    @staticmethod
    def model():
        model = torch.nn.Conv2d(1, 1, kernel_size=1)
        with torch.no_grad():
            model.weight.zero_()
            model.bias.fill_(2.0)
        return model

    def test_partial_batches_cropped_dice_and_earliest_best(self):
        model = self.model()
        batches = []

        def record_batch(layer, inputs):
            ids = (inputs[0][:, 0, 16, 16] * 255).round().int().tolist()
            batches.append((layer.training, torch.is_grad_enabled(), ids))

        model.register_forward_pre_hook(record_batch)
        self.ns["build_model"] = lambda arch: model
        self.ns["train_run"]("unet_base")
        for training, expected_ids in ((True, [1, 2, 3]), (False, [4, 5, 6])):
            ids = [i for mode, grad, batch in batches if mode == training for i in batch]
            self.assertCountEqual(ids, expected_ids * 2)
        self.assertTrue(all(grad == mode for mode, grad, _ in batches))
        expected_dice = sum(2 * side**2 / (16 * 12 + side**2) for side in self.sides) / 3
        with (self.output / "history.csv").open(newline="") as stream:
            history = list(csv.DictReader(stream))
        self.assertEqual([int(row["epoch"]) for row in history], [1, 2])
        for row in history:
            self.assertAlmostEqual(float(row["val_dice"]), expected_dice, places=6)
        best = torch.load(self.output / "best.pt", map_location="cpu", weights_only=True)
        self.assertEqual(best["epoch"], 1)
        self.assertAlmostEqual(best["val_dice"], expected_dice, places=6)
        self.assertLess(best["model_state_dict"]["bias"].item(), 2.0)

    def test_seeded_initial_weights_and_retraining(self):
        starting_weights = []

        def build_model(arch):
            model = torch.nn.Conv2d(1, 1, kernel_size=1)
            starting_weights.append(model.weight.detach().clone())
            return model

        self.ns["build_model"] = build_model
        for name in ("unet_base", "unet_aug"):
            self.ns["train_run"](name)
        self.assertTrue(torch.equal(starting_weights[0], starting_weights[1]))
        self.assertFalse((self.ns["run_root"] / "initial_states").exists())
        self.ns["epochs"] = 1
        self.ns["train_run"]("unet_base")
        self.assertEqual(len(starting_weights), 3)
        self.assertTrue(torch.equal(starting_weights[0], starting_weights[2]))
        self.assertEqual(json.loads((self.output / "config.json").read_text())["epochs"], 1)
        with (self.output / "history.csv").open(newline="") as stream:
            self.assertEqual([row["epoch"] for row in csv.DictReader(stream)], ["1"])
        self.assertEqual(json.loads((self.output / "done.json").read_text())["best_epoch"], 1)

    def test_failed_rerun_invalidates_old_results_and_allows_restart(self):
        self.ns["epochs"] = 1
        self.ns["build_model"] = lambda arch: self.model()
        self.ns["train_run"]("unet_base")
        results = self.ns["result_root"]
        old_outputs = [
            self.output / "predictions" / "validation" / "001_HC.png.npy",
            results / "validation" / "unet_base__baseline.csv",
            results / "selection.json",
        ]
        other_report = results / "validation" / "unet_aug__baseline.csv"
        for path in [*old_outputs, other_report]:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"old")
        run_epoch = self.ns["run_epoch"]
        self.ns["run_epoch"] = Mock(side_effect=RuntimeError("Training interrupted"))
        with self.assertRaisesRegex(RuntimeError, "Training interrupted"):
            self.ns["train_run"]("unet_base")
        for path in [*old_outputs, self.output / "best.pt", self.output / "done.json"]:
            self.assertFalse(path.exists(), path)
        self.assertEqual(other_report.read_bytes(), b"old")

        self.ns["run_epoch"] = run_epoch
        self.ns["train_run"]("unet_base")
        self.assertTrue((self.output / "best.pt").is_file())
        self.assertEqual(json.loads((self.output / "done.json").read_text())["best_epoch"], 1)

    def test_predictions_are_recomputed_and_replace_old_frames(self):
        names = self.ns["val_names"][:2]
        model = self.model()
        checkpoint = self.output / "best.pt"
        torch.save({"model_state_dict": model.state_dict()}, checkpoint)
        build_model = Mock(side_effect=lambda arch: self.model())
        self.ns["build_model"] = build_model
        predict = self.ns["predict_frames"]

        folder, errors = predict("unet_base", "validation", names)
        self.assertFalse(errors)
        first = folder / f"{names[0]}.npy"
        self.assertEqual(np.load(first).shape, (12, 16))
        np.save(first, np.zeros((12, 16), dtype=np.float32))

        folder, errors = predict("unet_base", "validation", names)
        self.assertFalse(errors)
        np.testing.assert_allclose(np.load(first), torch.sigmoid(model.bias).item())
        self.assertEqual(build_model.call_count, 2)

        with torch.no_grad():
            model.bias.zero_()
        torch.save({"model_state_dict": model.state_dict()}, checkpoint)
        folder, errors = predict("unet_base", "validation", names[:1])
        self.assertFalse(errors)
        np.testing.assert_allclose(np.load(first), 0.5)
        self.assertFalse((folder / f"{names[1]}.npy").exists())

    def test_prediction_error_is_saved_in_frame_report(self):
        name = self.ns["val_names"][0]
        self.ns["index"][name]["image_path"] = "missing.png"
        self.ns["build_model"] = lambda arch: self.model()
        torch.save({"model_state_dict": self.model().state_dict()}, self.output / "best.pt")

        cache = self.ns["predict_frames"]("unet_base", "validation", [name])
        folder, errors = cache
        self.assertIn("missing.png", errors[name])
        self.assertFalse((folder / "errors.json").exists())
        report = self.ns["write_report"]("unet_base", "validation", "baseline", self.ns["BASELINE"], [name], cache)
        with report.open(encoding="utf-8", newline="") as stream:
            row, = csv.DictReader(stream)
        self.assertEqual(row["filename"], name)
        self.assertEqual(row["status"], "prediction_error")
        self.assertEqual(row["detail"], errors[name])
        self.assertEqual(float(row["penalized_hc_error_pct"]), 5.0)

    def test_regression_augmentation_uses_same_pixels_and_corrected_scale(self):
        name = self.ns["train_names"][0]
        row = self.ns["index"][name]
        pixels = np.arange(16 * 12, dtype=np.uint8).reshape(12, 16)
        Image.fromarray(pixels).save(self.root / row["image_path"])
        samples = self.ns["UltrasoundSamples"]
        segment = samples([name], "seg", augmented=True)
        regressor = samples([name], "reg", augmented=True)

        # Включаем все преобразования и берём верхний предел каждого диапазона, в том числе увеличение в 1,10 раза.
        for dataset in (segment, regressor):
            dataset.rng = Mock()
            dataset.rng.random.return_value = 0.0
            dataset.rng.uniform.side_effect = lambda low, high: high

        segment_image = segment[0][0]
        row["annotation_path"] = "unused.png"
        reg_image, mask, _, scale, hc = regressor[0]
        plain_image, _, _, plain_scale, plain_hc = samples([name], "reg")[0]
        self.assertTrue(torch.equal(reg_image, segment_image))
        self.assertFalse(torch.equal(reg_image, plain_image))
        self.assertIsNone(mask)
        self.assertAlmostEqual(scale, row["pixel_size_mm"] / 1.10)
        self.assertEqual(plain_scale, row["pixel_size_mm"])
        self.assertEqual(hc, row["hc_true_mm"])
        self.assertEqual(plain_hc, hc)

    def test_regression_uses_individual_scales_without_annotations(self):
        class ConstantPx(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.px = torch.nn.Parameter(torch.tensor(40.0))

            def forward(self, image):
                return self.px.expand(len(image), 1)

        for row in self.ns["index"].values():
            row["annotation_path"] = "unused.png"
        for name, scale in zip(self.ns["val_names"], (0.1, 0.2, 0.3), strict=True):
            self.ns["index"][name]["pixel_size_mm"] = scale
        self.ns["build_model"] = lambda arch: ConstantPx()
        self.ns["train_run"]("resnet18_reg")
        folder = self.ns["run_root"] / "resnet18_reg"
        best = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
        px = best["model_state_dict"]["px"].item()
        expected = sum(abs(px * s - 8.0) for s in (0.1, 0.2, 0.3)) / 3
        self.assertAlmostEqual(best["val_mae_mm"], expected, places=5)
