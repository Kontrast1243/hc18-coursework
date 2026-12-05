import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock


NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "compare_models.ipynb"


class SelectionTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.plans = {
            "unet_base": {"arch": "Unet", "augmented": False, "task": "seg"},
            "unet_aug": {"arch": "Unet", "augmented": True, "task": "seg"},
            "resnet18_reg": {"arch": "ResNet18", "augmented": False, "task": "reg"},
        }
        self.grid = [dict(threshold=t, kernel_size=1, min_area_px=0) for t in (0.50, 0.40, 0.60)]
        self.scores = {"unet_base": [3.0, 0.5, 2.0], "unet_aug": [2.0, 3.0, 0.7]}
        self.measured = {"unet_base": 1, "unet_aug": 1}
        self.reports = {}
        self.ns = dict(
            json=json, Path=Path, plans=self.plans, run_root=self.root, result_root=self.root,
            GRID=self.grid, BASELINE=self.grid[0], smoke=False,
            val_names=["val.png"], test_names=["test.png"],
            predict_frames=Mock(return_value=(self.root, {})),
            read_json=lambda path: json.loads(path.read_text()),
            save_json=lambda path, value: path.write_text(json.dumps(value)),
        )
        cells = {c["id"]: c for c in json.loads(NOTEBOOK.read_text())["cells"]}
        for key in ("evaluation-files", "validation-selection", "frozen-test"):
            exec(compile("".join(cells[key]["source"]), key, "exec"), self.ns)
        self.ns.update(grid_scores=self.grid_scores, write_report=self.write_report, report_score=self.report_score)
        for name in self.plans:
            dest = self.root / name
            dest.mkdir()
            (dest / "done.json").write_text("{}")

    def grid_scores(self, name, *args):
        measured = self.measured[name]
        return [dict(mae_mm=mae if measured else None, measured=measured) for mae in self.scores[name]]

    def write_report(self, name, split, variant, settings, filenames, cache):
        self.reports[split, name, variant] = settings
        return self.root / split / f"{name}__{variant}.csv"

    def report_score(self, path, filenames):
        name, variant = path.stem.split("__")
        settings = self.reports[path.parent.name, name, variant]
        if variant == "direct":
            return 0.1, 1
        return self.scores[name][self.grid.index(settings)], self.measured[name]

    def test_select_independent_settings_then_apply_them_on_test(self):
        self.ns["select_on_validation"]()
        saved = self.ns["read_json"](self.root / "selection.json")
        self.assertEqual(set(saved), {"winner", "settings_by_run"})
        self.assertEqual(saved["settings_by_run"], {"unet_base": self.grid[1], "unet_aug": self.grid[2]})
        self.assertEqual(saved["winner"]["name"], "unet_base")
        self.ns["evaluate_frozen_test"]()
        for split in ("validation", "test"):
            self.assertEqual(self.reports[split, "unet_base", "tuned_per_run"], self.grid[1])
            self.assertEqual(self.reports[split, "unet_aug", "tuned_per_run"], self.grid[2])
            self.assertEqual(self.reports[split, "unet_base", "baseline"], self.grid[0])
            self.assertIsNone(self.reports[split, "resnet18_reg", "direct"])

    def test_partial_pair_and_unmeasurable_partner(self):
        done = self.root / "unet_aug" / "done.json"
        done.unlink()
        self.ns["select_on_validation"]()
        self.assertEqual(self.reports["validation", "unet_base", "tuned_per_run"], self.grid[1])
        self.assertFalse((self.root / "selection.json").exists())
        done.write_text("{}")
        self.measured["unet_aug"] = 0
        self.ns["select_on_validation"]()
        saved = self.ns["read_json"](self.root / "selection.json")
        self.assertIsNone(saved["settings_by_run"]["unet_aug"])
        self.assertNotIn(("validation", "unet_aug", "tuned_per_run"), self.reports)
        self.ns["evaluate_frozen_test"]()
        self.assertNotIn(("test", "unet_aug", "tuned_per_run"), self.reports)

    def test_repeat_validation_saves_current_results(self):
        self.ns["select_on_validation"]()
        self.scores["unet_base"] = [0.2, 1.0, 3.0]
        self.ns["select_on_validation"]()
        saved = self.ns["read_json"](self.root / "selection.json")
        self.assertEqual(saved["settings_by_run"]["unet_base"], self.grid[0])
        self.assertEqual(saved["winner"]["variant"], "baseline")
        self.assertEqual(saved["winner"]["mae_mm"], 0.2)

    def test_test_set_rejects_selection_from_percentage_metric(self):
        path = self.root / "selection.json"
        path.write_text(json.dumps({"winner": {"score": 1.27}, "settings_by_run": {}}))
        with self.assertRaisesRegex(ValueError, "MAE"):
            self.ns["evaluate_frozen_test"]()
        self.ns["predict_frames"].assert_not_called()
