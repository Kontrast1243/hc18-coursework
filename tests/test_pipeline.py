import math
import unittest
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from build_index import FRAME_NAME
from hc_metrics import mask_overlap, measure_mask_hc
from read_data import fill_contour, pad_pair


class PipelineTests(unittest.TestCase):
    def test_known_circle(self):
        radius_px = 50
        pixel_size = 0.2
        mask = np.zeros((160, 160), dtype=np.uint8)
        cv2.circle(mask, (75, 75), radius_px, 255, cv2.FILLED)
        cv2.circle(mask, (145, 145), 3, 255, cv2.FILLED)
        expected_mm = 2 * math.pi * radius_px * pixel_size
        # Граница круга на пиксельной сетке отклоняется от идеальной до пикселя.
        self.assertAlmostEqual(measure_mask_hc(mask, pixel_size), expected_mm,
                               delta=2 * math.pi * pixel_size)

    def test_mask_overlap(self):
        reference = np.array([[255, 255, 0], [0, 0, 0]], dtype=np.uint8)
        self.assertEqual(mask_overlap(reference > 0, reference), (1.0, 1.0))
        # Один общий пиксель, три в объединении.
        shifted = np.array([[0, 1, 1], [0, 0, 0]], dtype=bool)
        self.assertEqual(mask_overlap(shifted, reference), (0.5, 1 / 3))

    def test_empty_mask(self):
        mask = np.zeros((32, 32), dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "Маска пуста"):
            measure_mask_hc(mask, 0.2)

    def test_clipped_annotation(self):
        # Сначала рисуем весь эллипс, затем отрезаем левый участок.
        line = np.zeros((100, 160), dtype=np.uint8)
        expected = np.zeros_like(line)
        cv2.ellipse(line, (70, 50), (45, 30), 0, 0, 360, 255, 1)
        cv2.ellipse(expected, (70, 50), (45, 30), 0, 0, 360, 255, cv2.FILLED)
        expected = expected[:, 48:] > 0
        restored = np.asarray(fill_contour(Image.fromarray(line[:, 48:]))) > 0
        self.assertEqual(restored.shape, expected.shape)
        self.assertTrue(restored[50, 0])
        # При повторной подгонке эллипса возможны расхождения вдоль границы.
        iou = np.count_nonzero(restored & expected) / np.count_nonzero(restored | expected)
        self.assertGreater(iou, 0.98)

    def test_exact_padding_recovery(self):
        pixels = np.arange(7 * 11, dtype=np.uint8).reshape(7, 11)
        image = Image.fromarray(pixels)
        mask = Image.fromarray((pixels % 3 == 0).astype(np.uint8) * 255)
        padded_image, padded_mask, box = pad_pair(image, mask, target_size=(16, 10))
        self.assertEqual(box, (2, 1, 13, 8))
        for padded, original in ((padded_image, image), (padded_mask, mask)):
            self.assertEqual(padded.size, (16, 10))
            np.testing.assert_array_equal(padded.crop(box), original)

    def test_split_groups_are_disjoint(self):
        split_dir = Path(__file__).resolve().parents[1] / "splits"
        groups = {}
        for name in ("train", "validation", "test"):
            filenames = (split_dir / f"{name}.txt").read_text().splitlines()
            self.assertTrue(filenames, f"Пустая выборка {name}")
            groups[name] = set()
            for filename in filenames:
                match = FRAME_NAME.fullmatch(filename)
                self.assertIsNotNone(match, filename)
                groups[name].add(match[1])
        for left, right in combinations(groups, 2):
            with self.subTest(left=left, right=right):
                self.assertEqual(groups[left] & groups[right], set())
