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
        self.assertAlmostEqual(measure_mask_hc(mask, pixel_size), expected_mm,
                               delta=2 * math.pi * pixel_size)

    def test_mask_overlap(self):
        reference = np.array([[255, 255, 0], [0, 0, 0]], dtype=np.uint8)
        self.assertEqual(mask_overlap(reference > 0, reference), (1.0, 1.0))
        shifted = np.array([[0, 1, 1], [0, 0, 0]], dtype=bool)
        self.assertEqual(mask_overlap(shifted, reference), (0.5, 1 / 3))

    def test_empty_mask(self):
        mask = np.zeros((32, 32), dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "Маска пуста"):
            measure_mask_hc(mask, 0.2)

    def test_fill_closed_contour(self):
        line = np.zeros((16, 16), dtype=np.uint8)
        cv2.rectangle(line, (2, 3), (12, 11), 255, 1)
        expected = np.zeros_like(line)
        expected[3:12, 2:13] = 255
        np.testing.assert_array_equal(fill_contour(Image.fromarray(line)), expected)

    def test_fill_rejects_empty_and_broken_contours(self):
        line = np.zeros((16, 16), dtype=np.uint8)
        with self.assertRaises(ValueError):
            fill_contour(Image.fromarray(line))
        cv2.rectangle(line, (2, 3), (12, 11), 255, 1)
        line[3, 7] = 0
        with self.assertRaisesRegex(ValueError, "разорван"):
            fill_contour(Image.fromarray(line))

    def test_straight_annotation_at_image_edge_has_no_ellipse(self):
        line = np.zeros((16, 16), dtype=np.uint8)
        line[0, 2:13] = 255
        with self.assertRaisesRegex(ValueError, "прямой"):
            fill_contour(Image.fromarray(line))

    def test_clipped_annotation(self):
        line = np.zeros((100, 160), dtype=np.uint8)
        expected = np.zeros_like(line)
        cv2.ellipse(line, (70, 50), (45, 30), 0, 0, 360, 255, 1)
        cv2.ellipse(expected, (70, 50), (45, 30), 0, 0, 360, 255, cv2.FILLED)
        full_hc = measure_mask_hc(expected, 0.2)
        expected = expected[:, 48:] > 0
        mask = fill_contour(Image.fromarray(line[:, 48:]))
        restored = np.asarray(mask) > 0
        self.assertEqual(restored.shape, expected.shape)
        self.assertTrue(restored[50, 0])
        iou = np.count_nonzero(restored & expected) / np.count_nonzero(restored | expected)
        self.assertGreater(iou, 0.98)
        clipped_hc = measure_mask_hc(mask, 0.2)
        self.assertAlmostEqual(clipped_hc, full_hc, delta=0.5)
        _, padded, box = pad_pair(mask, mask, target_size=(151, 131))
        self.assertAlmostEqual(measure_mask_hc(padded, 0.2, frame_box=box), clipped_hc, delta=1e-4)

    def test_clipped_mask_requires_a_visible_arc(self):
        mask = np.full((32, 32), 255, dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "видимой дуги"):
            measure_mask_hc(mask, 0.2)
        mask[:, 16:] = 0  # Единственная видимая граница — прямая линия.
        with self.assertRaisesRegex(ValueError, "видимой дуги"):
            measure_mask_hc(mask, 0.2)
        # При обходе тонкого отростка OpenCV возвращается по тем же пикселям.
        spike = np.zeros((5, 6), dtype=np.uint8)
        spike[0, :2] = spike[1:3, 1] = spike[3, 2] = 255
        with self.assertRaisesRegex(ValueError, "видимой дуги"):
            measure_mask_hc(spike, 0.2)

    def test_exact_padding_recovery(self):
        pixels = np.arange(7 * 11, dtype=np.uint8).reshape(7, 11)
        image = Image.fromarray(pixels)
        mask = Image.fromarray((pixels % 3 == 0).astype(np.uint8) * 255)
        padded_image, padded_mask, box = pad_pair(image, mask, target_size=(16, 10))
        self.assertEqual(box, (2, 1, 13, 8))
        for padded, original in ((padded_image, image), (padded_mask, mask)):
            self.assertEqual(padded.size, (16, 10))
            np.testing.assert_array_equal(padded.crop(box), original)

    def test_split_sizes_unique_frames_and_disjoint_groups(self):
        split_dir = Path(__file__).resolve().parents[1] / "splits"
        groups = {}
        for name, expected_size in (("train", 804), ("validation", 99), ("test", 96)):
            filenames = (split_dir / f"{name}.txt").read_text().splitlines()
            self.assertEqual(len(filenames), expected_size, name)
            self.assertEqual(len(set(filenames)), expected_size, f"Повторяющиеся кадры в {name}")
            groups[name] = set()
            for filename in filenames:
                match = FRAME_NAME.fullmatch(filename)
                self.assertIsNotNone(match, filename)
                groups[name].add(match[1])
        for left, right in combinations(groups, 2):
            with self.subTest(left=left, right=right):
                self.assertEqual(groups[left] & groups[right], set())
