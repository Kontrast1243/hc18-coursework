import math
import unittest
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from build_index import FRAME_NAME
from postprocess_mask import dice_score, measure_frame, postprocess_mask
from read_data import fill_contour, pad_pair, read_split


class PipelineTests(unittest.TestCase):
    def test_postprocess_threshold_and_measurement(self):
        probabilities = np.array([[0.49, 0.50, 0.51]], dtype=np.float32)
        mask = postprocess_mask(probabilities)
        np.testing.assert_array_equal(mask, [[0, 255, 255]])
        self.assertEqual(mask.dtype, np.uint8)

        head = np.zeros((60, 80), dtype=np.uint8)
        cv2.ellipse(head, (15, 30), (22, 16), 0, 0, 360, 255, cv2.FILLED)
        probabilities = np.where(head > 0, 0.7, 0.2)
        self.assertEqual(measure_frame(postprocess_mask(probabilities), 0.2),
                         measure_frame(head, 0.2))

    def test_postprocess_closes_gap_before_area_filter(self):
        probabilities = np.zeros((15, 21), dtype=np.float32)
        probabilities[4:11, 3:10] = probabilities[4:11, 11:18] = 0.8
        self.assertFalse(postprocess_mask(probabilities, min_area_px=50).any())
        mask = postprocess_mask(probabilities, kernel_size=3, min_area_px=50)
        self.assertEqual(mask[7, 10], 255)
        self.assertEqual(mask[0, 0], 0)

    def test_postprocess_area_counts_diagonal_neighbors(self):
        probabilities = np.zeros((30, 40), dtype=np.float32)
        probabilities[1:6, 1:11] = probabilities[6:11, 11:21] = 0.8  # 50 + 50 по диагонали
        probabilities[17:26, 25:36] = 0.8  # 99 пикселей
        mask = postprocess_mask(probabilities, min_area_px=100)
        self.assertEqual(np.count_nonzero(mask), 100)
        self.assertFalse(mask[17:26, 25:36].any())
        empty = postprocess_mask(probabilities, min_area_px=101)
        with self.assertRaisesRegex(ValueError, "Маска пуста"):
            measure_frame(empty, 0.2)

    def test_postprocess_rejects_invalid_inputs(self):
        for probabilities in (np.zeros((2, 2, 3)), np.empty((0, 2)), [[float("nan")]], [[1.1]]):
            with self.subTest(probabilities=probabilities), self.assertRaises(ValueError):
                postprocess_mask(probabilities)
        for settings in ({"threshold": -0.1}, {"kernel_size": 2}, {"min_area_px": -1}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                postprocess_mask([[0.5]], **settings)
        with self.assertRaisesRegex(ValueError, "двумерная маска"):
            measure_frame(np.zeros((2, 2, 3)), 0.2)

    def test_known_circle(self):
        radius_px = 50
        pixel_size = 0.2
        mask = np.zeros((160, 160), dtype=np.uint8)
        cv2.circle(mask, (75, 75), radius_px, 255, cv2.FILLED)
        cv2.circle(mask, (145, 145), 3, 255, cv2.FILLED)
        expected_mm = 2 * math.pi * radius_px * pixel_size
        _, hc_mm = measure_frame(mask, pixel_size)
        self.assertAlmostEqual(hc_mm, expected_mm, delta=2 * math.pi * pixel_size)

    def test_dice_score(self):
        reference = np.array([[255, 255, 0], [0, 0, 0]], dtype=np.uint8)
        self.assertEqual(dice_score(reference > 0, reference), 1.0)
        shifted = np.array([[0, 1, 1], [0, 0, 0]], dtype=bool)
        self.assertEqual(dice_score(shifted, reference), 0.5)

    def test_empty_mask(self):
        mask = np.zeros((32, 32), dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "Маска пуста"):
            measure_frame(mask, 0.2)

    def test_fill_closed_contour(self):
        line = np.zeros((16, 16), dtype=np.uint8)
        cv2.rectangle(line, (2, 3), (12, 11), 255, 1)
        expected = np.zeros_like(line)
        expected[3:12, 2:13] = 255
        np.testing.assert_array_equal(fill_contour(Image.fromarray(line)), expected)

    def test_fill_rejects_empty_contour(self):
        line = np.zeros((16, 16), dtype=np.uint8)
        with self.assertRaises(ValueError):
            fill_contour(Image.fromarray(line))

    def test_fill_open_contour_inside_frame(self):
        line = np.zeros((64, 80), dtype=np.uint8)
        cv2.ellipse(line, (40, 32), (23, 15), 0, 35, 325, 255, 1)
        expected = np.zeros_like(line)
        cv2.ellipse(expected, (40, 32), (23, 15), 0, 0, 360, 255, cv2.FILLED)

        mask = fill_contour(Image.fromarray(line))
        self.assertGreater(dice_score(mask, expected), 0.985)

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
        _, full_hc = measure_frame(expected, 0.2)
        expected = expected[:, 48:] > 0
        mask = fill_contour(Image.fromarray(line[:, 48:]))
        restored = np.asarray(mask) > 0
        self.assertEqual(restored.shape, expected.shape)
        self.assertTrue(restored[50, 0])
        self.assertGreater(dice_score(restored, expected), 0.99)
        _, clipped_hc = measure_frame(mask, 0.2)
        self.assertAlmostEqual(clipped_hc, full_hc, delta=0.5)
        _, padded, box = pad_pair(mask, mask, target_size=(151, 131))
        unpadded = padded.crop(box)
        np.testing.assert_array_equal(unpadded, mask)
        _, unpadded_hc = measure_frame(unpadded, 0.2)
        self.assertAlmostEqual(unpadded_hc, clipped_hc, delta=1e-4)

    def test_clipped_mask_requires_a_visible_arc(self):
        mask = np.full((32, 32), 255, dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "видимой дуги"):
            measure_frame(mask, 0.2)
        mask[:, 16:] = 0
        with self.assertRaisesRegex(ValueError, "видимой дуги"):
            measure_frame(mask, 0.2)
        spike = np.zeros((5, 6), dtype=np.uint8)
        spike[0, :2] = spike[1:3, 1] = spike[3, 2] = 255
        with self.assertRaisesRegex(ValueError, "видимой дуги"):
            measure_frame(spike, 0.2)

    def test_exact_padding_recovery(self):
        pixels = np.arange(7 * 11, dtype=np.uint8).reshape(7, 11)
        image = Image.fromarray(pixels)
        mask = Image.fromarray((pixels % 3 == 0).astype(np.uint8) * 255)
        padded_image, padded_mask, box = pad_pair(image, mask, target_size=(16, 10))
        self.assertEqual(box, (2, 1, 13, 8))
        for padded, original in ((padded_image, image), (padded_mask, mask)):
            self.assertEqual(padded.size, (16, 10))
            np.testing.assert_array_equal(padded.crop(box), original)

    def test_split_reads_only_from_config(self):
        with TemporaryDirectory() as directory:
            config = Path(directory) / "config.yaml"
            config.write_text("splits:\n  validation: [b.png, a.png]\n  train: [a.png, a.png]\n", encoding="utf-8")
            external_list = Path(directory) / "validation.txt"
            external_list.write_text("external.png\n", encoding="utf-8")
            with patch("read_data.CONFIG_PATH", config):
                self.assertEqual(read_split("validation"), ["b.png", "a.png"])
                with self.assertRaises(KeyError):
                    read_split(str(external_list))
                with self.assertRaisesRegex(ValueError, "повторяются"):
                    read_split("train")

    def test_split_sizes_unique_frames_and_disjoint_groups(self):
        groups = {}
        for name, expected_size in (("train", 804), ("validation", 99), ("test", 96)):
            filenames = read_split(name)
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
