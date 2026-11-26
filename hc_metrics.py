import math

import cv2
import numpy as np


def calculate_circumference_mm(ellipse, pixel_size):
    _, axes, _ = ellipse
    a = axes[0] / 2
    b = axes[1] / 2

    perimeter_px = math.pi * (
        3 * (a + b) - math.sqrt((3 * a + b) * (a + 3 * b))
    )
    return perimeter_px * pixel_size


def measure_mask_hc(mask, pixel_size):
    contours, _ = cv2.findContours(
        np.asarray(mask, dtype=np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    if not contours:
        raise ValueError("Маска пуста")
    contour = max(contours, key=cv2.contourArea)
    if len(contour) < 5 or cv2.contourArea(contour) <= 0:
        raise ValueError("Недостаточно точек внешней границы для эллипса")
    ellipse = cv2.fitEllipse(contour)
    if not all(math.isfinite(axis) and axis > 0 for axis in ellipse[1]):
        raise ValueError("Не удалось определить оси эллипса")
    return calculate_circumference_mm(ellipse, pixel_size)


def mask_overlap(prediction, reference):
    """Коэффициенты Dice и IoU для двух бинарных масок одинакового размера."""
    prediction = np.asarray(prediction, dtype=bool)
    reference = np.asarray(reference, dtype=bool)
    if prediction.shape != reference.shape:
        raise ValueError("Размеры масок различаются")
    intersection = np.count_nonzero(prediction & reference)
    total = np.count_nonzero(prediction) + np.count_nonzero(reference)
    if total == 0:
        return 1.0, 1.0
    return 2 * intersection / total, intersection / (total - intersection)
