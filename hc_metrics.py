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


def fit_contour_ellipse(points):
    if points is None or len(points) < 5:
        raise ValueError("Для видимой дуги нужно хотя бы пять различных точек")
    hull = cv2.convexHull(points)
    if len(hull) < 3:
        raise ValueError("Точки видимой дуги лежат на одной прямой")
    # Пять вершин оболочки уже гарантируют наличие пяти разных точек.
    if len(hull) < 5 and len(np.unique(points, axis=0)) < 5:
        raise ValueError("Для видимой дуги нужно хотя бы пять различных точек")
    ellipse = cv2.fitEllipse(points)
    center, axes, angle = ellipse
    if not all(math.isfinite(value) for value in (*center, *axes, angle)) or min(axes) <= 0:
        raise ValueError("Не удалось определить эллипс с положительными конечными осями")
    return ellipse


def fit_mask_ellipse(mask, *, frame_box=None):
    """Вернуть эллипс в координатах маски с учётом области исходного кадра."""
    pixels = np.asarray(mask, dtype=np.uint8)
    height, width = pixels.shape
    left, top, right, bottom = frame_box if frame_box is not None else (0, 0, width, height)
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError("Исходная область кадра выходит за пределы маски")
    contours, _ = cv2.findContours(
        pixels[top:bottom, left:right], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE,
        offset=(left, top),
    )
    if not contours:
        raise ValueError("Маска пуста")
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) <= 0:
        raise ValueError("Недостаточно точек внешней границы для эллипса")
    # При обрезке головы на рамке появляется прямой участок вместо контура головы.
    x, y = contour[:, 0].T
    inside = (x > left) & (x < right - 1) & (y > top) & (y < bottom - 1)
    if not inside.all():
        contour = contour[inside]
    return fit_contour_ellipse(contour)


def measure_mask_hc(mask, pixel_size, *, frame_box=None):
    ellipse = fit_mask_ellipse(mask, frame_box=frame_box)
    return calculate_circumference_mm(ellipse, pixel_size)


def mask_overlap(prediction, reference):
    prediction = np.asarray(prediction, dtype=bool)
    reference = np.asarray(reference, dtype=bool)
    if prediction.shape != reference.shape:
        raise ValueError("Размеры масок различаются")
    intersection = np.count_nonzero(prediction & reference)
    total = np.count_nonzero(prediction) + np.count_nonzero(reference)
    if total == 0:
        return 1.0, 1.0
    return 2 * intersection / total, intersection / (total - intersection)
