import math

import cv2
import numpy as np


def calculate_circumference_mm(ellipse, pixel_size):
    _, axes, _ = ellipse
    # OpenCV возвращает полные оси в пикселях; для формулы Рамануджана нужны полуоси.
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
    if len(hull) < 5 and len(np.unique(points, axis=0)) < 5:
        raise ValueError("Для видимой дуги нужно хотя бы пять различных точек")
    ellipse = cv2.fitEllipse(points)
    center, axes, angle = ellipse
    if not all(math.isfinite(value) for value in (*center, *axes, angle)) or min(axes) <= 0:
        raise ValueError("Не удалось определить эллипс с положительными конечными осями")
    return ellipse


def postprocess_mask(probabilities, *, threshold=0.50, kernel_size=1, min_area_px=0):
    """Из карты вероятностей исходного размера строит маску uint8 со значениями 0 и 255.

    kernel_size задаёт диаметр эллиптического ядра в пикселях,
    min_area_px — минимальное число пикселей в 8-связной компоненте.
    При ядре 1 и минимальной площади 0 применяется только порог.
    """
    probabilities = np.asarray(probabilities)
    if probabilities.ndim != 2 or probabilities.size == 0:
        raise ValueError("Нужна непустая двумерная карта вероятностей.")
    if probabilities.dtype.kind not in "buif" or not (probabilities.min() >= 0 and probabilities.max() <= 1):
        raise ValueError("Вероятности должны быть конечными числами от 0 до 1.")
    if not 0 <= threshold <= 1:
        raise ValueError("Порог должен быть числом от 0 до 1.")
    if not isinstance(kernel_size, (int, np.integer)) or kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("Размер ядра должен быть положительным нечётным целым числом.")
    if not isinstance(min_area_px, (int, np.integer)) or min_area_px < 0:
        raise ValueError("Минимальная площадь должна быть целым числом пикселей от 0.")

    mask = (probabilities >= threshold).astype(np.uint8)
    if kernel_size > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    if min_area_px > 0:
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        keep = stats[:, cv2.CC_STAT_AREA] >= min_area_px
        keep[0] = False  # Метка 0 обозначает фон независимо от его площади.
        mask = keep[labels].astype(np.uint8)

    return mask * 255


def measure_frame(mask, pixel_size_mm):
    """Измеряет HC в мм по готовой двумерной маске и возвращает (эллипс, HC)."""
    pixels = np.asarray(mask, dtype=np.uint8)
    if pixels.ndim != 2:
        raise ValueError("Для измерения нужна двумерная маска исходного размера.")
    height, width = pixels.shape
    contours, _ = cv2.findContours(pixels, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError("Маска пуста")
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) <= 0:
        raise ValueError("Недостаточно точек внешней границы для эллипса")
    x, y = contour[:, 0].T
    # У обрезанной головы край снимка образует прямой участок контура.
    # Исключаем его точки, чтобы подобрать эллипс по видимой дуге.
    inside = (x > 0) & (x < width - 1) & (y > 0) & (y < height - 1)
    if not inside.all():
        contour = contour[inside]

    ellipse = fit_contour_ellipse(contour)
    hc_mm = calculate_circumference_mm(ellipse, pixel_size_mm)
    return ellipse, hc_mm


def dice_score(prediction, reference):
    """Коэффициент Dice для предсказания и непустой экспертной маски."""
    prediction = np.asarray(prediction, dtype=bool)
    reference = np.asarray(reference, dtype=bool)
    if prediction.shape != reference.shape:
        raise ValueError("Размеры масок различаются")
    intersection = np.count_nonzero(prediction & reference)
    total = np.count_nonzero(prediction) + np.count_nonzero(reference)
    return 2 * intersection / total
