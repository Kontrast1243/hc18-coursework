import csv
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image, ImageOps

from postprocess_mask import fit_contour_ellipse


CONFIG_PATH = Path(__file__).resolve().with_name("config.yaml")


def read_split(split):
    """Читает список имён кадров из раздела splits в config.yaml."""
    with CONFIG_PATH.open(encoding="utf-8") as stream:
        try:
            filenames = yaml.safe_load(stream)["splits"][split]
        except yaml.YAMLError as error:
            raise ValueError(f"Не удалось прочитать {CONFIG_PATH.name}: {error}") from error

    if not isinstance(filenames, list) or not filenames:
        raise ValueError("Выборка должна содержать непустой список имён кадров")
    for name in filenames:
        if not isinstance(name, str) or not name or Path(name).name != name:
            raise ValueError(f"Ожидалось имя файла кадра, получено {name!r}")
    if len(set(filenames)) != len(filenames):
        raise ValueError("В выборке повторяются имена кадров")
    return filenames


def read_gray(path):
    with Image.open(path) as image:
        return image.convert("L")


def read_frame_index(index_path):
    with index_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"filename", "image_path", "annotation_path", "pixel_size_mm", "hc_true_mm"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError("Проверьте столбцы в frame_index.csv")
        return {row["filename"]: row for row in reader}


def fill_contour(contour):
    """Превращает линию экспертной разметки HC18 в заполненную маску."""
    line = np.asarray(contour, dtype=np.uint8)
    # Рамка даёт заливке точку снаружи, даже если линия проходит через угол снимка.
    padded = np.pad(line, 1)
    cv2.floodFill(padded, None, (0, 0), 255, flags=4)
    interior = padded[1:-1, 1:-1] == 0
    if interior.any():
        filled = interior | (line != 0)
        return Image.fromarray(filled.astype(np.uint8) * 255)

    points = cv2.findNonZero(line)
    if points is None or len(points) < 5:
        raise ValueError("Для эллипса нужно хотя бы пять точек контура.")


    # Если заливка не нашла внутреннюю область, строим эллипс по видимой дуге.
    ellipse = fit_contour_ellipse(points)
    result = np.zeros_like(line)
    cv2.ellipse(result, ellipse, 255, cv2.FILLED)
    return Image.fromarray(result)


def pad_image(image, target_size=(800, 576)):
    """Добавляет нулевые поля и возвращает координаты исходного снимка."""
    w, h = image.size
    dw, dh = target_size[0] - w, target_size[1] - h
    if dw < 0 or dh < 0:
        raise ValueError("Кадр больше выбранного входа.")

    left, top = dw // 2, dh // 2
    border = (left, top, dw - left, dh - top)
    box = (left, top, left + w, top + h)
    return ImageOps.expand(image, border, fill=0), box


def pad_pair(image, mask, target_size=(800, 576)):
    if image.size != mask.size:
        raise ValueError("Размеры снимка и маски различаются.")
    padded_image, box = pad_image(image, target_size)
    padded_mask, _ = pad_image(mask, target_size)
    return padded_image, padded_mask, box
