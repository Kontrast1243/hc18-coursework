import csv
from pathlib import Path
from PIL import Image
import cv2
import numpy as np
import math
import argparse

from read_data import fill_contour, pad_pair


def parse_measurement(row):
    pixel_size = float(row["pixel size(mm)"])
    true_hc = float(row["head circumference (mm)"])
    return pixel_size, true_hc


def fit_ellipse(annotation):
    mask = np.array(annotation)
    _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    points = cv2.findNonZero(mask)

    if points is None or len(points) < 5:
        return None

    return cv2.fitEllipse(points)


def calculate_circumference_mm(ellipse, pixel_size):
    _, axes, _ = ellipse
    a = axes[0] / 2
    b = axes[1] / 2

    perimeter_px = math.pi * (
        3 * (a + b) - math.sqrt((3 * a + b) * (a + 3 * b))
    )
    return perimeter_px * pixel_size


# Допуск в мм для погрешности численного подбора эллипса в OpenCV.
PADDING_TOLERANCE_MM = 1e-4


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


def check_padding_hc(image, annotation, pixel_size):
    line = annotation.point(lambda p: 255 if p > 0 else 0)
    mask = fill_contour(line)
    _, padded, box = pad_pair(image, mask)
    restored = padded.crop(box)
    before = measure_mask_hc(mask, pixel_size)
    with_padding = measure_mask_hc(padded, pixel_size)
    after = measure_mask_hc(restored, pixel_size)
    delta = max(abs(with_padding - before), abs(after - before))
    pixels_match = np.array_equal(np.asarray(mask), np.asarray(restored))
    print(f"  HC до полей: {before:.6f} мм | с полями: {with_padding:.6f} мм | "
          f"после снятия: {after:.6f} мм")
    print(f"  Макс. отклонение от исходной HC: {delta:.8f} мм | "
          f"маска восстановлена точно: {'да' if pixels_match else 'нет'}")
    return pixels_match and delta <= PADDING_TOLERANCE_MM


total_error = 0
max_error = 0
max_error_filename = None
cnt = 0

parser = argparse.ArgumentParser()
parser.add_argument(
    "--data-dir",
    type=Path,
    default=Path(__file__).resolve().parent / "HC18",
)
parser.add_argument("--filename")
parser.add_argument("--check-padding", action="store_true",
                    help="Сравнить HC по заполненной маске до полей, с полями и после снятия")
args = parser.parse_args()
padding_checked = 0
padding_failed = 0

DATA_DIR = args.data_dir / "training_set"
CSV_PATH = args.data_dir / "training_set_pixel_size_and_HC.csv"

with CSV_PATH.open(encoding="utf-8", newline="", ) as file:
    reader = csv.DictReader(file)

    for row in reader:
        filename = row["filename"]

        if args.filename is not None and filename != args.filename:
            continue

        image_path = DATA_DIR / filename
        annotation_path = DATA_DIR / f"{Path(filename).stem}_Annotation.png"

        image = Image.open(image_path).convert("L")
        annotation = Image.open(annotation_path).convert("L")

        pixel_size, true_hc = parse_measurement(row)
        if args.check_padding:
            padding_checked += 1
            print(filename)
            try:
                success = check_padding_hc(image, annotation, pixel_size)
            except (ValueError, cv2.error) as error:
                print(f"  Ошибка измерения: {error}")
                success = False
            if not success:
                padding_failed += 1
            continue

        ellipse = fit_ellipse(annotation)

        if ellipse is None:
            print(f"Недостаточно точек: {filename}")
            continue

        predicted_hc = calculate_circumference_mm(ellipse, pixel_size)

        error = abs(predicted_hc - true_hc)

        total_error += error
        cnt += 1

        if error > max_error:
            max_error = error
            max_error_filename = filename


if args.check_padding:
    print(f"Проверено кадров: {padding_checked}. Ошибок: {padding_failed}. "
          f"Допуск: {PADDING_TOLERANCE_MM} мм.")
    raise SystemExit(0 if padding_checked and not padding_failed else 1)

if cnt > 0:
    mae = total_error / cnt

    print(f"Обработано снимков: {cnt}")
    print(f"MAE: {mae:.3f} мм")
    print(f"Максимальная ошибка: {max_error:.3f} мм")
    print(f"Снимок с максимальной ошибкой: {max_error_filename}")
else:
    print("Не удалось обработать ни одного снимка")