import argparse
import csv
import math
import sys
from pathlib import Path

import cv2
import numpy as np

from build_index import METADATA_COLUMNS, METADATA_FILE
from hc_metrics import calculate_circumference_mm, fit_contour_ellipse, measure_mask_hc
from read_data import fill_contour, pad_pair
from single_image import read_gray


PADDING_TOLERANCE_MM = 1e-4


def parse_measurement(row):
    pixel_size = float(row["pixel size(mm)"])
    true_hc = float(row["head circumference (mm)"])
    if any(not math.isfinite(value) or value <= 0 for value in (pixel_size, true_hc)):
        raise ValueError("Размер пикселя и HC должны быть конечными и положительными")
    return pixel_size, true_hc


def fit_ellipse(annotation):
    mask = np.array(annotation)
    _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    points = cv2.findNonZero(mask)

    if points is None or len(points) < 5:
        return None

    return fit_contour_ellipse(points)


def check_padding_hc(image, annotation, pixel_size):
    line = annotation.point(lambda p: 255 if p > 0 else 0)
    mask = fill_contour(line)
    _, padded, box = pad_pair(image, mask)
    restored = padded.crop(box)
    before = measure_mask_hc(mask, pixel_size)
    with_padding = measure_mask_hc(padded, pixel_size, frame_box=box)
    after = measure_mask_hc(restored, pixel_size)
    delta = max(abs(with_padding - before), abs(after - before))
    pixels_match = np.array_equal(np.asarray(mask), np.asarray(restored))
    print(f"  HC до полей: {before:.6f} мм | с полями: {with_padding:.6f} мм | "
          f"после снятия: {after:.6f} мм")
    print(f"  Макс. отклонение от исходной HC: {delta:.8f} мм | "
          f"маска восстановлена точно: {'да' if pixels_match else 'нет'}")
    return pixels_match and delta <= PADDING_TOLERANCE_MM


def evaluate(data_dir, selected_filename, check_padding):
    image_dir = data_dir / "training_set"
    checked = 0
    failed = 0
    measured = 0
    total_error = 0.0
    max_error = 0.0
    max_error_filename = None

    with (data_dir / METADATA_FILE).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not set(METADATA_COLUMNS).issubset(reader.fieldnames or ()):
            raise ValueError(f"Проверьте столбцы в {METADATA_FILE}")
        for row in reader:
            filename = row["filename"]
            if selected_filename is not None and filename != selected_filename:
                continue
            checked += 1
            try:
                pixel_size, true_hc = parse_measurement(row)
                annotation = read_gray(image_dir / f"{Path(filename).stem}_Annotation.png")
                if check_padding:
                    print(filename)
                    image = read_gray(image_dir / filename)
                    if not check_padding_hc(image, annotation, pixel_size):
                        failed += 1
                    continue

                ellipse = fit_ellipse(annotation)
                if ellipse is None:
                    print(f"Недостаточно точек: {filename}")
                    failed += 1
                    continue
                predicted_hc = calculate_circumference_mm(ellipse, pixel_size)
            except (OSError, TypeError, ValueError, cv2.error) as error:
                print(f"{filename}: ошибка измерения: {error}", file=sys.stderr)
                failed += 1
                continue

            error = abs(predicted_hc - true_hc)
            total_error += error
            measured += 1
            if max_error_filename is None or error > max_error:
                max_error = error
                max_error_filename = filename

    if not checked and selected_filename is not None:
        raise ValueError(f"Снимок {selected_filename} не найден в {METADATA_FILE}")
    if check_padding:
        print(f"Проверено кадров: {checked}. Ошибок: {failed}. Допуск: {PADDING_TOLERANCE_MM} мм.")
        return 0 if checked and not failed else 1
    if not measured:
        print("Не удалось обработать ни одного снимка")
        return 1
    print(f"Обработано снимков: {measured}")
    print(f"MAE: {total_error / measured:.3f} мм")
    print(f"Максимальная ошибка: {max_error:.3f} мм")
    print(f"Снимок с максимальной ошибкой: {max_error_filename}")
    return 1 if failed else 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "HC18")
    parser.add_argument("--filename")
    parser.add_argument("--check-padding", action="store_true",
                        help="Сравнить HC по заполненной маске до полей, с полями и после снятия")
    args = parser.parse_args()
    try:
        return evaluate(args.data_dir, args.filename, args.check_padding)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"Ошибка проверки HC: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
