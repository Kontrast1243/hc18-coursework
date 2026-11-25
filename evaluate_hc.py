import csv
from pathlib import Path
from PIL import Image
import cv2
import numpy as np
import math
import argparse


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
args = parser.parse_args()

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


if cnt > 0:
    mae = total_error / cnt

    print(f"Обработано снимков: {cnt}")
    print(f"MAE: {mae:.3f} мм")
    print(f"Максимальная ошибка: {max_error:.3f} мм")
    print(f"Снимок с максимальной ошибкой: {max_error_filename}")
else:
    print("Не удалось обработать ни одного снимка")