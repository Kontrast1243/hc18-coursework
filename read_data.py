import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps


def read_measurement(csv_path, filename):
    with csv_path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            if row["filename"] == filename:
                pixel_size = float(row["pixel size(mm)"])
                circumference = float(row["head circumference (mm)"])
                return pixel_size, circumference

    raise ValueError(f"Снимок {filename} не найден в таблице {csv_path.name}")


def fill_contour(contour):
    padded = ImageOps.expand(contour, border=1, fill=0)
    ImageDraw.floodfill(padded, (0, 0), 128)

    unpadded = ImageOps.crop(padded, border=1)
    filled = unpadded.point(lambda pixel: 0 if pixel == 128 else 255)

    if filled.histogram()[255] > contour.histogram()[255]:
        return filled

    line = np.asarray(contour)
    points = cv2.findNonZero(line)
    if points is None or len(points) < 5:
        raise ValueError("Для эллипса нужно хотя бы пять точек контура.")

    x, y, w, h = cv2.boundingRect(points)
    touches_edge = x == 0 or y == 0 or x + w == contour.width or y + h == contour.height
    if not touches_edge:
        raise ValueError("Контур разорван внутри кадра. Проверь разметку.")

    ellipse = cv2.fitEllipse(points)
    result = np.zeros_like(line)
    cv2.ellipse(result, ellipse, 255, cv2.FILLED)
    return Image.fromarray(result)


def pad_pair(image, mask, target_size=(800, 576)):
    if image.size != mask.size:
        raise ValueError("Размеры снимка и маски различаются.")

    w, h = image.size
    dw, dh = target_size[0] - w, target_size[1] - h
    if dw < 0 or dh < 0:
        raise ValueError("Кадр больше выбранного входа.")

    left, top = dw // 2, dh // 2
    border = (left, top, dw - left, dh - top)
    box = (left, top, left + w, top + h)
    padded_image = ImageOps.expand(image, border, fill=0)
    padded_mask = ImageOps.expand(mask, border, fill=0)
    return padded_image, padded_mask, box


def check_sizes(images_folder):
    checked = 0
    mismatches = 0
    for path in sorted(images_folder.glob("*HC.png")):
        with Image.open(path) as image:
            image_size = image.size
        if image_size == (800, 540):
            continue

        annotation_path = path.with_name(path.stem + "_Annotation.png")
        with Image.open(annotation_path) as annotation:
            line = annotation.convert("L").point(lambda p: 255 if p > 0 else 0)
        mask_size = fill_contour(line).size

        checked += 1
        status = "OK" if mask_size == image_size else "ОШИБКА"
        if mask_size != image_size:
            mismatches += 1
        print(f"{path.name}: УЗИ {image_size}, маска {mask_size} — {status}")

    print(f"Нестандартных кадров: {checked}. Несовпадений: {mismatches}.")
    return checked == 24 and mismatches == 0


def main():
    project_folder = Path(__file__).resolve().parent
    dataset_folder = project_folder / "HC18"
    images_folder = dataset_folder / "training_set"

    parser = argparse.ArgumentParser()
    parser.add_argument("filename", nargs="?", default="666_HC.png", help="Имя снимка из training_set")
    parser.add_argument("--check-sizes", action="store_true",
                        help="Проверить размеры масок всех 24 нестандартных кадров HC18")
    args = parser.parse_args()
    if args.check_sizes:
        raise SystemExit(0 if check_sizes(images_folder) else 1)
    filename = args.filename
    image_path = images_folder / filename
    annotation_path = images_folder / f"{image_path.stem}_Annotation.png"
    csv_path = dataset_folder / "training_set_pixel_size_and_HC.csv"

    with Image.open(image_path) as original:
        image = original.convert("RGB")

    with Image.open(annotation_path) as original_annotation:
        annotation = original_annotation.convert("L")

    if image.size != annotation.size:
        raise ValueError("У снимка и разметки разные размеры.")

    pixel_size, circumference = read_measurement(csv_path, filename)

    mask = annotation.point(lambda brightness: 255 if brightness > 0 else 0)

    overlay = image.copy()
    overlay.paste("yellow", (0, 0, image.width, image.height), mask)

    output_path = project_folder / f"{image_path.stem}_overlay.png"
    overlay.save(output_path)

    filled_mask = fill_contour(mask)
    gray = image.convert("L")
    input_image, input_mask, box = pad_pair(gray, filled_mask)

    assert input_image.size == input_mask.size == (800, 576)
    assert set(np.unique(input_mask)) <= {0, 255}
    assert np.array_equal(np.asarray(input_image.crop(box)), np.asarray(gray))
    assert np.array_equal(np.asarray(input_mask.crop(box)), np.asarray(filled_mask))
    print(f"{filename}: {gray.size} → {input_image.size}, область кадра {box}, проверка OK")
    mask_path = project_folder / f"{image_path.stem}_mask.png"
    filled_mask.save(mask_path)

    filled_overlay = image.copy()
    opacity = filled_mask.point(lambda pixel: pixel // 3)
    filled_overlay.paste("turquoise", (0, 0, image.width, image.height), opacity)
    filled_overlay.paste("yellow", (0, 0, image.width, image.height), mask)
    filled_overlay_path = project_folder / f"{image_path.stem}_filled_overlay.png"
    filled_overlay.save(filled_overlay_path)


if __name__ == "__main__":
    main()
