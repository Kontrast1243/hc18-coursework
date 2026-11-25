import csv
from pathlib import Path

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

    if filled.histogram()[255] <= contour.histogram()[255]:
        raise ValueError("Контур не замыкает область. Проверь экспертную разметку.")

    return filled


project_folder = Path(__file__).resolve().parent
dataset_folder = project_folder / "HC18"
images_folder = dataset_folder / "training_set"

filename = "666_HC.png"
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
mask_path = project_folder / f"{image_path.stem}_mask.png"
filled_mask.save(mask_path)

filled_overlay = image.copy()
opacity = filled_mask.point(lambda pixel: pixel // 3)
filled_overlay.paste("yellow", (0, 0, image.width, image.height), opacity)
filled_overlay_path = project_folder / f"{image_path.stem}_filled_overlay.png"
filled_overlay.save(filled_overlay_path)
