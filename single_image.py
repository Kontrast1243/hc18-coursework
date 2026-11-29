import argparse
import csv
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from hc_metrics import calculate_circumference_mm, fit_mask_ellipse
from read_data import fill_contour


def read_gray(path):
    with Image.open(path) as image:
        return image.convert("L")


def frame_measurements(csv_path, filename):
    if csv_path.is_file():
        with csv_path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["filename"] == filename:
                    reference = row.get("head circumference (mm)")
                    return float(row["pixel size(mm)"]), float(reference) if reference else None
    return None, None


def make_panel(filename, image, mask, annotation, ellipse, hc, reference, mask_source):
    cyan = (67, 222, 216)
    gold = (255, 196, 79)
    fitted = np.array(image.convert("RGB"))
    cv2.ellipse(fitted, ellipse, cyan, 3, cv2.LINE_AA)
    tiles = [
        ("Original ultrasound", image, "white"),
        (f"Mask / {mask_source}", mask, "white"),
        ("Fitted ellipse", Image.fromarray(fitted), cyan),
    ]
    if annotation is not None:
        expert = image.convert("RGB")
        expert.paste(gold, (0, 0, *image.size), annotation)
        tiles.append(("Expert contour", expert, gold))

    columns = 2 if len(tiles) == 4 else 3
    rows = (len(tiles) + columns - 1) // columns
    width, height = 504, 340
    gap, header, label = 18, 88, 34
    canvas = Image.new("RGB", (columns * (width + gap) + gap,
                               header + rows * (height + label + gap)), "#172128")
    draw = ImageDraw.Draw(canvas)
    title_font = ImageFont.load_default(size=29)
    text_font = ImageFont.load_default(size=21)
    draw.text((gap, 10), filename, fill="white", font=title_font)
    summary = f"Measured HC  {hc:.2f} mm"
    if reference is not None:
        summary += f"     Reference  {reference:.2f} mm     Error  {hc-reference:+.2f} mm"
    draw.text((gap, 50), summary, fill="white", font=text_font)
    for index, (caption, tile, color) in enumerate(tiles):
        x = gap + index % columns * (width + gap)
        y = header + index // columns * (label + height + gap)
        draw.text((x, y), caption, fill=color, font=text_font)
        method = Image.Resampling.NEAREST if tile is mask else Image.Resampling.LANCZOS
        preview = ImageOps.pad(tile.convert("RGB"), (width, height), method=method, color="black")
        canvas.paste(preview, (x, y + label))
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Имя кадра HC18 или путь к УЗИ")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "HC18")
    parser.add_argument("--mask", type=Path, help="Готовая бинарная маска в координатах УЗИ")
    parser.add_argument("--pixel-size", type=float, help="Масштаб в мм/пиксель вместо значения из CSV")
    parser.add_argument("--output", type=Path, help="Путь к итоговому PNG")
    args = parser.parse_args()
    training_dir = args.data_dir / "training_set"
    path = args.image if args.image.is_file() else training_dir / args.image
    annotation_path = path.with_name(path.stem + "_Annotation.png")
    output = args.output or Path(f"{path.stem}_measurement_overlay.png")
    try:
        inputs = [path, annotation_path, args.mask, args.data_dir / "training_set_pixel_size_and_HC.csv"]
        if any(src and src.resolve() == output.resolve() for src in inputs):
            raise ValueError("Итоговый PNG должен отличаться от входных файлов.")
        image = read_gray(path)
        annotation = None
        if annotation_path.is_file():
            try:
                line = read_gray(annotation_path)
                if line.size != image.size:
                    raise ValueError("Размеры снимка и экспертной границы различаются.")
                annotation = line.point(lambda p: 255 if p else 0)
            except (OSError, ValueError) as error:
                if args.mask is None:
                    raise
                print(f"Пропущена панель экспертного контура ({annotation_path.name}): {error}",
                      file=sys.stderr)
        if args.mask:
            mask = read_gray(args.mask).point(lambda p: 255 if p else 0)
            source = "supplied mask"
        elif annotation is not None:
            mask = fill_contour(annotation)
            source = "filled expert contour"
        else:
            raise ValueError("Для кадра без экспертного контура укажите --mask.")
        if mask.size != image.size:
            raise ValueError("Размеры снимка и маски различаются.")
        scale, reference = None, None
        resolved_image = path.resolve()
        if resolved_image.parent == training_dir.resolve():
            scale, reference = frame_measurements(args.data_dir / "training_set_pixel_size_and_HC.csv",
                                                  resolved_image.name)
        if args.pixel_size is not None:
            scale = args.pixel_size
        if scale is None or not math.isfinite(scale) or scale <= 0:
            raise ValueError("Укажите положительный масштаб в мм/пиксель через --pixel-size.")
        ellipse = fit_mask_ellipse(mask)
        hc = calculate_circumference_mm(ellipse, scale)
        panel = make_panel(path.name, image, mask, annotation, ellipse, hc, reference, source)
        panel.save(output, format="PNG")
    except (OSError, ValueError, cv2.error) as error:
        parser.exit(1, f"Ошибка: {error}\n")
    print(f"{path.name} | HC = {hc:.6f} мм")
    if reference is not None:
        print(f"Эталон = {reference:.2f} мм | Ошибка = {hc-reference:+.6f} мм")
    print(output.resolve())


if __name__ == "__main__":
    main()
