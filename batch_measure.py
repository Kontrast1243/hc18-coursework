import argparse
import csv
import math
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import cv2

from hc_metrics import calculate_circumference_mm, fit_mask_ellipse, mask_overlap
from read_data import fill_contour
from single_image import read_gray


ROOT = Path(__file__).resolve().parent
HC_ERROR_CAP_PCT = 5.0
FIELDS = (
    "filename", "mask_source", "pixel_size_mm", "hc_true_mm", "hc_pred_mm",
    "error_mm", "abs_error_mm", "dice", "iou", "major_axis_px", "minor_axis_px",
    "status", "detail", "penalized_hc_error_pct",
)


def positive_number(value):
    if not value:
        raise ValueError("Отсутствует числовое значение в индексе")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"Ожидалось положительное конечное число, получено {value!r}")
    return number


def load_mask(path, size):
    mask = read_gray(path)
    if mask.size != size:
        raise ValueError(f"Размер {mask.size} отличается от размера снимка {size}")
    return mask.point(lambda p: 255 if p else 0)


def measure_frame(filename, metadata, data_dir, masks_dir):
    row = {"filename": filename, "mask_source": "external" if masks_dir else "expert",
           "status": "metadata_error"}
    try:
        if metadata is None:
            raise ValueError("Кадр отсутствует в индексе")
        if metadata["hc_true_mm"]:
            row["hc_true_mm"] = positive_number(metadata["hc_true_mm"])
        row["pixel_size_mm"] = positive_number(metadata["pixel_size_mm"])
        row["status"] = "image_error"
        size = read_gray(data_dir / (metadata["image_path"] or "")).size
        annotation_path = data_dir / (metadata["annotation_path"] or "")
        reference = None
        if masks_dir is None or annotation_path.is_file():
            row["status"] = "annotation_error"
            try:
                reference = fill_contour(load_mask(annotation_path, size))
            except (OSError, ValueError, cv2.error) as error:
                if masks_dir is None:
                    raise
                row["detail"] = f"Экспертная граница: {error}"
        if masks_dir is None:
            mask = reference
        else:
            row["status"] = "mask_error"
            mask = load_mask(masks_dir / filename, size)
        if reference is not None:
            row["dice"], row["iou"] = mask_overlap(mask, reference)
        if not mask.getbbox():
            row["status"] = "empty_mask"
            raise ValueError("Маска пуста")
        row["status"] = "ellipse_error"
        ellipse = fit_mask_ellipse(mask)
        row["major_axis_px"], row["minor_axis_px"] = sorted(ellipse[1], reverse=True)
        predicted = calculate_circumference_mm(ellipse, row["pixel_size_mm"])
        if not math.isfinite(predicted) or predicted <= 0:
            raise ValueError("Расчёт HC дал некорректную окружность")
        row["hc_pred_mm"] = predicted
        if "hc_true_mm" in row:
            row["error_mm"] = row["hc_pred_mm"] - row["hc_true_mm"]
            row["abs_error_mm"] = abs(row["error_mm"])
            row["penalized_hc_error_pct"] = min(
                row["abs_error_mm"] / row["hc_true_mm"] * 100, HC_ERROR_CAP_PCT
            )
        row["status"] = "ok"
    except (OSError, ValueError, cv2.error) as error:
        row["detail"] = str(error)
        row["penalized_hc_error_pct"] = HC_ERROR_CAP_PCT
    return row


def run_batch(data_dir, split, masks_dir, output):
    if masks_dir is not None and not masks_dir.is_dir():
        raise ValueError(f"--masks-dir должен указывать на существующую папку с масками: {masks_dir}")
    index_path = data_dir / "frame_index.csv"
    if output.suffix.lower() != ".csv" or output.resolve() in {
        index_path.resolve(), split.resolve(), (data_dir / "training_set_pixel_size_and_HC.csv").resolve()
    }:
        raise ValueError("Для результата нужен отдельный файл CSV")
    filenames = split.read_text(encoding="utf-8-sig").splitlines()
    if not filenames or len(set(filenames)) != len(filenames) or any(
        not name or Path(name).name != name for name in filenames
    ):
        raise ValueError("Выборка должна содержать уникальные имена файлов, по одному на строку")
    with index_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"filename", "image_path", "annotation_path", "pixel_size_mm", "hc_true_mm"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError("Проверьте столбцы в frame_index.csv")
        metadata = {frame["filename"]: frame for frame in reader}
    rows = [measure_frame(name, metadata.get(name), data_dir, masks_dir) for name in filenames]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        draft = Path(temporary) / "measurements.csv"
        with draft.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        draft.replace(output)
    return rows


def main():
    parser = argparse.ArgumentParser(description="Измерить HC для каждого кадра выборки и сохранить CSV")
    parser.add_argument("--split", type=Path, default=ROOT / "splits/validation.txt")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "HC18")
    parser.add_argument("--masks-dir", type=Path, help="Папка бинарных масок с именами исходных кадров")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or Path("results") / f"{args.split.stem}.csv"
    try:
        rows = run_batch(args.data_dir, args.split, args.masks_dir, output)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"Ошибка пакетной обработки: {error}\n")
    successes = sum(row["status"] == "ok" for row in rows)
    errors = [row["abs_error_mm"] for row in rows if "abs_error_mm" in row]
    print(f"Кадров: {len(rows)} | Измерено: {successes} | Неудач: {len(rows) - successes}")
    if errors:
        print(f"MAE по {len(errors)} парам: {mean(errors):.3f} мм")
    print(output.resolve())


if __name__ == "__main__":
    main()
