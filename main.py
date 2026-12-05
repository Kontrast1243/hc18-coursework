"""Готовит CSV с предсказанными эллипсами для официального теста HC18."""

import argparse
import csv
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch

from postprocess_mask import measure_frame, postprocess_mask
from read_data import pad_image, read_gray


ROOT = Path(__file__).resolve().parent
SERIES = Path("hc18_scratch_v1/full")
RUN = "fpn_base"
COLUMNS = ("filename", "center_x_mm", "center_y_mm", "semi_axes_a_mm",
           "semi_axes_b_mm", "angle_rad")


def read_test_set(data_dir):
    """Читает масштабы и проверяет состав официальной выборки HC18 v2."""
    frames = {}
    with (data_dir / "test_set_pixel_size.csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"filename", "pixel size(mm)"}.issubset(reader.fieldnames or ()):
            raise ValueError("Проверьте заголовок test_set_pixel_size.csv")
        for row in reader:
            name = row["filename"]
            if not name or Path(name).name != name or name in frames:
                raise ValueError(f"Некорректное или повторное имя снимка: {name!r}")
            scale = float(row["pixel size(mm)"])
            if not math.isfinite(scale) or scale <= 0:
                raise ValueError(f"{name}: нужен положительный масштаб в мм/пиксель")
            frames[name] = scale

    images = {path.name for path in (data_dir / "test_set").glob("*.png") if path.is_file()}
    if len(frames) != 335 or images != frames.keys():
        raise ValueError("В test_set/ и test_set_pixel_size.csv должны быть одни и те же 335 снимков")
    return frames


def load_fpn(device):
    model = smp.FPN(encoder_name="resnet18", encoder_weights=None,
                    in_channels=1, classes=1, activation=None)
    weights = ROOT / "checkpoints" / SERIES / RUN / "best.pt"
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval()


@torch.inference_mode()
def predict_ellipse(model, device, path, pixel_size_mm, settings):
    image, (left, top, right, bottom) = pad_image(read_gray(path))
    pixels = torch.from_numpy(np.array(image)).to(device, dtype=torch.float32)
    logits = model(pixels[None, None] / 255.0)[0, 0, top:bottom, left:right]
    probabilities = logits.sigmoid().cpu().numpy()
    mask = postprocess_mask(probabilities, **settings)
    ellipse, _ = measure_frame(mask, pixel_size_mm)
    return ellipse


def submission_row(name, ellipse, pixel_size_mm):
    (cx, cy), (width, height), angle = ellipse
    # OpenCV задаёт угол оси width. HC18 задаёт угол длинной полуоси.
    if height > width:
        width, height = height, width
        angle += 90
    return (name, cx * pixel_size_mm, cy * pixel_size_mm,
            width * pixel_size_mm / 2, height * pixel_size_mm / 2,
            math.radians(angle % 180))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "HC18",
                        help="каталог с test_set/ и test_set_pixel_size.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "submission.csv",
                        help="путь для итогового CSV")
    args = parser.parse_args()
    frames = read_test_set(args.data_dir)
    with (ROOT / "results" / SERIES / "selection.json").open(encoding="utf-8") as stream:
        settings = json.load(stream)["settings_by_run"][RUN]
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    model = load_fpn(device)
    print(f"Модель {RUN}, устройство {device}, снимков {len(frames)}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        draft = Path(temp) / "submission.csv"
        with draft.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(COLUMNS)
            for i, (name, scale) in enumerate(frames.items(), 1):
                try:
                    ellipse = predict_ellipse(model, device, args.data_dir / "test_set" / name,
                                              scale, settings)
                except (ValueError, OSError, cv2.error, RuntimeError) as error:
                    raise RuntimeError(f"Не удалось измерить {name}: {error}") from error
                writer.writerow(submission_row(name, ellipse, scale))
                if i % 50 == 0:
                    print(f"Обработано {i}/{len(frames)}", flush=True)
        draft.replace(args.output)
    print(f"Записано {len(frames)} измерений: {args.output}")


if __name__ == "__main__":
    main()
