import argparse
import csv
import hashlib
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

from PIL import Image


METADATA_FILE = "training_set_pixel_size_and_HC.csv"
METADATA_COLUMNS = ["filename", "pixel size(mm)", "head circumference (mm)"]
EXPECTED_PAIRS = 999
FRAME_NAME = re.compile(r"([0-9]{3})_[0-9]*HC\.png")


class Frame(NamedTuple):
    filename: str
    image_path: str
    annotation_path: str
    group: str
    pixel_size_mm: float
    hc_true_mm: float


def read_metadata(data_dir: Path) -> list[Frame]:
    frames = []
    with (data_dir / METADATA_FILE).open(encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file, strict=True)
        if next(reader, None) != METADATA_COLUMNS:
            raise ValueError(f"Неожиданные столбцы в {METADATA_FILE}")

        for line, row in enumerate(reader, start=2):
            if len(row) != len(METADATA_COLUMNS):
                raise ValueError(f"Ожидалось три поля в строке {line} файла {METADATA_FILE}")

            filename, scale, reference = row
            match = FRAME_NAME.fullmatch(filename)
            if match is None:
                raise ValueError(f"Неожиданное имя снимка в строке {line} — {filename!r}")

            try:
                pixel_size_mm = float(scale)
                hc_true_mm = float(reference)
            except ValueError as error:
                raise ValueError(f"Некорректный размер пикселя или HC для {filename}") from error
            if any(not math.isfinite(value) or value <= 0 for value in (pixel_size_mm, hc_true_mm)):
                raise ValueError(f"Размер пикселя и HC должны быть конечными и положительными для {filename}")

            frames.append(Frame(
                filename=filename,
                image_path=f"training_set/{filename}",
                annotation_path=f"training_set/{Path(filename).stem}_Annotation.png",
                group=match[1],
                pixel_size_mm=pixel_size_mm,
                hc_true_mm=hc_true_mm,
            ))
    return sorted(frames, key=lambda frame: frame.filename)


def check_filenames(data_dir: Path, frames: list[Frame]) -> None:
    image_dir = data_dir / "training_set"
    png_names = {
        path.name for path in image_dir.iterdir()
        if path.suffix.lower() == ".png" and path.is_file()
    }
    image_counts = Counter(frame.filename for frame in frames)
    image_names = set(image_counts)
    annotation_names = {Path(frame.annotation_path).name for frame in frames}
    duplicate_names = {name for name, count in image_counts.items() if count > 1}

    issues = []
    if len(frames) != EXPECTED_PAIRS:
        issues.append(f"Ожидалось {EXPECTED_PAIRS} строк в CSV, получено {len(frames)}")
    for description, names in (
        ("Дубликаты имён в CSV", duplicate_names),
        ("Отсутствующие снимки", image_names - png_names),
        ("Отсутствующие аннотации", annotation_names - png_names),
        ("PNG без записи в CSV", png_names - image_names - annotation_names),
    ):
        if names:
            examples = ", ".join(sorted(names)[:10])
            issues.append(f"{description} ({len(names)}) — {examples}")
    if issues:
        raise ValueError("\n".join(issues))


def png_signature(path: Path):
    with Image.open(path, formats=["PNG"]) as image:
        return image.size, image.mode, hashlib.sha256(image.tobytes()).digest()


def check_pairs(data_dir: Path, frames: list[Frame]) -> dict[str, list[list[str]]]:
    images = defaultdict(list)
    annotations = defaultdict(list)
    for frame in frames:
        image = png_signature(data_dir / frame.image_path)
        annotation = png_signature(data_dir / frame.annotation_path)
        if image[0] != annotation[0]:
            raise ValueError(f"Размеры снимка и аннотации различаются для {frame.filename}")
        images[image].append(frame.filename)
        annotations[annotation].append(frame.filename)

    return {
        "снимков с одинаковыми пикселями": [names for names in images.values() if len(names) > 1],
        "кадров с одинаковыми аннотациями": [names for names in annotations.values() if len(names) > 1],
    }


def write_index(path: Path, frames: list[Frame]) -> None:
    with TemporaryDirectory(dir=path.parent) as directory:
        draft = Path(directory) / path.name
        with draft.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(Frame._fields)
            writer.writerows(frames)
        draft.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Проверка 999 обучающих пар HC18 v2 и сборка индекса.")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "HC18")
    args = parser.parse_args()
    index_path = args.data_dir / "frame_index.csv"

    try:
        frames = read_metadata(args.data_dir)
        check_filenames(args.data_dir, frames)
        duplicate_groups = check_pairs(args.data_dir, frames)
        write_index(index_path, frames)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"Ошибка сборки индекса\n{error}\n")

    print(f"Проверено {len(frames)} пар в {len({frame.group for frame in frames})} группах.")
    print("Повторяющиеся имена, пропущенные файлы и PNG без записи в CSV — 0.")
    for description, groups in duplicate_groups.items():
        print(f"Групп {description} — {len(groups)}.")
        for names in groups:
            print(f"  {', '.join(names)}")
    print(f"Индекс сохранён в {index_path}")


if __name__ == "__main__":
    main()
