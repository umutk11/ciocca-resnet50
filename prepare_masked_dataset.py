from __future__ import annotations

import argparse
import csv
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from mat_utils import collect_strings, load_annotations_map, parse_first_variable


def slugify(label: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "_", label).strip("_").lower()
    return slug or "class"


def flatten_table(table: dict[str, Any]) -> list[list[Any]]:
    rows, cols = table["dims"]
    values = table["values"]
    return [[values[row + rows * col] for col in range(cols)] for row in range(rows)]


def bbox_bounds(bbox: list[float], width: int, height: int, margin: float) -> tuple[int, int, int, int]:
    xs = bbox[0::2]
    ys = bbox[1::2]
    left = max(0, int(min(xs)))
    top = max(0, int(min(ys)))
    right = min(width, int(max(xs)))
    bottom = min(height, int(max(ys)))

    if margin > 0:
        box_w = right - left
        box_h = bottom - top
        pad_x = int(round(box_w * margin))
        pad_y = int(round(box_h * margin))
        left = max(0, left - pad_x)
        top = max(0, top - pad_y)
        right = min(width, right + pad_x)
        bottom = min(height, bottom + pad_y)

    return left, top, max(left + 1, right), max(top + 1, bottom)


def pad_resize_black(image: Image.Image, output_size: int) -> Image.Image:
    image = image.convert("RGB")
    width, height = image.size
    scale = min(output_size / width, output_size / height)
    new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    resized = image.resize(new_size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (output_size, output_size), (0, 0, 0))
    offset = ((output_size - new_size[0]) // 2, (output_size - new_size[1]) // 2)
    canvas.paste(resized, offset)
    return canvas


def make_masked_crop(
    image: Image.Image,
    polygon: list[float],
    bbox: list[float],
    output_size: int,
    margin: float,
) -> Image.Image:
    image = image.convert("RGB")
    width, height = image.size
    points = [(float(polygon[i]), float(polygon[i + 1])) for i in range(0, len(polygon), 2)]

    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    draw.polygon(points, fill=255)

    black = Image.new("RGB", (width, height), (0, 0, 0))
    masked = Image.composite(image, black, mask)
    crop_box = bbox_bounds(bbox, width, height, margin)
    return pad_resize_black(masked.crop(crop_box), output_size)


def resolve_image_path(image_dir: Path, image_id: str) -> Path | None:
    exact_path = image_dir / f"{image_id}.jpg"
    if exact_path.exists():
        return exact_path
    matches = sorted(image_dir.glob(f"{image_id}*.jpg"))
    return matches[0] if len(matches) == 1 else None


def choose_validation_images(
    image_labels: dict[str, Counter[str]],
    val_fraction: float,
    seed: int,
) -> set[str]:
    rng = random.Random(seed)
    images = list(image_labels)
    rng.shuffle(images)

    target_image_count = max(1, round(len(images) * val_fraction))
    total_counts = Counter()
    for counts in image_labels.values():
        total_counts.update(counts)
    target_counts = {label: max(1, round(count * val_fraction)) for label, count in total_counts.items()}

    selected: set[str] = set()
    selected_counts = Counter()

    def score(image_id: str) -> tuple[float, float]:
        labels = image_labels[image_id]
        deficit_score = 0.0
        rare_score = 0.0
        for label, count in labels.items():
            deficit = max(0, target_counts[label] - selected_counts[label])
            deficit_score += deficit * count
            rare_score += count / max(1, total_counts[label])
        return deficit_score, rare_score

    while len(selected) < target_image_count:
        candidates = []
        for image_id in images:
            if image_id in selected:
                continue
            would_select_all_of_a_class = False
            for label, count in image_labels[image_id].items():
                if total_counts[label] > 1 and selected_counts[label] + count >= total_counts[label]:
                    would_select_all_of_a_class = True
                    break
            if not would_select_all_of_a_class:
                candidates.append(image_id)
        if not candidates:
            break
        best = max(candidates, key=score)
        selected.add(best)
        selected_counts.update(image_labels[best])

    return selected


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def prepare_dataset(args: argparse.Namespace) -> None:
    root = Path(args.root)
    output_dir = Path(args.output_dir)
    image_dir = root / "original"

    final_labels = collect_strings(parse_first_variable(root / "final_food_list.mat"))
    final_label_set = set(final_labels)
    label_to_id = {label: index for index, label in enumerate(final_labels)}
    class_dirs = {label: f"{label_to_id[label]:02d}_{slugify(label)}" for label in final_labels}

    train_images = set(collect_strings(parse_first_variable(root / "TrainingSet.mat")))
    test_images = set(collect_strings(parse_first_variable(root / "TestSet.mat")))
    annotation_keys, annotation_values = load_annotations_map(root / "annotations.mat")

    rows: list[dict[str, Any]] = []
    train_image_labels: dict[str, Counter[str]] = defaultdict(Counter)
    skipped_not_final = 0
    skipped_no_split = 0

    for image_id, table in zip(annotation_keys, annotation_values):
        if image_id in train_images:
            base_split = "train"
        elif image_id in test_images:
            base_split = "test"
        else:
            skipped_no_split += 1
            continue

        for instance_index, row in enumerate(flatten_table(table)):
            label = row[1]
            if label not in final_label_set:
                skipped_not_final += 1
                continue
            record = {
                "image_id": image_id,
                "instance_index": instance_index,
                "base_split": base_split,
                "label": label,
                "label_id": label_to_id[label],
                "item_name": row[2],
                "boundary_type": row[3],
                "polygon": [float(x) for x in row[4]],
                "bbox": [float(x) for x in row[5]],
            }
            rows.append(record)
            if base_split == "train":
                train_image_labels[image_id][label] += 1

    val_images = choose_validation_images(train_image_labels, args.val_fraction, args.seed)

    if output_dir.exists() and args.overwrite:
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for split in ("train", "val", "test"):
        for class_dir in class_dirs.values():
            (output_dir / split / class_dir).mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    split_counts = Counter()
    class_counts = Counter()
    missing_images = Counter()

    for record in rows:
        split = record["base_split"]
        if split == "train" and record["image_id"] in val_images:
            split = "val"

        image_path = resolve_image_path(image_dir, record["image_id"])
        if image_path is None:
            missing_images[record["image_id"]] += 1
            continue

        with Image.open(image_path) as image:
            crop = make_masked_crop(
                image=image,
                polygon=record["polygon"],
                bbox=record["bbox"],
                output_size=args.image_size,
                margin=args.margin,
            )

        class_dir = class_dirs[record["label"]]
        filename = f"{record['image_id']}_{record['instance_index']:02d}.jpg"
        relative_path = Path(split) / class_dir / filename
        crop.save(output_dir / relative_path, quality=args.jpeg_quality, optimize=True)

        split_counts[split] += 1
        class_counts[(split, record["label"])] += 1
        manifest_rows.append(
            {
                "split": split,
                "image_id": record["image_id"],
                "instance_index": record["instance_index"],
                "label": record["label"],
                "label_id": record["label_id"],
                "class_dir": class_dir,
                "item_name": record["item_name"],
                "source_image": image_path.name,
                "path": str(relative_path).replace("\\", "/"),
            }
        )

    with (output_dir / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "split",
                "image_id",
                "instance_index",
                "label",
                "label_id",
                "class_dir",
                "item_name",
                "source_image",
                "path",
            ],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    write_json(
        output_dir / "labels.json",
        {
            "labels": final_labels,
            "label_to_id": label_to_id,
            "class_dirs": class_dirs,
        },
    )
    write_json(
        output_dir / "summary.json",
        {
            "output_dir": str(output_dir),
            "image_size": args.image_size,
            "val_fraction": args.val_fraction,
            "seed": args.seed,
            "num_classes": len(final_labels),
            "num_examples": len(manifest_rows),
            "split_counts": dict(split_counts),
            "skipped_instances_not_in_final_food_list": skipped_not_final,
            "skipped_images_not_in_official_split": skipped_no_split,
            "missing_images": dict(missing_images),
            "class_counts_by_split": {
                f"{split}/{label}": count for (split, label), count in sorted(class_counts.items())
            },
        },
    )

    print(f"Prepared {len(manifest_rows)} masked crops in {output_dir}")
    print(f"Split counts: {dict(split_counts)}")
    print(f"Skipped instances outside final_food_list: {skipped_not_final}")
    print(f"Skipped images outside official train/test split: {skipped_no_split}")
    if missing_images:
        print(f"Missing images skipped: {dict(missing_images)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create masked crop classification data from UNIMIB annotations.")
    parser.add_argument("--root", default=".", help="Dataset root containing original/ and .mat files.")
    parser.add_argument("--output-dir", default="processed_masked_resnet50", help="Output dataset directory.")
    parser.add_argument("--image-size", type=int, default=224, help="Final square image size.")
    parser.add_argument("--val-fraction", type=float, default=0.15, help="Tray-level validation fraction from official train.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for validation split.")
    parser.add_argument("--margin", type=float, default=0.0, help="Optional bbox margin fraction before pad+resize.")
    parser.add_argument("--jpeg-quality", type=int, default=95, help="Saved crop JPEG quality.")
    parser.add_argument("--overwrite", action="store_true", help="Replace output directory if it already exists.")
    return parser.parse_args()


if __name__ == "__main__":
    prepare_dataset(parse_args())
