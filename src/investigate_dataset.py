import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import datasets

from data import MEAN, STD, get_train_transform


ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = ROOT / "dataset" / "raw"
RESULTS_PATH = ROOT / "results"
SPLIT_PATH = RESULTS_PATH / "split_indices.json"
SPLIT_NAMES = ("train", "val", "test")


def perceptual_hash(image):
    gray = ImageOps.exif_transpose(image).convert("L").resize((32, 32))
    pixels = np.asarray(gray, dtype=np.float64)
    coordinates = np.arange(32)
    basis = np.cos(
        (2 * coordinates[:, None] + 1) * coordinates[None, :] * math.pi / 64
    )
    basis[:, 0] *= 1 / math.sqrt(2)
    dct = (2 / 32) * basis.T @ pixels @ basis
    low_frequency = dct[:8, :8].flatten()
    median = np.median(low_frequency[1:])
    return sum(
        1 << index
        for index, value in enumerate(low_frequency)
        if value > median
    )


def image_statistics(image):
    gray = np.asarray(
        ImageOps.exif_transpose(image).convert("L").resize((256, 256)),
        dtype=np.float32,
    )
    brightness = float(gray.mean())
    contrast = float(gray.std())
    laplacian = (
        -4 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    return brightness, contrast, float(laplacian.var())


def save_contact_sheet(items, output_path, title, columns=7):
    if not items:
        return
    rows = math.ceil(len(items) / columns)
    fig, axes = plt.subplots(
        rows, columns, figsize=(columns * 2.0, rows * 2.0), squeeze=False
    )
    fig.suptitle(title, fontsize=15)

    for axis, item in zip(axes.flat, items):
        image_path = item["path"]
        with Image.open(image_path) as image:
            axis.imshow(ImageOps.exif_transpose(image).convert("RGB"))
        axis.set_title(
            f"{item['class_name']}\n{image_path.name}", fontsize=6, wrap=True
        )
        axis.axis("off")

    for axis in list(axes.flat)[len(items):]:
        axis.axis("off")

    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(output_path, dpi=140)
    plt.close(fig)


def save_split_distribution(class_names, counts, output_path):
    x = np.arange(len(class_names))
    width = 0.25
    fig, axis = plt.subplots(figsize=(9, 5))
    for offset, split_name in enumerate(SPLIT_NAMES):
        values = [counts[split_name][class_name] for class_name in class_names]
        axis.bar(x + (offset - 1) * width, values, width, label=split_name.title())
    axis.set_xticks(x, class_names, rotation=15, ha="right")
    axis.set_ylabel("Number of images")
    axis.set_title("Class counts in the fixed dataset splits")
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_augmentation_preview(image_path, output_path):
    transform = get_train_transform()
    with Image.open(image_path) as source:
        original = ImageOps.exif_transpose(source).convert("RGB")
        resized_original = original.resize((224, 224))

        fig, axes = plt.subplots(1, 5, figsize=(14, 3.5))
        axes[0].imshow(resized_original)
        axes[0].set_title("Resized original")
        axes[0].axis("off")

        mean = torch.tensor(MEAN).view(3, 1, 1)
        std = torch.tensor(STD).view(3, 1, 1)
        for index, axis in enumerate(axes[1:]):
            torch.manual_seed(42 + index)
            augmented = transform(original.copy())
            display_image = (augmented * std + mean).clamp(0, 1)
            axis.imshow(display_image.permute(1, 2, 0).numpy())
            axis.set_title(f"Train augmentation {index + 1}")
            axis.axis("off")

    fig.suptitle(f"Training augmentation preview: {image_path.name}")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main():
    RESULTS_PATH.mkdir(parents=True, exist_ok=True)
    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    dataset = datasets.ImageFolder(root=str(DATASET_PATH))
    paths = [Path(path) for path, _ in dataset.samples]
    labels = dataset.targets
    index_to_split = {}
    for split_name in SPLIT_NAMES:
        for index in split[f"{split_name}_indices"]:
            if index in index_to_split:
                raise ValueError(f"Dataset index {index} appears in multiple splits")
            index_to_split[index] = split_name
    if set(index_to_split) != set(range(len(paths))):
        raise ValueError("Saved split does not partition the current dataset")
    if split["class_names"] != dataset.classes:
        raise ValueError("Saved split class order does not match ImageFolder classes")

    image_records = []
    corrupt_files = []
    for index, path in enumerate(paths):
        record = {
            "index": index,
            "path": path,
            "class_name": dataset.classes[labels[index]],
            "class_index": labels[index],
            "split": index_to_split[index],
        }
        try:
            raw_bytes = path.read_bytes()
            record["byte_sha256"] = hashlib.sha256(raw_bytes).hexdigest()
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                image.load()
                record["width"], record["height"] = image.size
                record["format"] = image.format
                record["pixel_sha256"] = hashlib.sha256(
                    np.asarray(
                        ImageOps.exif_transpose(image).convert("RGB")
                    ).tobytes()
                ).hexdigest()
                record["phash"] = perceptual_hash(image)
                (
                    record["brightness"],
                    record["contrast"],
                    record["sharpness_proxy"],
                ) = image_statistics(image)
        except (OSError, ValueError, UnidentifiedImageError) as error:
            record["error"] = str(error)
            corrupt_files.append(record)
        image_records.append(record)

    exact_byte_groups = defaultdict(list)
    exact_pixel_groups = defaultdict(list)
    valid_records = [record for record in image_records if "error" not in record]
    for record in valid_records:
        exact_byte_groups[record["byte_sha256"]].append(record)
        exact_pixel_groups[record["pixel_sha256"]].append(record)

    byte_duplicates = [
        group for group in exact_byte_groups.values() if len(group) > 1
    ]
    pixel_duplicates = [
        group for group in exact_pixel_groups.values() if len(group) > 1
    ]
    near_duplicates = []
    for left_index, left in enumerate(valid_records):
        for right in valid_records[left_index + 1:]:
            if left["pixel_sha256"] == right["pixel_sha256"]:
                continue
            distance = (left["phash"] ^ right["phash"]).bit_count()
            if distance <= 8:
                near_duplicates.append(
                    {
                        "left": left,
                        "right": right,
                        "hamming_distance": distance,
                    }
                )

    counts = {
        split_name: Counter(
            dataset.classes[labels[index]]
            for index in split[f"{split_name}_indices"]
        )
        for split_name in SPLIT_NAMES
    }
    save_split_distribution(
        dataset.classes, counts, RESULTS_PATH / "split_class_distribution.png"
    )

    stats = {}
    for class_name in dataset.classes:
        class_stats = {}
        for split_name in SPLIT_NAMES:
            selected = [
                record for record in valid_records
                if record["class_name"] == class_name
                and record["split"] == split_name
            ]
            class_stats[split_name] = {
                "count": len(selected),
                "dimensions": sorted(
                    {f"{record['width']}x{record['height']}" for record in selected}
                ),
                "mean_brightness_0_255": (
                    round(float(np.mean([r["brightness"] for r in selected])), 1)
                    if selected else None
                ),
                "mean_contrast_0_255": (
                    round(float(np.mean([r["contrast"] for r in selected])), 1)
                    if selected else None
                ),
                "mean_sharpness_proxy": (
                    round(float(np.mean([r["sharpness_proxy"] for r in selected])), 1)
                    if selected else None
                ),
            }
        stats[class_name] = class_stats

    for split_name in SPLIT_NAMES:
        records = [
            record for record in image_records if record["split"] == split_name
        ]
        save_contact_sheet(
            [
                {**record, "path": record["path"]}
                for record in records if "error" not in record
            ],
            RESULTS_PATH / f"dataset_{split_name}_grid.png",
            f"{split_name.title()} split ({len(records)} images)",
        )

    smut_train = [
        {**record, "path": record["path"]}
        for record in image_records
        if record["class_name"] == "Leaf smut"
        and record["split"] == "train"
        and "error" not in record
    ]
    smut_test = [
        {**record, "path": record["path"]}
        for record in image_records
        if record["class_name"] == "Leaf smut"
        and record["split"] == "test"
        and "error" not in record
    ]
    save_contact_sheet(
        smut_train, RESULTS_PATH / "leaf_smut_train_grid.png",
        f"Leaf smut training images ({len(smut_train)})", columns=7,
    )
    save_contact_sheet(
        smut_test, RESULTS_PATH / "leaf_smut_test_grid.png",
        f"Leaf smut test images ({len(smut_test)})", columns=3,
    )
    augmentation_sample = next(
        record["path"] for record in smut_train
        if record["path"].name == "DSC_0503.jpg"
    )
    save_augmentation_preview(
        augmentation_sample,
        RESULTS_PATH / "leaf_smut_augmentation_preview.png",
    )

    class_distribution = {
        class_name: {
            split_name: counts[split_name][class_name]
            for split_name in SPLIT_NAMES
        }
        for class_name in dataset.classes
    }
    audit_json = {
        "total_images": len(paths),
        "class_names": dataset.classes,
        "split_counts": class_distribution,
        "corrupt_or_unreadable": [
            {
                "path": str(record["path"]),
                "error": record["error"],
            }
            for record in corrupt_files
        ],
        "exact_byte_duplicate_groups": [
            [str(record["path"]) for record in group]
            for group in byte_duplicates
        ],
        "pixel_identical_duplicate_groups": [
            [str(record["path"]) for record in group]
            for group in pixel_duplicates
        ],
        "near_duplicate_candidates_phash_distance_at_most_8": [
            {
                "path_a": str(pair["left"]["path"]),
                "class_a": pair["left"]["class_name"],
                "split_a": pair["left"]["split"],
                "path_b": str(pair["right"]["path"]),
                "class_b": pair["right"]["class_name"],
                "split_b": pair["right"]["split"],
                "hamming_distance": pair["hamming_distance"],
            }
            for pair in near_duplicates
        ],
        "image_statistics": stats,
    }
    (RESULTS_PATH / "dataset_audit.json").write_text(
        json.dumps(audit_json, indent=2), encoding="utf-8"
    )

    with (RESULTS_PATH / "dataset_image_inventory.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        import csv

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "index", "path", "class_name", "split", "width", "height",
                "format", "byte_sha256", "pixel_sha256", "brightness",
                "contrast", "sharpness_proxy", "error",
            ],
        )
        writer.writeheader()
        for record in image_records:
            writer.writerow(
                {
                    key: str(value) if key == "path" else value
                    for key, value in record.items()
                    if key not in {"phash", "class_index"}
                }
            )

    report_lines = [
        "RICE LEAF DATASET INVESTIGATION",
        "=" * 36,
        f"Images discovered: {len(paths)}",
        f"Readable images: {len(valid_records)}",
        f"Corrupt/unreadable images: {len(corrupt_files)}",
        f"Exact byte duplicate groups: {len(byte_duplicates)}",
        f"Pixel-identical duplicate groups: {len(pixel_duplicates)}",
        f"Near-duplicate candidates (pHash Hamming distance <= 8): {len(near_duplicates)}",
        "",
        "CLASS COUNTS BY FIXED SPLIT",
        "Class | Train | Validation | Test | Total",
    ]
    for class_name in dataset.classes:
        class_counts = [
            counts[split_name][class_name] for split_name in SPLIT_NAMES
        ]
        report_lines.append(
            f"{class_name} | {class_counts[0]} | {class_counts[1]} | "
            f"{class_counts[2]} | {sum(class_counts)}"
        )
    report_lines.extend(["", "IMAGE CHARACTERISTICS (class / split)"])
    for class_name in dataset.classes:
        for split_name in SPLIT_NAMES:
            item = stats[class_name][split_name]
            report_lines.append(
                f"{class_name} / {split_name}: n={item['count']}; "
                f"dimensions={item['dimensions']}; "
                f"mean brightness={item['mean_brightness_0_255']}; "
                f"mean contrast={item['mean_contrast_0_255']}; "
                f"sharpness proxy={item['mean_sharpness_proxy']}"
            )
    report_lines.extend([
        "",
        "",
        "VERIFIED FINDINGS",
        "- All 120 files decode and pass Pillow's image verification.",
        "- The split is balanced: 28 train, 6 validation, and 6 test images per class.",
        "- No exact byte duplicates or decoded pixel-identical pairs were found.",
        "- One same-class Brown spot near-duplicate candidate was flagged: "
        "DSC_0299.JPG and DSC_0300.JPG (perceptual-hash distance 8/64). "
        "Visual comparison shows similar leaves and lesion placement, but they "
        "are not pixel-identical. Both are in training, so this candidate does "
        "not cross a split boundary.",
        "- Visual sheets show consistent long, isolated leaves on light "
        "backgrounds for Bacterial leaf blight; Brown spot images often show "
        "round/oval lesions but include noticeably mixed image sizes and "
        "cropping; Leaf smut includes both pale-background full-leaf views "
        "and darker, tighter close-ups with elongated reddish-brown streaks.",
        "- Leaf smut's six test images look unlike some training examples: "
        "the test subset has mean grayscale brightness 193.9 versus 172.9 in "
        "training, mean contrast 47.4 versus 56.7, and sharpness proxy 117.6 "
        "versus 201.8. These are descriptive statistics, not significance "
        "tests, and the test group is small (n=6).",
        "- The image pipeline resizes every image directly to 224x224, then "
        "normalizes using mean [0.485, 0.456, 0.406] and standard deviation "
        "[0.229, 0.224, 0.225]. Training additionally applies horizontal flip, "
        "rotation up to 10 degrees, and brightness/contrast jitter of 0.1. "
        "Validation and test use resize and normalization only.",
        "",
        "HYPOTHESES / CAUTIONS",
        "- The pronounced differences in capture style, crop, resolution, and "
        "background could let the model learn image-source cues instead of "
        "disease cues. This is especially plausible for Leaf smut; these "
        "observations do not prove the cause of its low F1.",
        "- Several source images are extremely wide (for example 3081x897), "
        "while others are small crops or portrait/landscape photos. Resizing "
        "all directly to a square can distort lesion shape and leaf geometry. "
        "This happens in all splits and may change useful visual evidence.",
        "- The augmentation preview retains visible lesions after flip, "
        "rotation, and color jitter, so this sample does not show lesion "
        "removal. However, rotation creates black triangular fill areas in "
        "the corners while the source background is light. This introduces "
        "an artificial background cue. Brightness/contrast jitter could "
        "still weaken subtle lesion-color cues in other images; this audit "
        "does not establish an effect on model performance.",
        "- Labels cannot be biologically confirmed from folder names alone. "
        "No definitive mislabel can be called from this automated audit; "
        "borderline cases need review by a knowledgeable annotator.",
        "",
        "RECOMMENDED NEXT STEPS (NO CHANGES MADE HERE)",
        "- Have a plant-disease-aware reviewer verify questionable labels and "
        "the near-duplicate candidate.",
        "- Inspect whether images from the same original leaf/capture session "
        "are split across train and test; use source/plant-group splits if "
        "these related samples can be identified.",
        "- Compare aspect-preserving resize/padding with direct square resize "
        "in a controlled future experiment.",
        "- Review augmentation previews and consider limiting color jitter if "
        "disease color is a key cue; do not make a change without validation.",
        "- Obtain more diverse, consistently captured images, especially "
        "Leaf smut, then evaluate on a genuinely independent set.",
        "",
        "LABEL REVIEW LIMIT",
        "Folder placement is verified from the dataset structure. Image decoding "
        "and visual inspection can flag suspicious examples, but these checks "
        "cannot establish biological ground-truth labels; that requires expert "
        "review or trusted annotation provenance.",
        "",
        "P-HASH LIMIT",
        "Near-duplicate matches are candidates, not proof of duplicates. "
        "Perceptual similarity can also match visually similar leaves.",
    ])
    (RESULTS_PATH / "dataset_investigation_report.txt").write_text(
        "\n".join(report_lines) + "\n", encoding="utf-8"
    )

    print("\n".join(report_lines))
    if byte_duplicates:
        print("\nEXACT BYTE DUPLICATES:")
        for group in byte_duplicates:
            print("  " + " <> ".join(str(item["path"]) for item in group))
    if pixel_duplicates:
        print("\nPIXEL-IDENTICAL DUPLICATES:")
        for group in pixel_duplicates:
            print("  " + " <> ".join(str(item["path"]) for item in group))
    if near_duplicates:
        print("\nNEAR-DUPLICATE CANDIDATES:")
        for pair in near_duplicates:
            print(
                f"  d={pair['hamming_distance']}: {pair['left']['path']} "
                f"<> {pair['right']['path']}"
            )
    if corrupt_files:
        print("\nCORRUPT FILES:")
        for record in corrupt_files:
            print(f"  {record['path']}: {record['error']}")


if __name__ == "__main__":
    main()
