from pathlib import Path

from PIL import Image
from torchvision import datasets
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = ROOT / "dataset" / "raw"
RESULTS_PATH = ROOT / "results"


def main():
    dataset = datasets.ImageFolder(root=str(DATASET_PATH))
    counts = [dataset.targets.count(index) for index in range(len(dataset.classes))]

    RESULTS_PATH.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 5))
    bars = plt.bar(dataset.classes, counts)
    plt.title("Dataset Class Distribution")
    plt.xlabel("Disease Class")
    plt.ylabel("Number of Images")
    plt.xticks(rotation=20, ha="right")
    for bar, count in zip(bars, counts):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                 str(count), ha="center")
    plt.tight_layout()
    plt.savefig(RESULTS_PATH / "dataset_distribution.png", dpi=150)
    plt.close()

    fig, axes = plt.subplots(1, len(dataset.classes), figsize=(12, 4))
    if len(dataset.classes) == 1:
        axes = [axes]

    for axis, class_name in zip(axes, dataset.classes):
        class_index = dataset.class_to_idx[class_name]
        sample_path = next(
            path for path, label in dataset.imgs if label == class_index
        )
        with Image.open(sample_path) as image:
            axis.imshow(image.convert("RGB"))
        axis.set_title(class_name)
        axis.axis("off")

    fig.tight_layout()
    fig.savefig(RESULTS_PATH / "sample_images.png", dpi=150)
    plt.close(fig)

    print("Saved dataset_distribution.png and sample_images.png")


if __name__ == "__main__":
    main()
