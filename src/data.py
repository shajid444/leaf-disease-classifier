import json
import random
from pathlib import Path

import numpy as np
import torch
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode
from torch.utils.data import Subset
from sklearn.model_selection import train_test_split
from PIL import Image, ImageOps


SEED = 42
IMAGE_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
PADDING_COLOR = (245, 245, 245)


class ResizeWithPadding:
    def __init__(self, size=IMAGE_SIZE, fill=PADDING_COLOR):
        self.size = size
        self.fill = fill

    def __call__(self, image):
        image = ImageOps.exif_transpose(image).convert("RGB")
        width, height = image.size
        scale = self.size / max(width, height)
        resized_width = max(1, round(width * scale))
        resized_height = max(1, round(height * scale))
        resized = image.resize(
            (resized_width, resized_height),
            resample=Image.Resampling.BILINEAR,
        )

        canvas = Image.new("RGB", (self.size, self.size), self.fill)
        left = (self.size - resized_width) // 2
        top = (self.size - resized_height) // 2
        canvas.paste(resized, (left, top))
        return canvas


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def create_split(dataset_path, output_path=None, seed=SEED):
    dataset = datasets.ImageFolder(root=str(dataset_path))
    indices = list(range(len(dataset)))
    labels = dataset.targets

    train_indices, temp_indices = train_test_split(
        indices,
        test_size=0.30,
        random_state=seed,
        stratify=labels,
    )
    temp_labels = [labels[index] for index in temp_indices]
    val_indices, test_indices = train_test_split(
        temp_indices,
        test_size=0.50,
        random_state=seed,
        stratify=temp_labels,
    )

    split = {
        "seed": seed,
        "class_names": dataset.classes,
        "train_indices": train_indices,
        "val_indices": val_indices,
        "test_indices": test_indices,
    }

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(split, indent=2), encoding="utf-8")

    return split


def get_train_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def get_train_transform_no_rotation():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def get_eval_transform(size=IMAGE_SIZE, mean=MEAN, std=STD):
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


def get_aspect_train_transform():
    return transforms.Compose([
        ResizeWithPadding(),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(
            10,
            interpolation=InterpolationMode.BILINEAR,
            fill=PADDING_COLOR,
        ),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def get_aspect_eval_transform(size=IMAGE_SIZE, mean=MEAN, std=STD):
    return transforms.Compose([
        ResizeWithPadding(size=size),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


def create_subsets(dataset_path):
    split = create_split(dataset_path)
    train_data = datasets.ImageFolder(
        root=str(dataset_path), transform=get_train_transform()
    )
    val_data = datasets.ImageFolder(
        root=str(dataset_path), transform=get_eval_transform()
    )
    test_data = datasets.ImageFolder(
        root=str(dataset_path), transform=get_eval_transform()
    )

    return (
        train_data,
        val_data,
        test_data,
        split,
        {
            "train": Subset(train_data, split["train_indices"]),
            "val": Subset(val_data, split["val_indices"]),
            "test": Subset(test_data, split["test_indices"]),
        },
    )
