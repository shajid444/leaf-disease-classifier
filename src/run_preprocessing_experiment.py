import argparse
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image, ImageOps
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from data import (
    IMAGE_SIZE,
    MEAN,
    PADDING_COLOR,
    ResizeWithPadding,
    SEED,
    STD,
    get_aspect_eval_transform,
    get_aspect_train_transform,
    get_eval_transform,
    set_seed,
)
from model import RiceCNN


ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = ROOT / "dataset" / "raw"
RESULTS_PATH = ROOT / "results"
SPLIT_PATH = RESULTS_PATH / "split_indices.json"
BASELINE_MODEL_PATH = ROOT / "models" / "rice_cnn.pth"
EXPERIMENT_MODEL_PATH = ROOT / "models" / "rice_cnn_preprocess_exp1.pth"
HISTORY_PATH = RESULTS_PATH / "preprocessing_experiment1_history.json"
COMPARISON_PATH = RESULTS_PATH / "preprocessing_experiment1_report.txt"
EPOCHS = 10
BATCH_SIZE = 16
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001


def evaluate(model, loader, criterion, device):
    model.eval()
    batch_losses = []
    actual_labels = []
    predicted_labels = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            batch_losses.append(criterion(outputs, labels.to(device)).item())
            predicted_labels.extend(outputs.argmax(dim=1).cpu().tolist())
            actual_labels.extend(labels.tolist())

    return {
        "loss": float(np.mean(batch_losses)),
        "accuracy": float(accuracy_score(actual_labels, predicted_labels)),
        "actual": actual_labels,
        "predicted": predicted_labels,
    }


def evaluate_checkpoint(checkpoint_path, transform, split, dataset, device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model = RiceCNN(num_classes=len(checkpoint["class_names"])).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    loader = DataLoader(
        Subset(dataset(root=str(DATASET_PATH), transform=transform),
               split["val_indices"]),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )
    return evaluate(model, loader, nn.CrossEntropyLoss(), device), checkpoint


def render_preprocessing_comparison(dataset, split):
    selected = {}
    train_indices = set(split["train_indices"])
    for index, (path, label) in enumerate(dataset.samples):
        if index in train_indices and label not in selected:
            selected[label] = (Path(path), label)
        if len(selected) == len(dataset.classes):
            break

    stretched = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    ])
    aspect_resize = ResizeWithPadding()
    train_transform = get_aspect_train_transform()

    fig, axes = plt.subplots(3, 4, figsize=(14, 10))
    column_titles = [
        "Original", "Existing stretch", "Aspect-preserving pad",
        "New training augmentation",
    ]
    for column, title in enumerate(column_titles):
        axes[0, column].set_title(title)

    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)

    for row, class_index in enumerate(range(len(dataset.classes))):
        path, _ = selected[class_index]
        with Image.open(path) as source:
            original = ImageOps.exif_transpose(source).convert("RGB")
            axes[row, 0].imshow(original)
            axes[row, 1].imshow(stretched(original))
            axes[row, 2].imshow(aspect_resize(original))

            random.seed(SEED + row)
            torch.manual_seed(SEED + row)
            augmented = train_transform(original.copy())
            augmented = (augmented * std + mean).clamp(0, 1)
            axes[row, 3].imshow(augmented.permute(1, 2, 0).numpy())

        axes[row, 0].set_ylabel(dataset.classes[class_index])
        for axis in axes[row]:
            axis.axis("off")

    fig.suptitle("Preprocessing comparison using one training image per class")
    fig.tight_layout()
    output_path = RESULTS_PATH / "preprocessing_experiment1_comparison.png"
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    print(f"Saved preprocessing comparison: {output_path}")


def main(visualize_only=False):
    if not SPLIT_PATH.exists():
        raise FileNotFoundError(f"Fixed split not found: {SPLIT_PATH}")
    if not BASELINE_MODEL_PATH.exists():
        raise FileNotFoundError(f"Baseline checkpoint not found: {BASELINE_MODEL_PATH}")
    if EXPERIMENT_MODEL_PATH.exists():
        raise FileExistsError(
            f"Experiment checkpoint already exists; refusing to overwrite: "
            f"{EXPERIMENT_MODEL_PATH}"
        )

    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    base_dataset = datasets.ImageFolder(root=str(DATASET_PATH))
    if base_dataset.classes != split["class_names"]:
        raise ValueError("Current dataset class order differs from the saved split")

    set_seed(SEED)
    RESULTS_PATH.mkdir(parents=True, exist_ok=True)
    render_preprocessing_comparison(base_dataset, split)
    if visualize_only:
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    baseline_validation, baseline_checkpoint = evaluate_checkpoint(
        BASELINE_MODEL_PATH, get_eval_transform(), split, datasets.ImageFolder, device
    )
    if (
        baseline_checkpoint.get("train_indices") != split["train_indices"]
        or baseline_checkpoint.get("val_indices") != split["val_indices"]
        or baseline_checkpoint.get("test_indices") != split["test_indices"]
    ):
        raise ValueError("Baseline checkpoint split metadata differs from saved split")
    if baseline_checkpoint.get("preprocessing") is not None:
        raise ValueError("Baseline checkpoint is not marked as original preprocessing")

    set_seed(SEED)
    train_data = datasets.ImageFolder(
        root=str(DATASET_PATH), transform=get_aspect_train_transform()
    )
    val_data = datasets.ImageFolder(
        root=str(DATASET_PATH), transform=get_aspect_eval_transform()
    )
    train_loader = DataLoader(
        Subset(train_data, split["train_indices"]),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    val_loader = DataLoader(
        Subset(val_data, split["val_indices"]),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    model = RiceCNN(num_classes=len(split["class_names"])).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )

    history = {
        "train_losses": [],
        "train_accuracies": [],
        "val_losses": [],
        "val_accuracies": [],
    }
    best_val_accuracy = -1.0
    best_val_loss = float("inf")

    for epoch in range(EPOCHS):
        model.train()
        train_losses = []
        train_actual = []
        train_predicted = []

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_losses.append(loss.item())
            train_actual.extend(labels.cpu().tolist())
            train_predicted.extend(outputs.argmax(dim=1).detach().cpu().tolist())

        train_loss = float(np.mean(train_losses))
        train_accuracy = float(accuracy_score(train_actual, train_predicted))
        val_metrics = evaluate(model, val_loader, criterion, device)

        history["train_losses"].append(train_loss)
        history["train_accuracies"].append(train_accuracy)
        history["val_losses"].append(val_metrics["loss"])
        history["val_accuracies"].append(val_metrics["accuracy"])

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Train loss={train_loss:.4f}, accuracy={train_accuracy * 100:.2f}% | "
            f"Val loss={val_metrics['loss']:.4f}, "
            f"accuracy={val_metrics['accuracy'] * 100:.2f}%"
        )

        if (
            val_metrics["accuracy"] > best_val_accuracy
            or (
                val_metrics["accuracy"] == best_val_accuracy
                and val_metrics["loss"] < best_val_loss
            )
        ):
            best_val_accuracy = val_metrics["accuracy"]
            best_val_loss = val_metrics["loss"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": split["class_names"],
                    "seed": SEED,
                    "epoch": epoch + 1,
                    "best_val_accuracy": best_val_accuracy,
                    "best_val_loss": best_val_loss,
                    "train_indices": split["train_indices"],
                    "val_indices": split["val_indices"],
                    "test_indices": split["test_indices"],
                    "image_size": IMAGE_SIZE,
                    "mean": MEAN,
                    "std": STD,
                    "preprocessing": "aspect_pad_v1",
                    "padding_color": PADDING_COLOR,
                    "rotation_degrees": 10,
                    "rotation_fill": PADDING_COLOR,
                    "color_jitter": {"brightness": 0.1, "contrast": 0.1},
                },
                EXPERIMENT_MODEL_PATH,
            )

    HISTORY_PATH.write_text(json.dumps(history, indent=2), encoding="utf-8")

    experiment_validation, experiment_checkpoint = evaluate_checkpoint(
        EXPERIMENT_MODEL_PATH,
        get_aspect_eval_transform(),
        split,
        datasets.ImageFolder,
        device,
    )
    if experiment_checkpoint.get("preprocessing") != "aspect_pad_v1":
        raise ValueError("Experiment checkpoint preprocessing metadata is incorrect")

    results = {
        "original": baseline_validation,
        "aspect_preserving": experiment_validation,
    }
    selected_name = max(
        results,
        key=lambda name: (
            results[name]["accuracy"],
            -results[name]["loss"],
        ),
    )
    selected_path = (
        BASELINE_MODEL_PATH
        if selected_name == "original"
        else EXPERIMENT_MODEL_PATH
    )
    selected_transform = (
        get_eval_transform()
        if selected_name == "original"
        else get_aspect_eval_transform()
    )

    # Test data is loaded only after validation has selected the configuration.
    test_data = datasets.ImageFolder(
        root=str(DATASET_PATH), transform=selected_transform
    )
    test_loader = DataLoader(
        Subset(test_data, split["test_indices"]),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )
    selected_checkpoint = torch.load(
        selected_path, map_location=device, weights_only=True
    )
    selected_model = RiceCNN(
        num_classes=len(selected_checkpoint["class_names"])
    ).to(device)
    selected_model.load_state_dict(selected_checkpoint["model_state_dict"])
    test_metrics = evaluate(selected_model, test_loader, criterion, device)
    class_names = split["class_names"]
    test_report = classification_report(
        test_metrics["actual"],
        test_metrics["predicted"],
        labels=list(range(len(class_names))),
        target_names=class_names,
        zero_division=0,
    )
    test_matrix = confusion_matrix(
        test_metrics["actual"],
        test_metrics["predicted"],
        labels=list(range(len(class_names))),
    )
    validation_reports = {
        name: classification_report(
            metrics["actual"],
            metrics["predicted"],
            labels=list(range(len(class_names))),
            target_names=class_names,
            zero_division=0,
        )
        for name, metrics in results.items()
    }
    validation_report_data = {
        name: classification_report(
            metrics["actual"],
            metrics["predicted"],
            labels=list(range(len(class_names))),
            target_names=class_names,
            output_dict=True,
            zero_division=0,
        )
        for name, metrics in results.items()
    }
    baseline_smut_recall = validation_report_data["original"]["Leaf smut"]["recall"]
    experiment_smut_recall = validation_report_data["aspect_preserving"]["Leaf smut"]["recall"]

    report_lines = [
        "PREPROCESSING EXPERIMENT 1: ASPECT-PRESERVING RESIZE",
        "=" * 58,
        f"Seed: {SEED}",
        "Fixed split: 84 train / 18 validation / 18 test (read from saved split)",
        f"Baseline validation accuracy: {baseline_validation['accuracy'] * 100:.2f}%",
        f"Baseline validation loss: {baseline_validation['loss']:.4f}",
        f"Aspect-preserving validation accuracy: "
        f"{experiment_validation['accuracy'] * 100:.2f}%",
        f"Aspect-preserving validation loss: {experiment_validation['loss']:.4f}",
        "Validation selection: accuracy first, then lower validation loss as tie-breaker.",
        f"Selected configuration: {selected_name}",
        f"Selected checkpoint: {selected_path}",
        f"Selected checkpoint epoch: {selected_checkpoint.get('epoch', 'n/a')}",
        "",
        "BASELINE VALIDATION CLASSIFICATION REPORT",
        validation_reports["original"],
        "NEW PREPROCESSING VALIDATION CLASSIFICATION REPORT",
        validation_reports["aspect_preserving"],
        "FINAL TEST RESULTS (selected model only)",
        f"Test accuracy: {test_metrics['accuracy'] * 100:.2f}%",
        f"Test loss: {test_metrics['loss']:.4f}",
        test_report,
        "Confusion matrix (rows=actual, columns=predicted):",
        str(test_matrix),
        "",
        "LEAF SMUT INTERPRETATION",
        f"Leaf smut validation recall: baseline {baseline_smut_recall:.2f}; "
        f"new preprocessing {experiment_smut_recall:.2f}.",
        "Test-set Leaf smut performance is reported only for the validation-selected "
        "checkpoint; the test set was not used for model selection.",
        "",
        "Preprocessing: preserve aspect ratio, fit longest side to 224, center-pad "
        f"with RGB {PADDING_COLOR}; train-only augmentation uses flip, rotation "
        "up to 10 degrees with matching fill, and brightness/contrast jitter 0.1.",
    ]
    COMPARISON_PATH.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    names = ["Original stretch", "Aspect-preserving"]
    val_accuracy = [results[name]["accuracy"] * 100 for name in ("original", "aspect_preserving")]
    val_loss = [results[name]["loss"] for name in ("original", "aspect_preserving")]
    axes[0].bar(names, val_accuracy, color=["#4C78A8", "#F58518"])
    axes[0].set(title="Validation accuracy", ylabel="Accuracy (%)", ylim=(0, 100))
    axes[1].bar(names, val_loss, color=["#4C78A8", "#F58518"])
    axes[1].set(title="Validation loss", ylabel="Cross-entropy loss")
    for axis in axes:
        axis.tick_params(axis="x", rotation=12)
    fig.tight_layout()
    fig.savefig(RESULTS_PATH / "preprocessing_experiment1_validation.png", dpi=150)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(7, 6))
    axis.imshow(test_matrix, cmap="Blues")
    axis.set_xticks(range(len(class_names)), class_names, rotation=20, ha="right")
    axis.set_yticks(range(len(class_names)), class_names)
    axis.set_xlabel("Predicted")
    axis.set_ylabel("Actual")
    axis.set_title(f"Selected model test confusion matrix ({selected_name})")
    for row in range(test_matrix.shape[0]):
        for column in range(test_matrix.shape[1]):
            axis.text(column, row, str(test_matrix[row, column]),
                      ha="center", va="center")
    fig.tight_layout()
    fig.savefig(RESULTS_PATH / "preprocessing_experiment1_test_confusion.png", dpi=150)
    plt.close(fig)

    summary = {
        "seed": SEED,
        "split_counts": {"train": 84, "validation": 18, "test": 18},
        "baseline_validation": {
            "accuracy": baseline_validation["accuracy"],
            "loss": baseline_validation["loss"],
        },
        "aspect_preserving_validation": {
            "accuracy": experiment_validation["accuracy"],
            "loss": experiment_validation["loss"],
        },
        "selected_configuration": selected_name,
        "selected_checkpoint": str(selected_path),
        "selected_test_accuracy": test_metrics["accuracy"],
        "selected_test_loss": test_metrics["loss"],
        "test_class_names": class_names,
        "test_confusion_matrix": test_matrix.tolist(),
        "test_classification_report": test_report,
    }
    (RESULTS_PATH / "preprocessing_experiment1_metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("\n" + "\n".join(report_lines))
    print(f"\nSaved report: {COMPARISON_PATH}")
    print(f"Saved new checkpoint: {EXPERIMENT_MODEL_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--visualize-only",
        action="store_true",
        help="Create the preprocessing comparison image without training.",
    )
    arguments = parser.parse_args()
    main(visualize_only=arguments.visualize_only)
