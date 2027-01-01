import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch.utils.data import DataLoader, Subset
from torchvision import datasets

from data import (
    SEED,
    get_eval_transform,
    get_train_transform_no_rotation,
    set_seed,
)
from model import RiceCNN


ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = ROOT / "dataset" / "raw"
RESULTS_PATH = ROOT / "results"
SPLIT_PATH = RESULTS_PATH / "split_indices.json"
BASELINE_MODEL_PATH = ROOT / "models" / "rice_cnn.pth"
BASELINE_HISTORY_PATH = RESULTS_PATH / "training_history.json"
EXPERIMENT_MODEL_PATH = ROOT / "models" / "rice_cnn_no_rotation_exp2.pth"
HISTORY_PATH = RESULTS_PATH / "rotation_ablation_history.json"
METRICS_PATH = RESULTS_PATH / "rotation_ablation_metrics.json"
REPORT_PATH = RESULTS_PATH / "rotation_ablation_report.txt"
CURVES_PATH = RESULTS_PATH / "rotation_ablation_curves.png"
CONFUSION_PATH = RESULTS_PATH / "rotation_ablation_validation_confusion.png"

EPOCHS = 10
BATCH_SIZE = 16
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001


def evaluate(model, loader, criterion, device):
    model.eval()
    batch_losses = []
    actual = []
    predicted = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            batch_losses.append(criterion(outputs, labels.to(device)).item())
            actual.extend(labels.tolist())
            predicted.extend(outputs.argmax(dim=1).cpu().tolist())

    return {
        "loss": float(np.mean(batch_losses)),
        "accuracy": float(accuracy_score(actual, predicted)),
        "actual": actual,
        "predicted": predicted,
    }


def load_validation_metrics(checkpoint_path, split, class_names, device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if checkpoint.get("preprocessing") is not None:
        raise ValueError("The A checkpoint is not the original preprocessing model")
    if checkpoint.get("class_names") != class_names:
        raise ValueError("Baseline checkpoint class order differs from the dataset")
    if (
        checkpoint.get("train_indices") != split["train_indices"]
        or checkpoint.get("val_indices") != split["val_indices"]
    ):
        raise ValueError("Baseline checkpoint train/validation split does not match")

    model = RiceCNN(num_classes=len(class_names)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    validation_data = datasets.ImageFolder(
        root=str(DATASET_PATH), transform=get_eval_transform()
    )
    validation_loader = DataLoader(
        Subset(validation_data, split["val_indices"]),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )
    metrics = evaluate(model, validation_loader, nn.CrossEntropyLoss(), device)
    return metrics, checkpoint


def main():
    output_paths = [
        EXPERIMENT_MODEL_PATH,
        HISTORY_PATH,
        METRICS_PATH,
        REPORT_PATH,
        CURVES_PATH,
        CONFUSION_PATH,
    ]
    existing = [path for path in output_paths if path.exists()]
    if existing:
        names = ", ".join(str(path) for path in existing)
        raise FileExistsError(
            "Refusing to overwrite existing Experiment 2 output(s): " + names
        )

    required_inputs = [
        SPLIT_PATH,
        BASELINE_MODEL_PATH,
        BASELINE_HISTORY_PATH,
    ]
    missing = [path for path in required_inputs if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Required baseline input(s) missing: "
            + ", ".join(str(path) for path in missing)
        )

    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    baseline_history = json.loads(
        BASELINE_HISTORY_PATH.read_text(encoding="utf-8")
    )
    if split.get("seed") != SEED:
        raise ValueError(f"Expected split seed {SEED}, found {split.get('seed')}")

    class_names = split["class_names"]
    dataset_without_transform = datasets.ImageFolder(root=str(DATASET_PATH))
    if dataset_without_transform.classes != class_names:
        raise ValueError("Dataset class order differs from the saved fixed split")
    if len(split["train_indices"]) != 84 or len(split["val_indices"]) != 18:
        raise ValueError("The saved train/validation split has unexpected sizes")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    baseline_validation, baseline_checkpoint = load_validation_metrics(
        BASELINE_MODEL_PATH, split, class_names, device
    )
    baseline_epoch = baseline_checkpoint.get("epoch")
    if baseline_checkpoint.get("seed") != SEED:
        raise ValueError("Baseline checkpoint seed does not match the experiment")
    if not isinstance(baseline_epoch, int) or not 1 <= baseline_epoch <= EPOCHS:
        raise ValueError("Baseline checkpoint epoch is missing or invalid")

    epoch_index = baseline_epoch - 1
    baseline_train_metrics = {
        "loss": baseline_history["train_losses"][epoch_index],
        "accuracy": baseline_history["train_accuracies"][epoch_index],
    }
    recorded_val_accuracy = baseline_history["val_accuracies"][epoch_index]
    if abs(recorded_val_accuracy - baseline_validation["accuracy"]) > 1e-9:
        raise ValueError(
            "Baseline validation accuracy does not match its saved training history"
        )

    RESULTS_PATH.mkdir(parents=True, exist_ok=True)
    set_seed(SEED)
    train_data = datasets.ImageFolder(
        root=str(DATASET_PATH), transform=get_train_transform_no_rotation()
    )
    validation_data = datasets.ImageFolder(
        root=str(DATASET_PATH), transform=get_eval_transform()
    )
    train_loader = DataLoader(
        Subset(train_data, split["train_indices"]),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    validation_loader = DataLoader(
        Subset(validation_data, split["val_indices"]),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    model = RiceCNN(num_classes=len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )

    history = {
        "seed": SEED,
        "config": "direct resize + horizontal flip + color jitter; no rotation",
        "train_losses": [],
        "train_accuracies": [],
        "val_losses": [],
        "val_accuracies": [],
    }
    best_val_accuracy = -1.0
    best_epoch = None

    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            predicted = outputs.argmax(dim=1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        train_loss = running_loss / len(train_loader)
        train_accuracy = correct / total
        val_metrics = evaluate(model, validation_loader, criterion, device)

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

        # Match the original trainer: keep the first epoch with the top accuracy.
        if val_metrics["accuracy"] > best_val_accuracy:
            best_val_accuracy = val_metrics["accuracy"]
            best_epoch = epoch + 1
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": class_names,
                    "seed": SEED,
                    "epoch": best_epoch,
                    "best_val_accuracy": best_val_accuracy,
                    "best_val_loss": val_metrics["loss"],
                    "train_loss": train_loss,
                    "train_accuracy": train_accuracy,
                    "train_indices": split["train_indices"],
                    "val_indices": split["val_indices"],
                    "image_size": 224,
                    "mean": [0.485, 0.456, 0.406],
                    "std": [0.229, 0.224, 0.225],
                    "preprocessing": "stretch_224",
                    "augmentation": {
                        "horizontal_flip": True,
                        "rotation_degrees": 0,
                        "color_jitter": {"brightness": 0.1, "contrast": 0.1},
                    },
                },
                EXPERIMENT_MODEL_PATH,
            )

    HISTORY_PATH.write_text(json.dumps(history, indent=2), encoding="utf-8")

    experiment_checkpoint = torch.load(
        EXPERIMENT_MODEL_PATH, map_location=device, weights_only=True
    )
    experiment_model = RiceCNN(num_classes=len(class_names)).to(device)
    experiment_model.load_state_dict(experiment_checkpoint["model_state_dict"])
    experiment_validation = evaluate(
        experiment_model, validation_loader, criterion, device
    )

    configurations = {
        "A_original_with_rotation": {
            "training": baseline_train_metrics,
            "validation": baseline_validation,
            "epoch": baseline_epoch,
        },
        "B_without_rotation": {
            "training": {
                "loss": experiment_checkpoint["train_loss"],
                "accuracy": experiment_checkpoint["train_accuracy"],
            },
            "validation": experiment_validation,
            "epoch": best_epoch,
        },
    }

    for name, result in configurations.items():
        metrics = result["validation"]
        result["validation_report"] = classification_report(
            metrics["actual"],
            metrics["predicted"],
            labels=list(range(len(class_names))),
            target_names=class_names,
            zero_division=0,
            output_dict=True,
        )
        result["validation_report_text"] = classification_report(
            metrics["actual"],
            metrics["predicted"],
            labels=list(range(len(class_names))),
            target_names=class_names,
            zero_division=0,
        )
        result["confusion_matrix"] = confusion_matrix(
            metrics["actual"],
            metrics["predicted"],
            labels=list(range(len(class_names))),
        ).tolist()
        result["accuracy_gap_percentage_points"] = (
            result["training"]["accuracy"] - metrics["accuracy"]
        ) * 100
        result["loss_gap"] = result["training"]["loss"] - metrics["loss"]

    selected_name = max(
        configurations,
        key=lambda name: (
            configurations[name]["validation"]["accuracy"],
            -configurations[name]["validation"]["loss"],
        ),
    )
    selected = configurations[selected_name]

    report_lines = [
        "EXPERIMENT 2: ROTATION AUGMENTATION ABLATION",
        "=" * 47,
        f"Seed: {SEED}",
        "Fixed data split: 84 training / 18 validation (read unchanged from split file)",
        f"Optimizer: Adam; learning rate: {LEARNING_RATE}; weight decay: {WEIGHT_DECAY}",
        f"Batch size: {BATCH_SIZE}; epochs: {EPOCHS}; architecture: unchanged RiceCNN",
        "",
    ]
    for name, result in configurations.items():
        training = result["training"]
        validation = result["validation"]
        report_lines.extend([
            name,
            f"Selected epoch: {result['epoch']}",
            f"Training accuracy: {training['accuracy'] * 100:.2f}%",
            f"Validation accuracy: {validation['accuracy'] * 100:.2f}%",
            f"Training loss: {training['loss']:.4f}",
            f"Validation loss: {validation['loss']:.4f}",
            f"Accuracy gap (training - validation): "
            f"{result['accuracy_gap_percentage_points']:+.2f} percentage points",
            f"Loss gap (training - validation): {result['loss_gap']:+.4f}",
            "Validation classification report:",
            result["validation_report_text"],
            "Validation confusion matrix (rows=actual, columns=predicted):",
            str(result["confusion_matrix"]),
            "",
        ])

    baseline_smut_recall = configurations[
        "A_original_with_rotation"
    ]["validation_report"]["Leaf smut"]["recall"]
    no_rotation_smut_recall = configurations[
        "B_without_rotation"
    ]["validation_report"]["Leaf smut"]["recall"]
    report_lines.extend([
        f"Selected configuration by validation accuracy (loss breaks ties): {selected_name}",
        f"Saved no-rotation checkpoint: {EXPERIMENT_MODEL_PATH}",
        f"Leaf smut validation recall: rotation={baseline_smut_recall:.2f}; "
        f"no rotation={no_rotation_smut_recall:.2f}.",
        "Held-out test data was not loaded or evaluated in this experiment.",
        "Training metrics are the existing training-loop measurements from the "
        "selected epoch (training-time augmented batches); validation metrics use "
        "the unaugmented resize-and-normalize transform.",
    ])
    REPORT_PATH.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    HISTORY_PATH.write_text(
        json.dumps(
            {
                **history,
                "baseline_source": str(BASELINE_HISTORY_PATH),
                "baseline_selected_epoch": baseline_epoch,
                "baseline_training_at_selected_epoch": baseline_train_metrics,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    metrics_json = {
        "seed": SEED,
        "split_counts": {"train": 84, "validation": 18},
        "test_evaluated": False,
        "selected_configuration": selected_name,
        "selected_checkpoint": (
            str(BASELINE_MODEL_PATH)
            if selected_name == "A_original_with_rotation"
            else str(EXPERIMENT_MODEL_PATH)
        ),
        "configurations": {
            name: {
                "epoch": result["epoch"],
                "training_accuracy": result["training"]["accuracy"],
                "training_loss": result["training"]["loss"],
                "validation_accuracy": result["validation"]["accuracy"],
                "validation_loss": result["validation"]["loss"],
                "accuracy_gap_percentage_points": result[
                    "accuracy_gap_percentage_points"
                ],
                "loss_gap": result["loss_gap"],
                "validation_report": result["validation_report"],
                "validation_confusion_matrix": result["confusion_matrix"],
            }
            for name, result in configurations.items()
        },
    }
    METRICS_PATH.write_text(json.dumps(metrics_json, indent=2), encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    labels = ["A: with rotation", "B: no rotation"]
    config_values = list(configurations.values())
    axes[0].bar(
        labels,
        [item["validation"]["accuracy"] * 100 for item in config_values],
        label="Validation",
    )
    axes[0].scatter(
        labels,
        [item["training"]["accuracy"] * 100 for item in config_values],
        color="black",
        marker="D",
        label="Training",
        zorder=3,
    )
    axes[0].set(title="Accuracy at selected epoch", ylabel="Accuracy (%)")
    axes[0].legend()
    axes[1].bar(
        labels,
        [item["validation"]["loss"] for item in config_values],
        label="Validation",
    )
    axes[1].scatter(
        labels,
        [item["training"]["loss"] for item in config_values],
        color="black",
        marker="D",
        label="Training",
        zorder=3,
    )
    axes[1].set(title="Loss at selected epoch", ylabel="Cross-entropy loss")
    axes[1].legend()
    for axis in axes:
        axis.tick_params(axis="x", rotation=10)
    fig.tight_layout()
    fig.savefig(CURVES_PATH, dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for axis, (name, result) in zip(axes, configurations.items()):
        matrix = np.asarray(result["confusion_matrix"])
        axis.imshow(matrix, cmap="Blues")
        axis.set_xticks(range(len(class_names)), class_names, rotation=25, ha="right")
        axis.set_yticks(range(len(class_names)), class_names)
        axis.set_xlabel("Predicted")
        axis.set_ylabel("Actual")
        axis.set_title(name.replace("_", " "))
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                axis.text(column, row, str(matrix[row, column]),
                          ha="center", va="center")
    fig.tight_layout()
    fig.savefig(CONFUSION_PATH, dpi=150)
    plt.close(fig)

    print("\n" + "\n".join(report_lines))
    print(f"\nSaved experiment checkpoint: {EXPERIMENT_MODEL_PATH}")
    print(f"Saved report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
