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

from data import SEED, get_eval_transform, get_train_transform, set_seed
from model import RiceCNN


ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = ROOT / "dataset" / "raw"
RESULTS_PATH = ROOT / "results"
SPLIT_PATH = RESULTS_PATH / "split_indices.json"
BASELINE_MODEL_PATH = ROOT / "models" / "rice_cnn.pth"
BASELINE_HISTORY_PATH = RESULTS_PATH / "training_history.json"
EXPERIMENT_MODEL_PATH = ROOT / "models" / "rice_cnn_lr_exp5.pth"
HISTORY_PATH = RESULTS_PATH / "learning_rate_exp5_history.json"
METRICS_PATH = RESULTS_PATH / "learning_rate_exp5_metrics.json"
REPORT_PATH = RESULTS_PATH / "learning_rate_exp5_report.txt"
COMPARISON_PATH = RESULTS_PATH / "learning_rate_exp5_comparison.png"
CONFUSION_PATH = RESULTS_PATH / "learning_rate_exp5_confusion.png"
TRAINING_CURVES_PATH = RESULTS_PATH / "learning_rate_exp5_training_curves.png"

EPOCHS = 10
BATCH_SIZE = 16
BASELINE_LEARNING_RATE = 0.001
EXPERIMENT_LEARNING_RATE = 0.0005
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


def add_classification_metrics(result, class_names):
    validation = result["validation"]
    result["report"] = classification_report(
        validation["actual"],
        validation["predicted"],
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    result["report_text"] = classification_report(
        validation["actual"],
        validation["predicted"],
        labels=list(range(len(class_names))),
        target_names=class_names,
        zero_division=0,
    )
    result["confusion_matrix"] = confusion_matrix(
        validation["actual"],
        validation["predicted"],
        labels=list(range(len(class_names))),
    ).tolist()
    result["accuracy_gap_percentage_points"] = (
        result["training"]["accuracy"] - validation["accuracy"]
    ) * 100
    result["loss_gap"] = result["training"]["loss"] - validation["loss"]


def main():
    output_paths = [
        EXPERIMENT_MODEL_PATH,
        HISTORY_PATH,
        METRICS_PATH,
        REPORT_PATH,
        COMPARISON_PATH,
        CONFUSION_PATH,
        TRAINING_CURVES_PATH,
    ]
    existing = [path for path in output_paths if path.exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite Experiment 5 output(s): "
            + ", ".join(str(path) for path in existing)
        )

    required_inputs = [
        SPLIT_PATH,
        BASELINE_MODEL_PATH,
        BASELINE_HISTORY_PATH,
    ]
    missing = [path for path in required_inputs if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Required experiment input(s) missing: "
            + ", ".join(str(path) for path in missing)
        )

    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    baseline_history = json.loads(
        BASELINE_HISTORY_PATH.read_text(encoding="utf-8")
    )
    if split.get("seed") != SEED:
        raise ValueError(f"Expected split seed {SEED}, found {split.get('seed')}")
    if len(split["train_indices"]) != 84 or len(split["val_indices"]) != 18:
        raise ValueError("The saved train/validation split has unexpected sizes")

    class_names = split["class_names"]
    dataset_for_class_check = datasets.ImageFolder(root=str(DATASET_PATH))
    if dataset_for_class_check.classes != class_names:
        raise ValueError("Dataset class order differs from the saved fixed split")

    baseline_checkpoint = torch.load(
        BASELINE_MODEL_PATH, map_location="cpu", weights_only=True
    )
    if baseline_checkpoint.get("seed") != SEED:
        raise ValueError("Baseline checkpoint seed differs from the experiment")
    if baseline_checkpoint.get("class_names") != class_names:
        raise ValueError("Baseline checkpoint class order differs from the split")
    if (
        baseline_checkpoint.get("train_indices") != split["train_indices"]
        or baseline_checkpoint.get("val_indices") != split["val_indices"]
    ):
        raise ValueError("Baseline checkpoint train/validation split does not match")
    baseline_epoch = baseline_checkpoint.get("epoch")
    if not isinstance(baseline_epoch, int) or not 1 <= baseline_epoch <= EPOCHS:
        raise ValueError("Baseline checkpoint epoch is missing or invalid")

    # Seed immediately before constructing the same loaders and model as baseline.
    set_seed(SEED)
    training_data = datasets.ImageFolder(
        root=str(DATASET_PATH), transform=get_train_transform()
    )
    validation_data = datasets.ImageFolder(
        root=str(DATASET_PATH), transform=get_eval_transform()
    )
    training_loader = DataLoader(
        Subset(training_data, split["train_indices"]),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    validation_loader = DataLoader(
        Subset(validation_data, split["val_indices"]),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RiceCNN(num_classes=len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=EXPERIMENT_LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    experiment_history = {
        "seed": SEED,
        "learning_rate": EXPERIMENT_LEARNING_RATE,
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

        for images, labels in training_loader:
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

        train_loss = running_loss / len(training_loader)
        train_accuracy = correct / total
        validation_metrics = evaluate(model, validation_loader, criterion, device)

        experiment_history["train_losses"].append(train_loss)
        experiment_history["train_accuracies"].append(train_accuracy)
        experiment_history["val_losses"].append(validation_metrics["loss"])
        experiment_history["val_accuracies"].append(validation_metrics["accuracy"])

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Train loss={train_loss:.4f}, accuracy={train_accuracy * 100:.2f}% | "
            f"Val loss={validation_metrics['loss']:.4f}, "
            f"accuracy={validation_metrics['accuracy'] * 100:.2f}%"
        )

        # Match baseline selection: keep the first epoch with the top val accuracy.
        if validation_metrics["accuracy"] > best_val_accuracy:
            best_val_accuracy = validation_metrics["accuracy"]
            best_epoch = epoch + 1
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": class_names,
                    "seed": SEED,
                    "epoch": best_epoch,
                    "best_val_accuracy": best_val_accuracy,
                    "best_val_loss": validation_metrics["loss"],
                    "train_loss": train_loss,
                    "train_accuracy": train_accuracy,
                    "train_indices": split["train_indices"],
                    "val_indices": split["val_indices"],
                    "image_size": 224,
                    "mean": [0.485, 0.456, 0.406],
                    "std": [0.229, 0.224, 0.225],
                    "architecture": "RiceCNN",
                    "learning_rate": EXPERIMENT_LEARNING_RATE,
                    "weight_decay": WEIGHT_DECAY,
                    "batch_size": BATCH_SIZE,
                    "epochs": EPOCHS,
                },
                EXPERIMENT_MODEL_PATH,
            )

    # Load and evaluate both selected checkpoints using validation data only.
    baseline_model = RiceCNN(num_classes=len(class_names)).to(device)
    baseline_model.load_state_dict(baseline_checkpoint["model_state_dict"])
    baseline_validation = evaluate(
        baseline_model, validation_loader, criterion, device
    )
    baseline_history_index = baseline_epoch - 1
    baseline_training = {
        "loss": baseline_history["train_losses"][baseline_history_index],
        "accuracy": baseline_history["train_accuracies"][baseline_history_index],
    }
    if abs(
        baseline_history["val_accuracies"][baseline_history_index]
        - baseline_validation["accuracy"]
    ) > 1e-9:
        raise ValueError(
            "Baseline validation accuracy does not match saved training history"
        )

    experiment_checkpoint = torch.load(
        EXPERIMENT_MODEL_PATH, map_location=device, weights_only=True
    )
    experiment_model = RiceCNN(num_classes=len(class_names)).to(device)
    experiment_model.load_state_dict(experiment_checkpoint["model_state_dict"])
    experiment_validation = evaluate(
        experiment_model, validation_loader, criterion, device
    )

    configurations = {
        "Original baseline (lr=0.001)": {
            "learning_rate": BASELINE_LEARNING_RATE,
            "epoch": baseline_epoch,
            "training": baseline_training,
            "validation": baseline_validation,
            "history": baseline_history,
        },
        "Smaller learning rate (lr=0.0005)": {
            "learning_rate": EXPERIMENT_LEARNING_RATE,
            "epoch": best_epoch,
            "training": {
                "loss": experiment_checkpoint["train_loss"],
                "accuracy": experiment_checkpoint["train_accuracy"],
            },
            "validation": experiment_validation,
            "history": experiment_history,
        },
    }
    for result in configurations.values():
        add_classification_metrics(result, class_names)

    # Validation accuracy is primary; validation loss breaks an accuracy tie.
    selected_name = max(
        configurations,
        key=lambda name: (
            configurations[name]["validation"]["accuracy"],
            -configurations[name]["validation"]["loss"],
        ),
    )

    experiment_history["best_epoch"] = best_epoch
    experiment_history["baseline_history"] = {
        key: baseline_history[key]
        for key in (
            "train_losses",
            "train_accuracies",
            "val_losses",
            "val_accuracies",
        )
    }
    experiment_history["test_evaluated"] = False
    HISTORY_PATH.write_text(
        json.dumps(experiment_history, indent=2), encoding="utf-8"
    )

    metrics_json = {
        "seed": SEED,
        "split_counts": {"train": 84, "validation": 18},
        "test_evaluated": False,
        "selected_configuration": selected_name,
        "selected_checkpoint": (
            str(BASELINE_MODEL_PATH)
            if selected_name.startswith("Original baseline")
            else str(EXPERIMENT_MODEL_PATH)
        ),
        "configurations": {
            name: {
                "learning_rate": result["learning_rate"],
                "epoch": result["epoch"],
                "training_accuracy": result["training"]["accuracy"],
                "training_loss": result["training"]["loss"],
                "validation_accuracy": result["validation"]["accuracy"],
                "validation_loss": result["validation"]["loss"],
                "accuracy_gap_percentage_points": result[
                    "accuracy_gap_percentage_points"
                ],
                "loss_gap": result["loss_gap"],
                "validation_report": result["report"],
                "validation_confusion_matrix": result["confusion_matrix"],
            }
            for name, result in configurations.items()
        },
    }
    METRICS_PATH.write_text(json.dumps(metrics_json, indent=2), encoding="utf-8")

    report_lines = [
        "EXPERIMENT 5: LEARNING RATE COMPARISON",
        "======================================",
        f"Seed: {SEED}",
        "Fixed split: 84 training / 18 validation (unchanged)",
        f"Training: Adam, weight_decay={WEIGHT_DECAY}, "
        f"batch_size={BATCH_SIZE}, epochs={EPOCHS}",
        "Architecture: original three-block RiceCNN",
        "Preprocessing and augmentation: original baseline pipeline",
        "Only the learning rate changed for the experimental run.",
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
            "Validation per-class precision, recall, and F1:",
            result["report_text"],
            "Validation confusion matrix (rows=actual, columns=predicted):",
            str(result["confusion_matrix"]),
            "",
        ])
    report_lines.extend([
        f"Validation-selected configuration: {selected_name}",
        "No held-out test images or labels were loaded or evaluated.",
        "Training metrics are training-loop measurements from the selected "
        "epoch; training batches use the original augmentation.",
    ])
    REPORT_PATH.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    names = ["Baseline 0.001", "Smaller LR 0.0005"]
    results = list(configurations.values())
    axes[0].bar(
        names,
        [result["validation"]["accuracy"] * 100 for result in results],
        color=["#4C78A8", "#F58518"],
    )
    axes[0].set(title="Validation accuracy", ylabel="Accuracy (%)")
    axes[1].bar(
        names,
        [result["validation"]["loss"] for result in results],
        color=["#4C78A8", "#F58518"],
    )
    axes[1].set(title="Validation loss", ylabel="Cross-entropy loss")
    for axis in axes:
        axis.tick_params(axis="x", rotation=10)
    fig.tight_layout()
    fig.savefig(COMPARISON_PATH, dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for axis, (name, result) in zip(axes, configurations.items()):
        matrix = np.asarray(result["confusion_matrix"])
        axis.imshow(matrix, cmap="Blues")
        axis.set_xticks(
            range(len(class_names)), class_names, rotation=25, ha="right"
        )
        axis.set_yticks(range(len(class_names)), class_names)
        axis.set_xlabel("Predicted")
        axis.set_ylabel("Actual")
        axis.set_title(name)
        for row in range(len(class_names)):
            for column in range(len(class_names)):
                axis.text(
                    column,
                    row,
                    str(matrix[row, column]),
                    ha="center",
                    va="center",
                )
    fig.tight_layout()
    fig.savefig(CONFUSION_PATH, dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    epochs = range(1, EPOCHS + 1)
    axes[0].plot(
        epochs, baseline_history["train_losses"], marker="o",
        label="Baseline train",
    )
    axes[0].plot(
        epochs, baseline_history["val_losses"], marker="o",
        label="Baseline validation",
    )
    axes[0].plot(
        epochs, experiment_history["train_losses"], marker="s",
        label="Smaller LR train",
    )
    axes[0].plot(
        epochs, experiment_history["val_losses"], marker="s",
        label="Smaller LR validation",
    )
    axes[0].set(title="Loss by epoch", xlabel="Epoch", ylabel="Loss")
    axes[0].legend(fontsize=8)
    axes[1].plot(
        epochs,
        np.array(baseline_history["train_accuracies"]) * 100,
        marker="o",
        label="Baseline train",
    )
    axes[1].plot(
        epochs,
        np.array(baseline_history["val_accuracies"]) * 100,
        marker="o",
        label="Baseline validation",
    )
    axes[1].plot(
        epochs,
        np.array(experiment_history["train_accuracies"]) * 100,
        marker="s",
        label="Smaller LR train",
    )
    axes[1].plot(
        epochs,
        np.array(experiment_history["val_accuracies"]) * 100,
        marker="s",
        label="Smaller LR validation",
    )
    axes[1].set(
        title="Accuracy by epoch", xlabel="Epoch", ylabel="Accuracy (%)"
    )
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(TRAINING_CURVES_PATH, dpi=150)
    plt.close(fig)

    print("\n" + "\n".join(report_lines))
    print(f"\nSaved separate checkpoint: {EXPERIMENT_MODEL_PATH}")


if __name__ == "__main__":
    main()
