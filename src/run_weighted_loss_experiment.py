import json
from collections import Counter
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
EXPERIMENT_MODEL_PATH = ROOT / "models" / "rice_cnn_weighted_exp3.pth"
HISTORY_PATH = RESULTS_PATH / "class_weighted_exp3_history.json"
METRICS_PATH = RESULTS_PATH / "class_weighted_exp3_metrics.json"
REPORT_PATH = RESULTS_PATH / "class_weighted_exp3_report.txt"
CURVES_PATH = RESULTS_PATH / "class_weighted_exp3_curves.png"
CONFUSION_PATH = RESULTS_PATH / "class_weighted_exp3_confusion.png"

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


def load_baseline_validation(split, class_names, device):
    checkpoint = torch.load(
        BASELINE_MODEL_PATH, map_location=device, weights_only=True
    )
    if checkpoint.get("preprocessing") is not None:
        raise ValueError("Baseline checkpoint is not the original configuration")
    if checkpoint.get("seed") != SEED:
        raise ValueError("Baseline checkpoint seed differs from the experiment seed")
    if checkpoint.get("class_names") != class_names:
        raise ValueError("Baseline checkpoint class order differs from the split")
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
        raise FileExistsError(
            "Refusing to overwrite Experiment 3 output(s): "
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

    class_names = split["class_names"]
    dataset_without_transform = datasets.ImageFolder(root=str(DATASET_PATH))
    if dataset_without_transform.classes != class_names:
        raise ValueError("Dataset class order differs from the saved fixed split")
    if len(split["train_indices"]) != 84 or len(split["val_indices"]) != 18:
        raise ValueError("The saved train/validation split has unexpected sizes")

    # Class weights use only labels belonging to saved training indices.
    training_labels = [
        dataset_without_transform.targets[index]
        for index in split["train_indices"]
    ]
    class_counts = Counter(training_labels)
    total_training_samples = len(training_labels)
    number_of_classes = len(class_names)
    if set(class_counts) != set(range(number_of_classes)):
        raise ValueError("Training split is missing one or more classes")

    class_weights = [
        total_training_samples / (number_of_classes * class_counts[class_index])
        for class_index in range(number_of_classes)
    ]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    baseline_validation, baseline_checkpoint = load_baseline_validation(
        split, class_names, device
    )
    baseline_epoch = baseline_checkpoint.get("epoch")
    if not isinstance(baseline_epoch, int) or not 1 <= baseline_epoch <= EPOCHS:
        raise ValueError("Baseline checkpoint epoch is missing or invalid")

    epoch_index = baseline_epoch - 1
    baseline_training = {
        "loss": baseline_history["train_losses"][epoch_index],
        "accuracy": baseline_history["train_accuracies"][epoch_index],
    }
    if abs(
        baseline_history["val_accuracies"][epoch_index]
        - baseline_validation["accuracy"]
    ) > 1e-9:
        raise ValueError(
            "Baseline validation accuracy does not match saved training history"
        )

    RESULTS_PATH.mkdir(parents=True, exist_ok=True)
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

    model = RiceCNN(num_classes=number_of_classes).to(device)
    device_class_weights = torch.tensor(
        class_weights, dtype=torch.float32, device=device
    )
    training_criterion = nn.CrossEntropyLoss(weight=device_class_weights)
    validation_criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )

    history = {
        "seed": SEED,
        "class_counts_from_training_split": {
            class_names[index]: class_counts[index]
            for index in range(number_of_classes)
        },
        "class_weights": {
            class_names[index]: class_weights[index]
            for index in range(number_of_classes)
        },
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
            loss = training_criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            predicted = outputs.argmax(dim=1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        train_loss = running_loss / len(training_loader)
        train_accuracy = correct / total
        validation_metrics = evaluate(
            model, validation_loader, validation_criterion, device
        )

        history["train_losses"].append(train_loss)
        history["train_accuracies"].append(train_accuracy)
        history["val_losses"].append(validation_metrics["loss"])
        history["val_accuracies"].append(validation_metrics["accuracy"])

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Train loss={train_loss:.4f}, accuracy={train_accuracy * 100:.2f}% | "
            f"Val loss={validation_metrics['loss']:.4f}, "
            f"accuracy={validation_metrics['accuracy'] * 100:.2f}%"
        )

        # Match the baseline trainer: retain the first epoch with the top accuracy.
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
                    "preprocessing": "stretch_224",
                    "loss": "CrossEntropyLoss(weight=class_weights)",
                    "class_counts_from_training_split": history[
                        "class_counts_from_training_split"
                    ],
                    "class_weights": history["class_weights"],
                },
                EXPERIMENT_MODEL_PATH,
            )

    experiment_checkpoint = torch.load(
        EXPERIMENT_MODEL_PATH, map_location=device, weights_only=True
    )
    weights_are_uniform = all(
        weight == class_weights[0] for weight in class_weights
    )
    checkpoint_matches_baseline = all(
        torch.equal(
            baseline_checkpoint["model_state_dict"][name],
            experiment_checkpoint["model_state_dict"][name],
        )
        for name in baseline_checkpoint["model_state_dict"]
    )
    experiment_model = RiceCNN(num_classes=number_of_classes).to(device)
    experiment_model.load_state_dict(experiment_checkpoint["model_state_dict"])
    weighted_validation = evaluate(
        experiment_model, validation_loader, validation_criterion, device
    )

    configurations = {
        "Original baseline": {
            "epoch": baseline_epoch,
            "training": baseline_training,
            "validation": baseline_validation,
        },
        "Class-weighted loss": {
            "epoch": best_epoch,
            "training": {
                "loss": experiment_checkpoint["train_loss"],
                "accuracy": experiment_checkpoint["train_accuracy"],
            },
            "validation": weighted_validation,
        },
    }
    for result in configurations.values():
        validation = result["validation"]
        result["report"] = classification_report(
            validation["actual"],
            validation["predicted"],
            labels=list(range(number_of_classes)),
            target_names=class_names,
            output_dict=True,
            zero_division=0,
        )
        result["report_text"] = classification_report(
            validation["actual"],
            validation["predicted"],
            labels=list(range(number_of_classes)),
            target_names=class_names,
            zero_division=0,
        )
        result["confusion_matrix"] = confusion_matrix(
            validation["actual"],
            validation["predicted"],
            labels=list(range(number_of_classes)),
        ).tolist()
        result["accuracy_gap_percentage_points"] = (
            result["training"]["accuracy"] - validation["accuracy"]
        ) * 100
        result["loss_gap"] = result["training"]["loss"] - validation["loss"]

    selected_name = max(
        configurations,
        key=lambda name: (
            configurations[name]["validation"]["accuracy"],
            -configurations[name]["validation"]["loss"],
        ),
    )

    history["baseline_source"] = str(BASELINE_HISTORY_PATH)
    history["baseline_selected_epoch"] = baseline_epoch
    history["baseline_training_at_selected_epoch"] = baseline_training
    history["weighted_selected_epoch"] = best_epoch
    history["held_out_test_evaluated"] = False
    HISTORY_PATH.write_text(json.dumps(history, indent=2), encoding="utf-8")

    report_lines = [
        "EXPERIMENT 3: CLASS-WEIGHTED CROSS-ENTROPY",
        "=" * 47,
        f"Seed: {SEED}",
        "Fixed split: 84 training / 18 validation (unchanged)",
        "Class weights calculated from training labels only:",
    ]
    for index, class_name in enumerate(class_names):
        report_lines.append(
            f"  {class_name}: count={class_counts[index]}, "
            f"weight={class_weights[index]:.4f}"
        )
    report_lines.extend([
        "Weight formula: total_training_samples / "
        "(number_of_classes * class_samples).",
        "",
    ])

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
            "Validation per-class report:",
            result["report_text"],
            "Validation confusion matrix (rows=actual, columns=predicted):",
            str(result["confusion_matrix"]),
            "",
        ])

    report_lines.extend([
        f"Validation-selected configuration: {selected_name}",
        (
            "All class weights are equal, so weighted CrossEntropyLoss is "
            "mathematically equivalent to ordinary CrossEntropyLoss for this split."
            if weights_are_uniform
            else "The computed weights apply relative class reweighting."
        ),
        (
            "The saved weighted checkpoint parameters exactly match the baseline."
            if checkpoint_matches_baseline
            else "The saved weighted checkpoint parameters differ from baseline."
        ),
        "Validation loss is calculated with ordinary, unweighted CrossEntropyLoss "
        "for a like-for-like comparison.",
        "No held-out test images or test labels were loaded or evaluated.",
        "Training accuracy/loss are training-loop metrics from the selected "
        "epoch; training batches use the configured augmentation.",
    ])
    REPORT_PATH.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    metrics_json = {
        "seed": SEED,
        "split_counts": {"train": 84, "validation": 18},
        "test_evaluated": False,
        "class_counts_from_training_split": history[
            "class_counts_from_training_split"
        ],
        "class_weights_from_training_split": history["class_weights"],
        "weights_are_uniform": weights_are_uniform,
        "checkpoint_matches_baseline": checkpoint_matches_baseline,
        "selected_configuration": selected_name,
        "selected_checkpoint": (
            str(BASELINE_MODEL_PATH)
            if selected_name == "Original baseline"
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
                "validation_report": result["report"],
                "validation_confusion_matrix": result["confusion_matrix"],
            }
            for name, result in configurations.items()
        },
    }
    METRICS_PATH.write_text(json.dumps(metrics_json, indent=2), encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    labels = ["Baseline", "Class weighted"]
    results = list(configurations.values())
    axes[0].bar(
        labels,
        [result["validation"]["accuracy"] * 100 for result in results],
        color=["#4C78A8", "#F58518"],
    )
    axes[0].set(title="Validation accuracy", ylabel="Accuracy (%)")
    axes[1].bar(
        labels,
        [result["validation"]["loss"] for result in results],
        color=["#4C78A8", "#F58518"],
    )
    axes[1].set(title="Validation loss (unweighted)", ylabel="Cross-entropy loss")
    for axis in axes:
        axis.tick_params(axis="x", rotation=10)
    fig.tight_layout()
    fig.savefig(CURVES_PATH, dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for axis, (name, result) in zip(axes, configurations.items()):
        matrix = np.asarray(result["confusion_matrix"])
        axis.imshow(matrix, cmap="Blues")
        axis.set_xticks(
            range(number_of_classes), class_names, rotation=25, ha="right"
        )
        axis.set_yticks(range(number_of_classes), class_names)
        axis.set_xlabel("Predicted")
        axis.set_ylabel("Actual")
        axis.set_title(name)
        for row in range(number_of_classes):
            for column in range(number_of_classes):
                axis.text(
                    column, row, str(matrix[row, column]),
                    ha="center", va="center",
                )
    fig.tight_layout()
    fig.savefig(CONFUSION_PATH, dpi=150)
    plt.close(fig)

    print("\n" + "\n".join(report_lines))
    print(f"\nSaved separate weighted checkpoint: {EXPERIMENT_MODEL_PATH}")
    print(f"Saved report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
