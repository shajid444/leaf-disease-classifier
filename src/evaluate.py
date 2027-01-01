import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch.utils.data import DataLoader, Subset
from torchvision import datasets

from data import IMAGE_SIZE, MEAN, SEED, STD, get_eval_transform
from model import RiceCNN


ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = ROOT / "dataset" / "raw"
MODEL_PATH = ROOT / "models" / "rice_cnn.pth"
RESULTS_PATH = ROOT / "results"
SPLIT_PATH = RESULTS_PATH / "split_indices.json"
PREDICTIONS_PATH = RESULTS_PATH / "final_test_predictions.csv"
METRICS_PATH = RESULTS_PATH / "final_test_metrics.json"
REPORT_PATH = RESULTS_PATH / "final_test_evaluation_report.txt"
CONFUSION_PATH = RESULTS_PATH / "final_test_confusion_matrix.png"
BATCH_SIZE = 16


def main():
    if not SPLIT_PATH.exists():
        raise FileNotFoundError(f"Saved split not found: {SPLIT_PATH}")
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Selected baseline checkpoint not found: {MODEL_PATH}")

    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    if split.get("seed") != SEED:
        raise ValueError(f"Expected split seed {SEED}, found {split.get('seed')}")

    test_data = datasets.ImageFolder(
        root=str(DATASET_PATH),
        transform=get_eval_transform(),
    )
    if len(test_data) != 120:
        raise ValueError(f"Expected 120 dataset images, found {len(test_data)}")

    class_names = split.get("class_names")
    if not class_names or test_data.classes != class_names:
        raise ValueError("Dataset class order does not match the saved split")

    train_indices = split["train_indices"]
    val_indices = split["val_indices"]
    test_indices = split["test_indices"]
    if (len(train_indices), len(val_indices), len(test_indices)) != (84, 18, 18):
        raise ValueError(
            "Expected fixed split sizes of 84 training, 18 validation, and 18 test"
        )
    index_groups = [set(train_indices), set(val_indices), set(test_indices)]
    all_indices = set.union(*index_groups)
    has_overlap = any(
        index_groups[i] & index_groups[j]
        for i in range(3)
        for j in range(i + 1, 3)
    )
    if (
        all_indices != set(range(len(test_data)))
        or has_overlap
    ):
        raise ValueError("Saved split indices overlap or do not cover the dataset")
    if any(index < 0 or index >= len(test_data) for index in test_indices):
        raise ValueError("A saved test index is outside the dataset")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    if checkpoint.get("seed") != SEED:
        raise ValueError("Checkpoint seed does not match the saved split")
    if checkpoint.get("class_names") != class_names:
        raise ValueError("Checkpoint class names do not match the saved split")
    if checkpoint.get("test_indices") != test_indices:
        raise ValueError("Checkpoint test indices do not match the saved split")
    if checkpoint.get("image_size") != IMAGE_SIZE:
        raise ValueError("Checkpoint image size does not match evaluation preprocessing")
    if checkpoint.get("mean") != MEAN or checkpoint.get("std") != STD:
        raise ValueError("Checkpoint normalization does not match evaluation preprocessing")

    model = RiceCNN(num_classes=len(class_names)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    if parameter_count != 101699:
        raise ValueError(
            f"Loaded RiceCNN has unexpected parameter count: {parameter_count}"
        )

    test_loader = DataLoader(
        Subset(test_data, test_indices),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )
    if len(test_loader.dataset) != 18:
        raise ValueError("The fixed test subset must contain exactly 18 images")

    actual_labels = []
    predicted_labels = []
    confidences = []
    model.eval()
    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images.to(device))
            probabilities = torch.softmax(outputs, dim=1)
            batch_confidences, batch_predictions = probabilities.max(dim=1)
            actual_labels.extend(labels.tolist())
            predicted_labels.extend(batch_predictions.cpu().tolist())
            confidences.extend(batch_confidences.cpu().tolist())

    if len(actual_labels) != len(test_indices):
        raise ValueError(
            f"Evaluated {len(actual_labels)} items, expected {len(test_indices)}"
        )

    accuracy = float(accuracy_score(actual_labels, predicted_labels))
    correct_count = sum(
        actual == predicted
        for actual, predicted in zip(actual_labels, predicted_labels)
    )
    incorrect_count = len(actual_labels) - correct_count
    labels = list(range(len(class_names)))
    report_dict = classification_report(
        actual_labels,
        predicted_labels,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        actual_labels,
        predicted_labels,
        labels=labels,
        target_names=class_names,
        zero_division=0,
    )
    matrix = confusion_matrix(actual_labels, predicted_labels, labels=labels)

    RESULTS_PATH.mkdir(parents=True, exist_ok=True)
    with PREDICTIONS_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "image_path",
                "actual_label",
                "predicted_label",
                "prediction_confidence",
                "correct",
            ],
        )
        writer.writeheader()
        for index, actual, predicted, confidence in zip(
            test_indices, actual_labels, predicted_labels, confidences
        ):
            image_path = Path(test_data.samples[index][0]).relative_to(ROOT)
            writer.writerow(
                {
                    "image_path": str(image_path),
                    "actual_label": class_names[actual],
                    "predicted_label": class_names[predicted],
                    "prediction_confidence": f"{confidence:.8f}",
                    "correct": actual == predicted,
                }
            )

    metrics = {
        "checkpoint": str(MODEL_PATH),
        "architecture": "RiceCNN",
        "architecture_verified_by": "strict state-dict loading into RiceCNN",
        "parameter_count": parameter_count,
        "checkpoint_epoch": checkpoint["epoch"],
        "best_validation_accuracy": checkpoint["best_val_accuracy"],
        "seed": split["seed"],
        "split_counts": {
            "training": len(train_indices),
            "validation": len(val_indices),
            "test": len(test_indices),
        },
        "class_names": class_names,
        "preprocessing": {
            "resize": [IMAGE_SIZE, IMAGE_SIZE],
            "normalization_mean": MEAN,
            "normalization_std": STD,
            "evaluation_transform": "Resize((224, 224)), ToTensor(), Normalize()",
        },
        "test_accuracy": accuracy,
        "correct_predictions": correct_count,
        "incorrect_predictions": incorrect_count,
        "classification_report": report_dict,
        "confusion_matrix": {
            "labels_in_order": class_names,
            "rows": "actual",
            "columns": "predicted",
            "values": matrix.tolist(),
        },
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    report_lines = [
        "FINAL TEST EVALUATION - SELECTED BASELINE",
        "=" * 44,
        f"Checkpoint: {MODEL_PATH.relative_to(ROOT)}",
        "Architecture: RiceCNN (three convolutional blocks)",
        f"Parameters: {parameter_count:,}",
        f"Checkpoint epoch: {checkpoint['epoch']}",
        f"Best validation accuracy: {checkpoint['best_val_accuracy'] * 100:.2f}%",
        f"Seed: {split['seed']}",
        f"Split sizes: {len(train_indices)} training, {len(val_indices)} validation, "
        f"{len(test_indices)} test",
        "Evaluation preprocessing: resize to 224 x 224, ToTensor, "
        "normalize with checkpoint mean and standard deviation",
        "",
        f"Test accuracy: {accuracy * 100:.2f}% ({correct_count}/{len(test_indices)})",
        f"Correct predictions: {correct_count}",
        f"Incorrect predictions: {incorrect_count}",
        "",
        "Classification report:",
        report_text,
        "Confusion matrix (rows=actual, columns=predicted):",
        "Class order: " + ", ".join(class_names),
        str(matrix.tolist()),
        "",
        f"Per-image predictions and correctness: {PREDICTIONS_PATH.relative_to(ROOT)}",
        "Prediction confidence is a model probability estimate, not a guarantee "
        "of correctness.",
        "This evaluation uses the test set only for final reporting; it was not "
        "used to select the model.",
    ]
    REPORT_PATH.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    figure, axis = plt.subplots(figsize=(8, 6))
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    axis.set_xticks(labels, class_names, rotation=25, ha="right")
    axis.set_yticks(labels, class_names)
    axis.set_xlabel("Predicted disease")
    axis.set_ylabel("Actual disease")
    axis.set_title("Final test confusion matrix - RiceCNN baseline")
    for row in range(len(class_names)):
        for column in range(len(class_names)):
            axis.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
            )
    figure.tight_layout()
    figure.savefig(CONFUSION_PATH, dpi=150)
    plt.close(figure)

    print("\n".join(report_lines))
    print(f"\nSaved metrics: {METRICS_PATH}")
    print(f"Saved confusion matrix: {CONFUSION_PATH}")


if __name__ == "__main__":
    main()
