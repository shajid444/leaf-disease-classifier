import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

from data import SEED, create_split, create_subsets, set_seed
from model import RiceCNN


ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = ROOT / "dataset" / "raw"
MODEL_PATH = ROOT / "models" / "rice_cnn.pth"
RESULTS_PATH = ROOT / "results"
SPLIT_PATH = RESULTS_PATH / "split_indices.json"
EPOCHS = 10
BATCH_SIZE = 16
WEIGHT_DECAY = 0.0001
LEARNING_RATE = 0.001


def evaluate_loss(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    return total_loss / len(loader), correct / total


def main():
    set_seed(SEED)
    RESULTS_PATH.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    train_data, val_data, test_data, split, subsets = create_subsets(DATASET_PATH)
    create_split(DATASET_PATH, SPLIT_PATH, SEED)

    train_loader = DataLoader(subsets["train"], batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(subsets["val"], batch_size=BATCH_SIZE, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RiceCNN(num_classes=len(split["class_names"])).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )

    train_losses = []
    train_accuracies = []
    val_losses = []
    val_accuracies = []
    best_val_accuracy = -1.0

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
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        train_loss = running_loss / len(train_loader)
        train_accuracy = correct / total
        val_loss, val_accuracy = evaluate_loss(model, val_loader, criterion, device)

        train_losses.append(train_loss)
        train_accuracies.append(train_accuracy)
        val_losses.append(val_loss)
        val_accuracies.append(val_accuracy)

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} "
            f"Train Accuracy: {train_accuracy * 100:.2f}% "
            f"Val Loss: {val_loss:.4f} "
            f"Val Accuracy: {val_accuracy * 100:.2f}%"
        )

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": split["class_names"],
                    "seed": SEED,
                    "epoch": epoch + 1,
                    "best_val_accuracy": best_val_accuracy,
                    "train_indices": split["train_indices"],
                    "val_indices": split["val_indices"],
                    "test_indices": split["test_indices"],
                    "image_size": 224,
                    "mean": [0.485, 0.456, 0.406],
                    "std": [0.229, 0.224, 0.225],
                },
                MODEL_PATH,
            )

    (RESULTS_PATH / "training_history.json").write_text(
        json.dumps(
            {
                "train_losses": train_losses,
                "train_accuracies": train_accuracies,
                "val_losses": val_losses,
                "val_accuracies": val_accuracies,
                "best_val_accuracy": best_val_accuracy,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    epochs = range(1, EPOCHS + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, train_losses, marker="o", label="Train")
    axes[0].plot(epochs, val_losses, marker="o", label="Validation")
    axes[0].set(title="Loss", xlabel="Epoch", ylabel="Loss")
    axes[0].legend()

    axes[1].plot(
        epochs, [value * 100 for value in train_accuracies],
        marker="o", label="Train"
    )
    axes[1].plot(
        epochs, [value * 100 for value in val_accuracies],
        marker="o", label="Validation"
    )
    axes[1].set(title="Accuracy", xlabel="Epoch", ylabel="Accuracy (%)")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(RESULTS_PATH / "training_curves.png", dpi=150)
    plt.close(fig)

    print(f"Best validation accuracy: {best_val_accuracy * 100:.2f}%")
    print(f"Saved checkpoint: {MODEL_PATH}")


if __name__ == "__main__":
    main()
