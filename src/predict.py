import argparse
from pathlib import Path

import torch
from PIL import Image, ImageOps, UnidentifiedImageError

from data import IMAGE_SIZE, MEAN, STD, get_aspect_eval_transform, get_eval_transform
from model import RiceCNN


ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "rice_cnn.pth"


def predict_image(image_path, checkpoint_path=MODEL_PATH):
    image_path = Path(image_path)
    checkpoint_path = Path(checkpoint_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if checkpoint.get("architecture", "RiceCNN") != "RiceCNN":
        raise ValueError(
            "Prediction currently supports RiceCNN checkpoints only."
        )

    class_names = checkpoint.get("class_names")
    if not isinstance(class_names, list) or not class_names:
        raise ValueError("Checkpoint is missing a valid class_names list.")

    image_size = checkpoint.get("image_size", IMAGE_SIZE)
    mean = checkpoint.get("mean", MEAN)
    std = checkpoint.get("std", STD)
    if not isinstance(image_size, int) or image_size <= 0:
        raise ValueError("Checkpoint image_size must be a positive integer.")
    if (
        len(mean) != 3
        or len(std) != 3
        or any(value <= 0 for value in std)
    ):
        raise ValueError("Checkpoint normalization metadata is invalid.")

    model = RiceCNN(num_classes=len(class_names)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    preprocessing = checkpoint.get("preprocessing", "stretch_224")
    if preprocessing == "aspect_pad_v1":
        transform = get_aspect_eval_transform(image_size, mean, std)
    elif preprocessing == "stretch_224":
        transform = get_eval_transform(image_size, mean, std)
    else:
        raise ValueError(f"Unsupported checkpoint preprocessing: {preprocessing}")

    try:
        with Image.open(image_path) as image:
            rgb_image = ImageOps.exif_transpose(image).convert("RGB")
            tensor = transform(rgb_image).unsqueeze(0).to(device)
    except (UnidentifiedImageError, OSError) as error:
        raise ValueError(f"Unsupported or unreadable image: {image_path}") from error

    with torch.no_grad():
        probabilities = torch.softmax(model(tensor), dim=1)[0]
        confidence, predicted_index = probabilities.max(dim=0)

    return class_names[predicted_index.item()], confidence.item()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict a rice leaf disease.")
    parser.add_argument("image_path", help="Path to an image")
    parser.add_argument(
        "--checkpoint",
        default=str(MODEL_PATH),
        help="Checkpoint path (defaults to the original rice_cnn.pth)",
    )
    args = parser.parse_args()

    try:
        disease, confidence = predict_image(args.image_path, args.checkpoint)
        print(f"Predicted class: {disease}")
        print(f"Confidence: {confidence * 100:.2f}%")
    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}")
