# Rice Leaf Disease Classification Using PyTorch

## Overview

This project classifies rice leaf images into three disease classes using a custom convolutional neural network (CNN) built with PyTorch.

## Problem Statement

Early identification of rice leaf diseases can support agricultural decision-making. This project demonstrates a small image-classification workflow, but it is not a validated clinical or agricultural diagnosis system.

## Dataset

- 120 images total
- 40 images per class
- Classes:
  - Bacterial leaf blight
  - Brown spot
  - Leaf smut

The dataset is local to this project and is not included in Git.

## Technologies

- Python
- PyTorch and Torchvision
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Pillow

## Project Structure

```text
rice-leaf-disease-classifier/
├── dataset/raw/
├── models/rice_cnn.pth
├── notebooks/
├── results/
├── src/
├── requirements.txt
└── README.md
```

## Preprocessing

Images are resized to 224 × 224, converted to tensors, and normalized with ImageNet mean `[0.485, 0.456, 0.406]` and standard deviation `[0.229, 0.224, 0.225]`. Training images additionally use horizontal flipping, random rotation, and color jitter.

## Reproducible Split

A fixed seed of 42 creates a stratified 70/15/15 train/validation/test split. The indices are saved in `results/split_indices.json`. Training and test evaluation use the same split.

## CNN Architecture

The selected model is the original `RiceCNN` checkpoint at `models/rice_cnn.pth`. It has three convolution blocks (3→32→64→128 channels), each with convolution, ReLU, and max pooling; adaptive average pooling; and a classifier of 128→64→3 with dropout (0.4). The model has 101,699 parameters. The checkpoint loads strictly into this architecture.

Training settings:

- CrossEntropyLoss
- Adam optimizer
- Learning rate: 0.001
- Weight decay: 0.0001
- Batch size: 16
- Epochs: 10
- CPU or CUDA, depending on availability

The checkpoint is saved based on the best validation accuracy.

The original baseline notebook writes its own checkpoint to `notebooks/models/rice_cnn.pth`. That notebook artifact is separate from the selected project checkpoint at `models/rice_cnn.pth`; final evaluation and default inference use the project-level checkpoint.

## Final Baseline Evaluation

The selected checkpoint is the original three-block `RiceCNN`, selected at epoch 9 using validation data only. Its best validation accuracy was **66.67%** and validation loss was **0.8223**. The final evaluation loaded this checkpoint and used the saved seed-42 split without retraining or changing the weights.

The fixed test set contains 18 images. Test accuracy was **38.89% (7 correct, 11 incorrect)**.

| Class | Precision | Recall | F1-score | Test images |
|---|---:|---:|---:|---:|
| Bacterial leaf blight | 0.25 | 0.33 | 0.29 | 6 |
| Brown spot | 0.56 | 0.83 | 0.67 | 6 |
| Leaf smut | 0.00 | 0.00 | 0.00 | 6 |
| Accuracy |  |  | 0.39 | 18 |

Confusion matrix (rows are actual classes; columns are predicted classes; order: bacterial leaf blight, brown spot, leaf smut):

```text
[[2, 3, 1],
 [1, 5, 0],
 [5, 1, 0]]
```

None of the six actual Leaf smut test images were classified correctly: five were predicted as bacterial leaf blight and one as brown spot. The model predicted Leaf smut once, for a bacterial leaf blight image, which is why Leaf smut precision is also zero. This is a verified pattern in this small test set, not proof of its cause. Limited training examples and visual variation or overlap are possible contributors, but the evaluation alone cannot establish why these errors occurred.

Detailed output is saved in `results/final_test_evaluation_report.txt` and `results/final_test_metrics.json`. Per-image actual/predicted labels, confidence estimates, and correctness are in `results/final_test_predictions.csv`. The final confusion matrix is `results/final_test_confusion_matrix.png`. Confidence is not a guarantee of prediction correctness.

## Dataset Investigation

Run the read-only dataset investigation utility with:

```powershell
python src/investigate_dataset.py
```

It checks the local images and saved split, then writes audit details and visualizations under `results/`. It does not move or relabel images.

## Preprocessing Experiment 1

Run the controlled aspect-preserving resize experiment with:

```powershell
python src/run_preprocessing_experiment.py
```

This experiment reads the existing split without regenerating it and saves its CNN weights separately as `models/rice_cnn_preprocess_exp1.pth`. It uses aspect-ratio-preserving resize, light padding, and rotation fill matched to that padding. Training and validation history are written to `results/preprocessing_experiment1_history.json`.

Measured validation results:

| Preprocessing | Validation accuracy | Validation loss |
|---|---:|---:|
| Original direct resize | 66.67% | 0.8223 |
| Aspect-preserving resize | 55.56% | 1.0023 |

The original configuration was selected using validation results. Its held-out test accuracy was 38.89%. Leaf smut validation recall was 0.33 for both configurations; only the selected model was evaluated on the test split. See `results/preprocessing_experiment1_report.txt` for details.

To run inference with the separate experimental checkpoint:

```powershell
python src/predict.py "path\to\leaf_image.jpg" --checkpoint models/rice_cnn_preprocess_exp1.pth
```

## Rotation Ablation Experiment 2

Run the rotation ablation with:

```powershell
python src/run_rotation_ablation.py
```

The experiment compares the existing rotation baseline to a run with only `RandomRotation` removed. It reads the saved split and baseline history, and does not evaluate the held-out test set.

| Configuration | Training accuracy | Validation accuracy | Training loss | Validation loss | Leaf smut validation recall |
|---|---:|---:|---:|---:|---:|
| Original, with rotation | 54.76% | 66.67% | 0.8512 | 0.8223 | 0.33 |
| Without rotation | 48.81% | 61.11% | 0.8616 | 0.8524 | 0.33 |

The original configuration performed better overall on this validation split; removing rotation did not improve Leaf smut recall. The separate no-rotation checkpoint is `models/rice_cnn_no_rotation_exp2.pth`. Metrics, history, and validation charts are saved as `results/rotation_ablation_*`.

## Class-Weighted Loss Experiment 3

Run the class-weighted loss experiment with:

```powershell
python src/run_weighted_loss_experiment.py
```

Weights are calculated only from labels in the saved training indices. The training split has 28 images per class, so the formula gives a weight of `1.0` to each class. The weighted and ordinary losses are therefore equivalent for this split. Both runs measured 66.67% validation accuracy and 0.8223 validation loss; Leaf smut validation recall remained 0.33. The weighted checkpoint is saved separately as `models/rice_cnn_weighted_exp3.pth`. The test set was not evaluated.

## Four-Block CNN Experiment 4

Run the controlled architecture experiment with:

```powershell
python src/run_architecture_experiment.py
```

Only the CNN architecture changed: the experimental model adds a fourth convolutional block (128 to 256 channels) and retains adaptive average pooling and a compact classifier. The fixed seed-42 split, original preprocessing and augmentation, optimizer, learning rate, weight decay, batch size, and 10-epoch schedule were retained. Model selection used validation data only; the held-out test set was not evaluated.

| Configuration | Parameters | Training accuracy | Validation accuracy | Training loss | Validation loss | Leaf smut validation recall |
|---|---:|---:|---:|---:|---:|---:|
| Original baseline | 101,699 | 54.76% | 66.67% | 0.8512 | 0.8223 | 0.33 |
| Four-block CNN | 405,059 | 47.62% | 55.56% | 0.9254 | 0.8258 | 0.33 |

The original baseline was selected: it had higher validation accuracy and lower validation loss, while Leaf smut recall did not improve with the deeper architecture. The experimental checkpoint is saved separately as `models/rice_cnn_deeper_exp4.pth`. Detailed validation metrics and confusion matrices are in `results/architecture_exp4_metrics.json` and `results/architecture_exp4_report.txt`; training and comparison plots are in `results/architecture_exp4_training_curves.png`, `results/architecture_exp4_curves.png`, and `results/architecture_exp4_confusion.png`.

## Learning Rate Experiment 5

Run the smaller learning-rate experiment with:

```powershell
python src/run_learning_rate_experiment.py
```

The original three-block CNN, seed-42 split, preprocessing and augmentation, Adam optimizer, weight decay, batch size, and 10-epoch schedule were retained. Only the learning rate changed from `0.001` to `0.0005`. The baseline checkpoint was preserved, and model selection used validation data only.

| Configuration | Train accuracy | Validation accuracy | Train loss | Validation loss | Leaf smut validation recall |
|---|---:|---:|---:|---:|---:|
| Baseline, lr=0.001 | 54.76% | 66.67% | 0.8512 | 0.8223 | 0.33 |
| Smaller rate, lr=0.0005 | 52.38% | 61.11% | 0.9196 | 0.8773 | 0.33 |

The smaller learning rate did not improve validation accuracy or loss, and Leaf smut recall stayed at 0.33. The baseline was selected; the held-out test set was not loaded or evaluated. The lower-rate checkpoint is separate at `models/rice_cnn_lr_exp5.pth`. Detailed per-class metrics and confusion matrices are in `results/learning_rate_exp5_metrics.json` and `results/learning_rate_exp5_report.txt`; learning curves and plots are in `results/learning_rate_exp5_training_curves.png`, `results/learning_rate_exp5_comparison.png`, and `results/learning_rate_exp5_confusion.png`.

## Installation

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Training

```powershell
python src/train.py
python src/evaluate.py
python src/visualize_data.py
```

Training creates `models/rice_cnn.pth`, writes `results/split_indices.json`, and generates training visualizations. `src/train.py` retrains and writes the checkpoint/split; do not run it if you intend to preserve the currently selected model and saved split.

## Prediction

```powershell
python src/predict.py "dataset/raw/Leaf smut/DSC_0336.jpg"
```

The command prints the predicted disease and softmax confidence. Confidence is a model probability estimate, not a guarantee that the diagnosis is correct.

## Limitations

- The dataset contains only 120 images.
- The test set contains only 18 images (six per class), so per-class metrics can change substantially with a small number of different predictions.
- Test accuracy is 38.89%, and Leaf smut recall is 0.00%; the model should not be considered reliable for real-world diagnosis.
- No external or independent validation dataset was used.
- The model does not provide a medically or agriculturally certified diagnosis.
- A small dataset can lead to unstable or overfit results.

## Future Improvements

- Collect more and more diverse images.
- Use data augmentation more systematically.
- Compare with a pretrained transfer-learning model.
- Use cross-validation.
- Add external validation and calibration.
- Deploy a prediction interface only after reliable validation.
