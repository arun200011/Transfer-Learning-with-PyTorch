# Project 13: Transfer Learning with PyTorch

## Overview

This project demonstrates transfer learning using a pretrained **ResNet-18** convolutional neural network to classify images from the CIFAR-10 dataset. Two approaches were implemented and compared:

1. **Feature Extraction** — freezes the pretrained feature layers and trains only the final classification layer.
2. **Fine-Tuning** — unfreezes the final ResNet block (`layer4`) and the classification layer (`fc`) to adapt the model to CIFAR-10.

The objective was to compare the performance of these two approaches on an unseen test dataset.

## Objectives

- Understand transfer learning in deep learning.
- Load a pretrained ResNet-18 model using PyTorch.
- Prepare the CIFAR-10 dataset for transfer learning.
- Implement feature extraction and fine-tuning.
- Train and evaluate the models.
- Analyze results using accuracy, loss, a confusion matrix, and a classification report.

## Technologies Used

- Python 3.10
- PyTorch 2.6.0
- Torchvision 0.21.0
- NumPy
- Matplotlib
- Pandas
- Scikit-learn
- VS Code / Jupyter Notebook
- CUDA-enabled NVIDIA GPU

## Dataset

**CIFAR-10** contains 60,000 color images distributed across 10 classes.

| Dataset split | Number of images |
|---|---:|
| Training set | 50,000 |
| Test set | 10,000 |
| Total | 60,000 |

The 10 classes are:

- Airplane
- Automobile
- Bird
- Cat
- Deer
- Dog
- Frog
- Horse
- Ship
- Truck

### Image preprocessing

The images were resized to 224 × 224 pixels to match the expected input size of ResNet-18. They were converted to tensors and normalized using ImageNet mean and standard deviation values.

## Model Architecture

The project uses **ResNet-18 pretrained on ImageNet** through Torchvision.

The original 1,000-class classification layer was replaced with a new fully connected layer containing 10 outputs, corresponding to the CIFAR-10 classes.

### 1. Feature Extraction

- The pretrained ResNet-18 parameters were frozen.
- Only the final fully connected layer (`fc`) was trained.
- The optimizer was Adam with a learning rate of `0.001`.
- The model was trained for 5 epochs.

### 2. Fine-Tuning

The fine-tuning experiment started from the trained feature-extraction model.

- Earlier layers (`conv1`, `layer1`, `layer2`, and `layer3`) remained frozen.
- `layer4` and `fc` were unfrozen and trained.
- Adam was used with separate learning rates:
  - `layer4`: `0.0001`
  - `fc`: `0.0005`
- The model was trained for 3 epochs.

Fine-tuning allowed the deeper feature representations to adapt to CIFAR-10 rather than relying entirely on the original ImageNet features.

## Training Results

### Feature Extraction

| Epoch | Training loss | Training accuracy |
|---|---:|---:|
| 1 | 0.8048 | 73.40% |
| 2 | 0.6366 | 78.01% |
| 3 | 0.6192 | 78.56% |
| 4 | 0.6055 | 79.05% |
| 5 | 0.6006 | 79.36% |

### Fine-Tuning

| Epoch | Training loss | Training accuracy |
|---|---:|---:|
| 1 | 0.4225 | 85.85% |
| 2 | 0.1684 | 94.24% |
| 3 | 0.0895 | 96.85% |

Training loss decreased and training accuracy increased in both experiments. Fine-tuning achieved substantially higher training accuracy within three epochs.

## Test Evaluation

Both models were evaluated on the same 10,000 CIFAR-10 test images.

| Metric | Feature Extraction | Fine-Tuning |
|---|---:|---:|
| Test accuracy | 80.36% | **90.20%** |
| Test loss | 0.5763 | **0.3685** |
| Correct predictions | 8,036 | **9,020** |
| Incorrect predictions | 1,964 | **980** |

Fine-tuning improved test accuracy by **9.84 percentage points** and reduced the number of incorrect predictions by 984.

This corresponds to approximately a 50.1% reduction in classification errors compared with feature extraction.

## Per-Class Recall

Recall measures the proportion of images belonging to a class that the model correctly identifies.

| Class | Feature Extraction | Fine-Tuning | Change |
|---|---:|---:|---:|
| Airplane | 76.5% | 93.0% | +16.5 pp |
| Automobile | 90.4% | 91.8% | +1.4 pp |
| Bird | 73.4% | 87.3% | +13.9 pp |
| Cat | 72.9% | 83.8% | +10.9 pp |
| Deer | 82.3% | 83.7% | +1.4 pp |
| Dog | 70.2% | 85.9% | +15.7 pp |
| Frog | 86.4% | 93.2% | +6.8 pp |
| Horse | 75.6% | 93.2% | +17.6 pp |
| Ship | 91.5% | 94.3% | +2.8 pp |
| Truck | 84.4% | 95.8% | +11.4 pp |

The fine-tuned model improved recall for all 10 classes.

- **Largest improvement:** Horse, with a 17.6 percentage-point increase.
- **Highest fine-tuned recall:** Truck, at 95.8%.
- **Lowest fine-tuned recall:** Cat, at 83.8%.

The fine-tuned confusion matrix showed that cat-versus-dog classification remained a notable source of errors: 101 dogs were predicted as cats, and 90 cats were predicted as dogs. Automobile-versus-truck and deer-versus-horse confusion also remained.

## Confusion Matrix and Classification Report

The confusion matrix compares actual labels with predicted labels:

- Rows represent actual classes.
- Columns represent predicted classes.
- Diagonal values represent correct predictions.
- Off-diagonal values represent misclassifications.

The classification report includes precision, recall, F1-score, and support for each class.

These tools helped identify class-specific strengths and remaining classification errors beyond the overall test accuracy.

## Project Results

The experiments demonstrate that fine-tuning the later layers of a pretrained ResNet-18 model can improve performance on CIFAR-10 compared with training only the final classification layer.

The fine-tuned model achieved **90.20% test accuracy**, compared with 80.36% for feature extraction. It also achieved lower test loss and improved recall across all classes.

The difference between the fine-tuned training accuracy (96.85%) and test accuracy (90.20%) indicates a training–test performance gap. Further validation and regularization experiments could investigate whether generalization can be improved.

## Files and Saved Results

The notebook saves model checkpoints and evaluation results in a `project13_results` directory.

Expected files include:

- `resnet18_feature_extraction_baseline.pth` — baseline model checkpoint.
- `resnet18_finetuned.pth` — fine-tuned model checkpoint.
- `baseline_confusion_matrix.csv` — baseline confusion matrix.
- `baseline_classification_report.csv` — baseline classification report.
- `model_comparison.csv` — overall model comparison.
- `per_class_recall_comparison.csv` — per-class recall comparison.

The notebook also generates confusion matrices and training loss and accuracy plots.

## Conclusion

This project successfully implemented and compared feature extraction and fine-tuning using a pretrained ResNet-18 model.

Feature extraction achieved 80.36% test accuracy, while fine-tuning achieved 90.20%. Fine-tuning also improved recall for every CIFAR-10 class and reduced classification errors by approximately half.

The results show the value of adapting pretrained deep learning models to a target dataset rather than training only a new classification layer.

## Future Improvements

Possible extensions include:

- Experimenting with additional fine-tuning epochs.
- Using a validation set to monitor generalization.
- Applying data augmentation.
- Using a learning-rate scheduler.
- Investigating the remaining cat-versus-dog and automobile-versus-truck errors.
- Comparing ResNet-18 with other pretrained architectures.
