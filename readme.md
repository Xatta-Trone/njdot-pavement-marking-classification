# Pavement Condition Classification Models

## Overview
This repository implements deep learning models for classifying pavement conditions using various architectures for NJDOT project. Each model is trained to categorize pavement images into three condition classes (Good, Medium and Poor).

## Model Architectures
- Basic CNN (128x128)
- MobileNetV2 (128x128)
- EfficientNetB0 (224x224)
- ResNet50 (224x224)
- DenseNet121 (224x224)
- InceptionV3 (299x299)

## Dataset Structure
```
dataset/
├── train/
│   ├── class1/
│   ├── class2/
│   └── class3/
├── valid/
│   ├── class1/
│   ├── class2/
│   └── class3/
└── test/
    ├── class1/
    ├── class2/
    └── class3/
```

## Requirements

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install tensorflow nvidia-pyindex nvidia-cuda-runtime-cu12
pip install tensorflow scikit-learn matplotlib seaborn
```

## Model Features
- Transfer learning with ImageNet weights
- 100 training epochs
- Adam optimizer
- Categorical crossentropy loss
- Dropout layers for regularization
- GPU acceleration support

## Output Files
Each model generates:
- Model weights (*.h5)
- Training metrics (CSV)
- Confusion matrix plots
- Classification reports

## Hardware Requirements
- CUDA-compatible GPU recommended
- Minimum 8GB GPU memory
- CUDA 11.8+ and cuDNN

## Usage
1. Prepare dataset in required structure
2. Install dependencies
3. Open `modeling.ipynb`
4. Run desired model sections

## Metrics Tracked
- Training/Validation Accuracy
- Training/Validation Loss
- Test Set Performance
- Classification Reports
- Confusion Matrices

## Model Training History
All training histories are saved as CSV files:
- `pavement_cnn_training_history.csv`
- `pavement_MobileNetV2_training_history.csv`
- `pavement_efficientnetb0_training_history.csv`
- `pavement_resnet50_training_history.csv`
- `pavement_densenet121_training_history.csv`
- `pavement_inceptionv3_training_history.csv`