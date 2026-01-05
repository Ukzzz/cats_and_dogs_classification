# 🐱 Cats vs Dogs Classification 🐕

<div align="center">

![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-Deep_Learning-D00000?style=for-the-badge&logo=keras&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

**A deep learning project for binary image classification using Convolutional Neural Networks (CNN)**

[📖 Overview](#-overview) • [🏗️ Architecture](#️-model-architecture) • [📊 Results](#-results) • [🚀 Quick Start](#-quick-start) • [📁 Project Structure](#-project-structure)

</div>

---

## 📖 Overview

This project implements a **Convolutional Neural Network (CNN)** to classify images of cats and dogs. The model is trained using TensorFlow/Keras and achieves **~92% validation accuracy** after 10 epochs of training.

### Key Features

| Feature         | Description                                     |
| --------------- | ----------------------------------------------- |
| **Dataset**     | 25,000 images (20,000 training + 5,000 testing) |
| **Framework**   | TensorFlow 2.x / Keras                          |
| **Model Type**  | Custom CNN with 5 convolutional blocks          |
| **Accuracy**    | ~92% on validation set                          |
| **GPU Support** | Optimized for NVIDIA GPUs (T4/V100)             |

---

## 📊 Dataset

The dataset is sourced from [Kaggle - Cats vs Dogs](https://www.kaggle.com/datasets/pushpakhinglaspure/cats-vs-dogs) and contains:

```
📦 Dataset Statistics
├── 📂 Training Set:     20,000 images
│   ├── 🐱 Cats:         10,000 images
│   └── 🐕 Dogs:         10,000 images
├── 📂 Testing Set:      5,000 images
│   ├── 🐱 Cats:         2,500 images
│   └── 🐕 Dogs:         2,500 images
└── 📐 Image Size:       Resized to 256×256 pixels
```

### Data Preprocessing

1. **Image Resizing**: All images resized to `256×256` pixels
2. **Normalization**: Pixel values scaled to range `[0, 1]` by dividing by 255
3. **Batch Processing**: Data loaded in batches of 32 for memory efficiency
4. **Label Encoding**: Binary integer labels (0 = Cat, 1 = Dog)

---

## 🏗️ Model Architecture

The CNN architecture consists of **5 convolutional blocks** followed by a fully connected classification head:

```
┌─────────────────────────────────────────────────────────────────┐
│                     MODEL ARCHITECTURE                          │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  INPUT (256, 256, 3)                                            │
│         ↓                                                       │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │  BLOCK 1: Conv2D(32) → BatchNorm → MaxPool              │    │
│  │           Output: (127, 127, 32)                        │    │
│  └─────────────────────────────────────────────────────────┘    │
│         ↓                                                       │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │  BLOCK 2: Conv2D(32) → BatchNorm → MaxPool              │    │
│  │           Output: (62, 62, 32)                          │    │
│  └─────────────────────────────────────────────────────────┘    │
│         ↓                                                       │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │  BLOCK 3: Conv2D(64) → BatchNorm → MaxPool              │    │
│  │           Output: (30, 30, 64)                          │    │
│  └─────────────────────────────────────────────────────────┘    │
│         ↓                                                       │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │  BLOCK 4: Conv2D(64) → BatchNorm → MaxPool              │    │
│  │           Output: (14, 14, 64)                          │    │
│  └─────────────────────────────────────────────────────────┘    │
│         ↓                                                       │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │  BLOCK 5: Conv2D(64) → BatchNorm → MaxPool              │    │
│  │           Output: (6, 6, 64)                            │    │
│  └─────────────────────────────────────────────────────────┘    │
│         ↓                                                       │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │  CLASSIFICATION HEAD                                    │    │
│  │  Flatten → Dense(128) → Dropout(0.6)                    │    │
│  │         → Dense(64)  → Dropout(0.3)                     │    │
│  │         → Dense(1, sigmoid)                             │    │
│  └─────────────────────────────────────────────────────────┘    │
│         ↓                                                       │
│  OUTPUT: Probability (0 = Cat, 1 = Dog)                         │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

### Layer Details

| Layer Type         | Configuration                | Output Shape   | Parameters |
| ------------------ | ---------------------------- | -------------- | ---------- |
| Conv2D             | 32 filters, 3×3 kernel, ReLU | (254, 254, 32) | 896        |
| BatchNormalization | -                            | (254, 254, 32) | 128        |
| MaxPooling2D       | 2×2 pool, stride 2           | (127, 127, 32) | 0          |
| Conv2D             | 32 filters, 3×3 kernel, ReLU | (125, 125, 32) | 9,248      |
| BatchNormalization | -                            | (125, 125, 32) | 128        |
| MaxPooling2D       | 2×2 pool, stride 2           | (62, 62, 32)   | 0          |
| Conv2D             | 64 filters, 3×3 kernel, ReLU | (60, 60, 64)   | 18,496     |
| BatchNormalization | -                            | (60, 60, 64)   | 256        |
| MaxPooling2D       | 2×2 pool, stride 2           | (30, 30, 64)   | 0          |
| Conv2D             | 64 filters, 3×3 kernel, ReLU | (28, 28, 64)   | 36,928     |
| BatchNormalization | -                            | (28, 28, 64)   | 256        |
| MaxPooling2D       | 2×2 pool, stride 2           | (14, 14, 64)   | 0          |
| Conv2D             | 64 filters, 3×3 kernel, ReLU | (12, 12, 64)   | 36,928     |
| BatchNormalization | -                            | (12, 12, 64)   | 256        |
| MaxPooling2D       | 2×2 pool, stride 2           | (6, 6, 64)     | 0          |
| Flatten            | -                            | (2304)         | 0          |
| Dense              | 128 units, ReLU              | (128)          | 295,040    |
| Dropout            | 0.6 rate                     | (128)          | 0          |
| Dense              | 64 units, ReLU               | (64)           | 8,256      |
| Dropout            | 0.3 rate                     | (64)           | 0          |
| Dense              | 1 unit, Sigmoid              | (1)            | 65         |

**Total Parameters:** 406,881 (1.55 MB)

- Trainable: 406,369
- Non-trainable: 512

---

## 📊 Results

### Training Performance

The model was trained for **10 epochs** with the following configuration:

| Hyperparameter | Value                |
| -------------- | -------------------- |
| Optimizer      | Adam                 |
| Loss Function  | Binary Cross-Entropy |
| Batch Size     | 32                   |
| Epochs         | 10                   |
| Learning Rate  | Default (0.001)      |

### Training History

| Epoch  | Training Accuracy | Validation Accuracy | Training Loss | Validation Loss |
| ------ | ----------------- | ------------------- | ------------- | --------------- |
| 1      | 58.82%            | 65.54%              | 0.7648        | 0.6415          |
| 2      | 70.39%            | 67.16%              | 0.5790        | 0.6014          |
| 3      | 76.29%            | 80.06%              | 0.4972        | 0.4378          |
| 4      | 81.63%            | 72.34%              | 0.4159        | 0.5298          |
| 5      | 85.45%            | 86.00%              | 0.3338        | 0.3510          |
| 6      | 89.11%            | 67.04%              | 0.2603        | 0.6077          |
| 7      | 91.19%            | 70.90%              | 0.2204        | 0.7585          |
| 8      | 92.44%            | 77.10%              | 0.1938        | 0.5397          |
| 9      | 93.51%            | 90.58%              | 0.1662        | 0.2271          |
| **10** | **94.59%**        | **91.84%**          | **0.1341**    | **0.2086**      |

### Key Observations

> **✅ Final Performance:** 94.59% training accuracy, 91.84% validation accuracy

> **⚠️ Overfitting:** Some overfitting observed (training > validation accuracy), mitigated by Dropout and BatchNorm

---

## 🚀 Quick Start

### Prerequisites

```bash
# Required packages
pip install tensorflow>=2.0
pip install keras
pip install numpy
pip install matplotlib
pip install opencv-python
```

### Installation

1. **Clone the repository**

```bash
git clone https://github.com/yourusername/cats-vs-dogs-classification.git
cd cats-vs-dogs-classification
```

2. **Set up Kaggle API** (for dataset download)

```bash
mkdir -p ~/.kaggle
cp kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
```

3. **Download the dataset**

```bash
kaggle datasets download -d pushpakhinglaspure/cats-vs-dogs
```

4. **Extract the dataset**

```python
import zipfile
with zipfile.ZipFile("cats-vs-dogs.zip", "r") as zip_ref:
    zip_ref.extractall("data/raw")
```

### Training the Model

```python
# Run the Jupyter notebook
jupyter notebook notebooks/cats_vs_dogs_classification.ipynb
```

### Making Predictions

```python
import cv2
import numpy as np
from tensorflow import keras

# Load the trained model
model = keras.models.load_model('models/saved_models/cats_dogs_model.h5')

# Load and preprocess image
img = cv2.imread('samples/test_image.jpg')
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img = cv2.resize(img, (256, 256))
img = img.reshape((1, 256, 256, 3)) / 255.0

# Make prediction
prediction = model.predict(img)
result = "Dog" if prediction[0][0] > 0.5 else "Cat"
print(f"Prediction: {result} (Confidence: {prediction[0][0]:.4f})")
```

---

## 📁 Project Structure

```
Cats vs Dogs Classification/
│
├── 📂 data/                          # Data directory
│   ├── 📂 raw/                       # Raw, unprocessed data
│   │   └── cats-vs-dogs.zip          # Original dataset zip
│   └── 📂 processed/                 # Preprocessed data
│
├── 📂 models/                        # Model-related files
│   ├── 📂 saved_models/              # Trained model weights (.h5, .keras)
│   └── 📂 checkpoints/               # Training checkpoints
│
├── 📂 notebooks/                     # Jupyter notebooks
│   └── cats_vs_dogs_classification.ipynb
│
├── 📂 src/                           # Source code
│   ├── 📂 data/                      # Data loading & preprocessing
│   │   ├── __init__.py
│   │   ├── data_loader.py            # Dataset loading utilities
│   │   └── preprocessing.py          # Image preprocessing functions
│   │
│   ├── 📂 models/                    # Model definitions
│   │   ├── __init__.py
│   │   ├── cnn_model.py              # CNN architecture definition
│   │   └── train.py                  # Training script
│   │
│   └── 📂 utils/                     # Utility functions
│       ├── __init__.py
│       ├── visualization.py          # Plotting & visualization
│       └── metrics.py                # Custom metrics
│
├── 📂 config/                        # Configuration files
│   ├── config.yaml                   # Main configuration
│   └── hyperparameters.yaml          # Model hyperparameters
│
├── 📂 docs/                          # Documentation
│   ├── API.md                        # API documentation
│   ├── ARCHITECTURE.md               # Detailed architecture docs
│   └── TRAINING_GUIDE.md             # Training instructions
│
├── 📂 tests/                         # Unit tests
│   ├── test_data_loader.py
│   ├── test_model.py
│   └── test_preprocessing.py
│
├── 📂 logs/                          # Training logs
│   └── tensorboard/                  # TensorBoard logs
│
├── 📂 results/                       # Results & outputs
│   ├── 📂 figures/                   # Generated plots
│   └── 📂 metrics/                   # Evaluation metrics
│
├── 📂 samples/                       # Sample images for testing
│   ├── cat.avif
│   └── dog.jfif
│
├── 📄 README.md                      # This file
├── 📄 requirements.txt               # Python dependencies
├── 📄 .gitignore                     # Git ignore rules
└── 📄 LICENSE                        # License file
```

---

## 🔧 Techniques for Reducing Overfitting

The project implements several strategies to combat overfitting:

| Technique               | Implementation                          | Purpose                                                |
| ----------------------- | --------------------------------------- | ------------------------------------------------------ |
| **Dropout**             | 60% after first dense, 30% after second | Randomly disable neurons during training               |
| **Batch Normalization** | After each Conv2D layer                 | Stabilize learning and reduce internal covariate shift |
| **Data Augmentation**   | (Recommended for improvement)           | Generate more training samples                         |
| **Early Stopping**      | (Recommended for improvement)           | Stop training when validation loss plateaus            |
| **L2 Regularization**   | (Recommended for improvement)           | Add penalty for large weights                          |

---

## 🔮 Future Improvements

- [ ] Implement data augmentation (rotation, flipping, zooming)
- [ ] Add early stopping callback
- [ ] Experiment with transfer learning (VGG16, ResNet, EfficientNet)
- [ ] Deploy model as REST API using Flask/FastAPI
- [ ] Create web interface with Streamlit/Gradio
- [ ] Add model explainability (Grad-CAM visualizations)
- [ ] Implement mixed precision training for faster GPU training
- [ ] Add comprehensive unit tests

---

## 📚 Dependencies

```txt
tensorflow>=2.0
keras
numpy
matplotlib
opencv-python
pillow
scikit-learn
```

---

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- Dataset provided by [Kaggle - Cats vs Dogs](https://www.kaggle.com/datasets/pushpakhinglaspure/cats-vs-dogs)
- Built with [TensorFlow](https://www.tensorflow.org/) and [Keras](https://keras.io/)
- Trained on Google Colab with T4 GPU

---

<div align="center">

**Made with ❤️ for learning Deep Learning**

</div>
