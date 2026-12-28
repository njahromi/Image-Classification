# Basic Image Classification with CNN (CIFAR-10)

A simple Convolutional Neural Network (CNN) project for classifying images from the CIFAR-10 dataset using PyTorch.

## Features
- CNN with Conv2d, BatchNorm2d, MaxPool2d, dropout, and fully connected layers
- Training augmentation: random crop, horizontal flip, rotation, and color jitter
- Train / validation / test split (45,000 / 5,000 / 10,000) so the test set stays held out
- Best checkpoint selected by validation accuracy
- Training, evaluation, and demo scripts
- Plots for training history, sample predictions, and per-class accuracy
- GPU (CUDA) support when available

## Project Structure
```
├── dataset.py         # CIFAR-10 loading, augmentation, and splits
├── model.py           # CNN model definition
├── train.py           # Training script
├── evaluate.py        # Test-set evaluation and visualization
├── demo.py            # Interactive demo (image file or webcam)
├── requirements.txt   # Python dependencies
├── README.md          # Project documentation
└── .gitignore         # Files and folders to ignore in git
```

## Setup
1. **Clone the repository**
   ```bash
   git clone <repo-url>
   cd Image-Classification
   ```
2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## Usage
### 1. Train the Model
```bash
python train.py
```
- Trains for 50 epochs with batch size 128 and Adam (`lr=0.001`).
- Uses 45,000 training images and 5,000 validation images from the official CIFAR-10 training set.
- Saves the best model as `best_model.pth` based on validation accuracy.
- Writes training and validation curves to `training_history.png`.

### 2. Evaluate the Model
```bash
python evaluate.py
```
- Loads `best_model.pth` and evaluates on the 10,000-image CIFAR-10 test set.
- Prints overall test accuracy.
- Saves `predictions_visualization.png` and `class_accuracy.png`.

Train the model before evaluation. Checkpoints from older versions of this project will not load, because the CNN now includes BatchNorm layers.

### 3. Run the Demo
```bash
python demo.py
```
- Interactive menu for classifying a local image or using a webcam.
- Input images are resized to 32×32 to match CIFAR-10.
- Webcam controls: press `q` to quit, `s` to save the current frame.

## Dataset and Classes
CIFAR-10 downloads automatically into `data/`. The 10 classes are:

`airplane`, `automobile`, `bird`, `cat`, `deer`, `dog`, `frog`, `horse`, `ship`, `truck`

Validation images use the same non-augmented preprocessing as the test set. The split is deterministic (`seed=42`).

## Model
Three convolution blocks (32 → 64 → 128 channels), each with two `Conv2d` layers, BatchNorm, ReLU, and max pooling. The classifier is a 512-unit fully connected layer with dropout, followed by a 10-class output layer.

## Notes
- Model checkpoints and plots are saved in the project root.
- For the webcam demo, use a working camera. OpenCV is installed with `requirements.txt`.
- Webcam frames are ordinary photos resized to 32×32, so live predictions are noisier than CIFAR-10 test images.

## Requirements
- Python 3.8+
- `torch>=2.0.0`
- `torchvision>=0.15.0`
- `numpy>=1.21.0`
- `matplotlib>=3.5.0`
- `tqdm>=4.64.0`
- `Pillow>=9.0.0`
- `opencv-python>=4.8.0`

Install all requirements with:
```bash
pip install -r requirements.txt
```

## License
MIT License
