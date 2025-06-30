# Basic Image Classification with CNN (CIFAR-10)

A simple Convolutional Neural Network (CNN) project for classifying images from the CIFAR-10 dataset using PyTorch.

## Features
- CNN architecture with Conv2d, MaxPool2d, and fully connected layers
- Data augmentation for training
- Training, evaluation, and demo scripts
- Visualization of training progress and predictions
- Support for GPU (CUDA) if available

## Project Structure
```
├── dataset.py         # Data loading and augmentation
├── model.py           # CNN model definition
├── train.py           # Training script
├── evaluate.py        # Evaluation and visualization
├── demo.py            # Interactive demo (image/webcam)
├── requirements.txt   # Python dependencies
├── README.md          # Project documentation
├── .gitignore         # Files and folders to ignore in git
```

## Setup
1. **Clone the repository**
   ```bash
   git clone <repo-url>
   cd Basic-Image-Classification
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
- Trains the CNN on CIFAR-10.
- Saves the best model as `best_model.pth`.
- Plots training history.

### 2. Evaluate the Model
```bash
python evaluate.py
```
- Loads the best model and evaluates on the test set.
- Visualizes predictions and per-class accuracy.

### 3. Run the Demo
```bash
python demo.py
```
- Interactive menu for classifying your own images or using your webcam.

## Notes
- All data is downloaded automatically to the `data/` folder.
- Model checkpoints and plots are saved in the project root.
- For webcam demo, ensure you have a working camera and OpenCV installed.

## Requirements
- Python 3.7+
- PyTorch
- torchvision
- numpy
- matplotlib
- tqdm
- Pillow
- opencv-python (for demo)

Install all requirements with:
```bash
pip install -r requirements.txt
pip install opencv-python
```

## License
MIT License
