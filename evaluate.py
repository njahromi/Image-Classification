import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
from torchvision import transforms
from PIL import Image
import os

from model import get_model
from dataset import get_cifar10_classes, get_cifar10_transforms

def load_trained_model(model_path, device):
    """Load a trained model from file"""
    model = get_model(num_classes=10, device=device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model

def predict_single_image(model, image_path, device, classes):
    """Predict class for a single image"""
    # Load and preprocess image
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])
    
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    # Make prediction
    with torch.no_grad():
        output = model(image_tensor)
        probabilities = F.softmax(output, dim=1)
        predicted_class = torch.argmax(output, dim=1).item()
        confidence = probabilities[0][predicted_class].item()
    
    return predicted_class, confidence, probabilities[0].cpu().numpy(), image

def visualize_predictions(model, test_loader, device, classes, num_samples=16):
    """Visualize model predictions on test samples"""
    model.eval()
    
    # Get a batch of test images
    data_iter = iter(test_loader)
    images, labels = next(data_iter)
    
    # Make predictions
    with torch.no_grad():
        outputs = model(images.to(device))
        probabilities = F.softmax(outputs, dim=1)
        predicted_classes = torch.argmax(outputs, dim=1)
        confidences = torch.max(probabilities, dim=1)[0]
    
    # Denormalize images for visualization
    mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(3, 1, 1)
    std = torch.tensor([0.2023, 0.1994, 0.2010]).view(3, 1, 1)
    denormalized_images = images * std + mean
    denormalized_images = torch.clamp(denormalized_images, 0, 1)
    
    # Create visualization
    fig, axes = plt.subplots(4, 4, figsize=(16, 16))
    axes = axes.ravel()
    
    for i in range(min(num_samples, len(images))):
        # Plot image
        axes[i].imshow(denormalized_images[i].permute(1, 2, 0))
        
        # Add prediction info
        true_class = classes[labels[i]]
        pred_class = classes[predicted_classes[i]]
        confidence = confidences[i].item()
        
        color = 'green' if predicted_classes[i] == labels[i] else 'red'
        axes[i].set_title(f'True: {true_class}\nPred: {pred_class}\nConf: {confidence:.2f}', 
                         color=color, fontsize=10)
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.savefig('predictions_visualization.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_class_accuracy(model, test_loader, device, classes):
    """Plot accuracy for each class"""
    model.eval()
    
    class_correct = {i: 0 for i in range(len(classes))}
    class_total = {i: 0 for i in range(len(classes))}
    
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            
            for i in range(len(labels)):
                label = labels[i].item()
                pred = predicted[i].item()
                class_total[label] += 1
                if label == pred:
                    class_correct[label] += 1
    
    # Calculate accuracies
    accuracies = []
    for i in range(len(classes)):
        if class_total[i] > 0:
            accuracies.append(100 * class_correct[i] / class_total[i])
        else:
            accuracies.append(0)
    
    # Plot
    plt.figure(figsize=(12, 6))
    bars = plt.bar(classes, accuracies, color='skyblue', edgecolor='navy')
    plt.xlabel('Classes')
    plt.ylabel('Accuracy (%)')
    plt.title('Model Accuracy by Class')
    plt.xticks(rotation=45, ha='right')
    plt.ylim(0, 100)
    
    # Add value labels on bars
    for bar, acc in zip(bars, accuracies):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                f'{acc:.1f}%', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig('class_accuracy.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return accuracies

def evaluate_model(model_path='best_model.pth'):
    """Main evaluation function"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load model
    if not os.path.exists(model_path):
        print(f"Model file {model_path} not found. Please train the model first.")
        return
    
    print("Loading trained model...")
    model = load_trained_model(model_path, device)
    
    # Load test data
    from dataset import load_cifar10_data
    _, test_loader = load_cifar10_data(batch_size=128, num_workers=2)
    
    # Get class names
    classes = get_cifar10_classes()
    
    print("Evaluating model...")
    
    # Test overall accuracy
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    overall_accuracy = 100 * correct / total
    print(f"Overall Test Accuracy: {overall_accuracy:.2f}%")
    
    # Visualize predictions
    print("Creating prediction visualizations...")
    visualize_predictions(model, test_loader, device, classes)
    
    # Plot class-wise accuracy
    print("Creating class accuracy plot...")
    class_accuracies = plot_class_accuracy(model, test_loader, device, classes)
    
    print("Evaluation completed!")

if __name__ == "__main__":
    evaluate_model() 