import torch
import torch.nn.functional as F
import cv2
from PIL import Image
import matplotlib.pyplot as plt
from torchvision import transforms
import os

from model import get_model
from dataset import get_cifar10_classes

class ImageClassifierDemo:
    def __init__(self, model_path='best_model.pth'):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.classes = get_cifar10_classes()
        
        # Load model
        if os.path.exists(model_path):
            self.model = get_model(num_classes=10, device=self.device)
            self.model.load_state_dict(torch.load(model_path, map_location=self.device, weights_only=True))
            self.model.eval()
            print(f"Model loaded from {model_path}")
        else:
            print(f"Model file {model_path} not found. Please train the model first.")
            self.model = None
        
        # Define transforms
        self.transform = transforms.Compose([
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
    
    def predict_image(self, image_path):
        """Predict class for an image file"""
        if self.model is None:
            print("No model loaded!")
            return
        
        try:
            # Load and preprocess image
            image = Image.open(image_path).convert('RGB')
            image_tensor = self.transform(image).unsqueeze(0).to(self.device)
            
            # Make prediction
            with torch.no_grad():
                output = self.model(image_tensor)
                probabilities = F.softmax(output, dim=1)
                predicted_class = torch.argmax(output, dim=1).item()
                confidence = probabilities[0][predicted_class].item()
            
            # Display results
            self.display_prediction(image, predicted_class, confidence, probabilities[0].cpu().numpy())
            
        except Exception as e:
            print(f"Error processing image: {e}")
    
    def predict_from_camera(self):
        """Real-time prediction from webcam"""
        if self.model is None:
            print("No model loaded!")
            return
        
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Could not open camera")
            return
        
        print("Press 'q' to quit, 's' to save current frame")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame")
                break
            
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Preprocess frame
            pil_image = Image.fromarray(frame_rgb)
            image_tensor = self.transform(pil_image).unsqueeze(0).to(self.device)
            
            # Make prediction
            with torch.no_grad():
                output = self.model(image_tensor)
                probabilities = F.softmax(output, dim=1)
                predicted_class = torch.argmax(output, dim=1).item()
                confidence = probabilities[0][predicted_class].item()
            
            # Display prediction on frame
            label = f"{self.classes[predicted_class]}: {confidence:.2f}"
            cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # Show frame
            cv2.imshow('Image Classification Demo', frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                # Save current frame with prediction
                filename = f"captured_{self.classes[predicted_class]}_{confidence:.2f}.jpg"
                cv2.imwrite(filename, frame)
                print(f"Frame saved as {filename}")
        
        cap.release()
        cv2.destroyAllWindows()
    
    def display_prediction(self, image, predicted_class, confidence, probabilities):
        """Display image with prediction results"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Display image
        ax1.imshow(image)
        ax1.set_title(f'Predicted: {self.classes[predicted_class]}\nConfidence: {confidence:.2f}')
        ax1.axis('off')
        
        # Display probability distribution
        bars = ax2.bar(self.classes, probabilities, color='skyblue', edgecolor='navy')
        ax2.set_title('Class Probabilities')
        ax2.set_xlabel('Classes')
        ax2.set_ylabel('Probability')
        ax2.tick_params(axis='x', rotation=45, ha='right')
        
        # Highlight predicted class
        bars[predicted_class].set_color('red')
        
        # Add value labels on bars
        for bar, prob in zip(bars, probabilities):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{prob:.3f}', ha='center', va='bottom', fontsize=8)
        
        plt.tight_layout()
        plt.show()
    
    def interactive_demo(self):
        """Interactive demo with menu options"""
        while True:
            print("\n" + "="*50)
            print("Image Classification Demo")
            print("="*50)
            print("1. Predict from image file")
            print("2. Real-time camera prediction")
            print("3. Exit")
            
            choice = input("\nEnter your choice (1-3): ").strip()
            
            if choice == '1':
                image_path = input("Enter image path: ").strip()
                if os.path.exists(image_path):
                    self.predict_image(image_path)
                else:
                    print("File not found!")
            
            elif choice == '2':
                print("Starting camera... Press 'q' to quit, 's' to save frame")
                self.predict_from_camera()
            
            elif choice == '3':
                print("Goodbye!")
                break
            
            else:
                print("Invalid choice! Please enter 1, 2, or 3.")

def main():
    demo = ImageClassifierDemo()
    demo.interactive_demo()

if __name__ == "__main__":
    main() 