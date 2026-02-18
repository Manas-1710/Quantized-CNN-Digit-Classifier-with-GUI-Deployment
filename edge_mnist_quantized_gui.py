import torch
import torch.nn as nn
import torch.quantization as quantization
from torchvision import transforms
import tkinter as tk
from PIL import Image, ImageDraw, ImageOps
import numpy as np

# Updated model architecture to match TinyMNISTPlus
class TinyMNISTPlus(nn.Module):
    def __init__(self):
        super(TinyMNISTPlus, self).__init__()
        self.quant = quantization.QuantStub()

        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)   # 28x28x16
        self.bn1 = nn.BatchNorm2d(16)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2)                  # 14x14x16

        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)  # 14x14x32
        self.bn2 = nn.BatchNorm2d(32)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2)                  # 7x7x32

        self.conv3 = nn.Conv2d(32, 64, 3, padding=1)  # 7x7x64
        self.bn3 = nn.BatchNorm2d(64)
        self.relu3 = nn.ReLU()

        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(7 * 7 * 64, 128)
        self.relu4 = nn.ReLU()
        self.fc2 = nn.Linear(128, 10)

        self.dequant = quantization.DeQuantStub()

    def forward(self, x):
        x = self.quant(x)
        x = self.pool1(self.relu1(self.bn1(self.conv1(x))))
        x = self.pool2(self.relu2(self.bn2(self.conv2(x))))
        x = self.relu3(self.bn3(self.conv3(x)))
        x = self.flatten(x)
        x = self.relu4(self.fc1(x))
        x = self.fc2(x)
        x = self.dequant(x)
        return x

class DrawingApp:
    def __init__(self, root, model):
        self.root = root
        self.root.title("MNIST Digit Predictor")
        self.model = model
        self.model.eval()
        
        # Canvas settings
        self.canvas_size = 280
        self.brush_size = 20
        
        # Create main frame
        main_frame = tk.Frame(root)
        main_frame.pack(padx=10, pady=10)
        
        # Title
        title = tk.Label(main_frame, text="Draw a digit (0-9)", font=("Arial", 16, "bold"))
        title.grid(row=0, column=0, columnspan=2, pady=10)
        
        # Canvas for drawing
        self.canvas = tk.Canvas(main_frame, width=self.canvas_size, height=self.canvas_size, 
                                bg='black', cursor='cross')
        self.canvas.grid(row=1, column=0, padx=10, pady=10)
        
        # Bind mouse events
        self.canvas.bind('<B1-Motion>', self.paint)
        self.canvas.bind('<Button-1>', self.paint)
        
        # Create PIL image for processing
        self.image = Image.new('L', (self.canvas_size, self.canvas_size), 'black')
        self.draw = ImageDraw.Draw(self.image)
        
        # Right panel for results
        right_frame = tk.Frame(main_frame)
        right_frame.grid(row=1, column=1, padx=10)
        
        # Prediction display
        pred_label = tk.Label(right_frame, text="Prediction:", font=("Arial", 14))
        pred_label.pack(pady=5)
        
        self.prediction_var = tk.StringVar(value="Draw to predict")
        self.prediction_display = tk.Label(right_frame, textvariable=self.prediction_var, 
                                          font=("Arial", 48, "bold"), fg="blue")
        self.prediction_display.pack(pady=20)
        
        # Confidence display
        conf_label = tk.Label(right_frame, text="Confidence:", font=("Arial", 12))
        conf_label.pack(pady=5)
        
        self.confidence_var = tk.StringVar(value="-")
        confidence_display = tk.Label(right_frame, textvariable=self.confidence_var, 
                                     font=("Arial", 14))
        confidence_display.pack(pady=10)
        
        # All probabilities
        prob_label = tk.Label(right_frame, text="Probabilities:", font=("Arial", 10))
        prob_label.pack(pady=5)
        
        self.prob_text = tk.Text(right_frame, height=10, width=15, font=("Courier", 9))
        self.prob_text.pack(pady=5)
        
        # Buttons
        button_frame = tk.Frame(main_frame)
        button_frame.grid(row=2, column=0, columnspan=2, pady=10)
        
        predict_btn = tk.Button(button_frame, text="Predict", command=self.predict, 
                               font=("Arial", 12), bg="green", fg="white", width=10)
        predict_btn.pack(side=tk.LEFT, padx=5)
        
        clear_btn = tk.Button(button_frame, text="Clear", command=self.clear_canvas, 
                             font=("Arial", 12), bg="red", fg="white", width=10)
        clear_btn.pack(side=tk.LEFT, padx=5)
        
        # Auto-predict after drawing (optional)
        self.auto_predict_var = tk.BooleanVar(value=True)
        auto_check = tk.Checkbutton(button_frame, text="Auto-predict", 
                                   variable=self.auto_predict_var, font=("Arial", 10))
        auto_check.pack(side=tk.LEFT, padx=5)
        
        # Status bar
        self.status_var = tk.StringVar(value="Ready")
        status = tk.Label(main_frame, textvariable=self.status_var, 
                         font=("Arial", 9), fg="gray")
        status.grid(row=3, column=0, columnspan=2)
        
        self.last_x, self.last_y = None, None
        
    def paint(self, event):
        x, y = event.x, event.y
        
        # Draw on canvas
        x1, y1 = (x - self.brush_size), (y - self.brush_size)
        x2, y2 = (x + self.brush_size), (y + self.brush_size)
        self.canvas.create_oval(x1, y1, x2, y2, fill='white', outline='white')
        
        # Draw on PIL image
        self.draw.ellipse([x1, y1, x2, y2], fill='white')
        
        # Auto-predict if enabled
        if self.auto_predict_var.get():
            self.root.after(100, self.predict)  # Small delay for smoother drawing
    
    def preprocess_image(self):
        # Resize to 28x28
        img = self.image.resize((28, 28), Image.LANCZOS)
        
        # Convert to numpy array
        img_array = np.array(img, dtype=np.float32) / 255.0
        
        # Normalize (MNIST normalization)
        img_array = (img_array - 0.1307) / 0.3081
        
        # Convert to tensor [1, 1, 28, 28]
        img_tensor = torch.FloatTensor(img_array).unsqueeze(0).unsqueeze(0)
        
        return img_tensor
    
    def predict(self):
        try:
            # Check if canvas is empty
            img_array = np.array(self.image)
            if img_array.max() == 0:
                return
            
            # Preprocess image
            img_tensor = self.preprocess_image()
            
            # Predict
            with torch.no_grad():
                output = self.model(img_tensor)
                probabilities = torch.nn.functional.softmax(output[0], dim=0)
                predicted_digit = output.argmax(dim=1).item()
                confidence = probabilities[predicted_digit].item() * 100
            
            # Update display
            self.prediction_var.set(str(predicted_digit))
            self.confidence_var.set(f"{confidence:.1f}%")
            
            # Update probabilities text
            self.prob_text.delete(1.0, tk.END)
            for digit in range(10):
                prob = probabilities[digit].item() * 100
                bar = "█" * int(prob / 5)
                self.prob_text.insert(tk.END, f"{digit}: {prob:5.1f}% {bar}\n")
            
            self.status_var.set(f"Predicted: {predicted_digit} ({confidence:.1f}%)")
            
        except Exception as e:
            self.status_var.set(f"Error: {str(e)}")
    
    def clear_canvas(self):
        self.canvas.delete("all")
        self.image = Image.new('L', (self.canvas_size, self.canvas_size), 'black')
        self.draw = ImageDraw.Draw(self.image)
        self.prediction_var.set("Draw to predict")
        self.confidence_var.set("-")
        self.prob_text.delete(1.0, tk.END)
        self.status_var.set("Canvas cleared")

def load_model(model_path='mnist_tiny_plus_quantized.pth'):
    """Load the quantized model"""
    device = torch.device('cpu')
    
    # Initialize model
    model = TinyMNISTPlus()
    model.eval()
    
    # Fuse modules (same as training script)
    model = torch.quantization.fuse_modules(
        model,
        [['conv1', 'bn1', 'relu1'],
         ['conv2', 'bn2', 'relu2'],
         ['conv3', 'bn3', 'relu3'],
         ['fc1', 'relu4']]
    )
    
    # Set qconfig and prepare for quantization
    model.qconfig = quantization.get_default_qconfig('fbgemm')
    model = quantization.prepare(model)
    model = quantization.convert(model)
    
    # Load weights
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    print(f"Model loaded from {model_path}")
    return model

def main():
    # Load the trained model
    try:
        model = load_model('mnist_tiny_plus_quantized.pth')
    except FileNotFoundError:
        print("Error: mnist_tiny_plus_quantized.pth not found!")
        print("Please train the model first using the training script.")
        return
    except Exception as e:
        print(f"Error loading model: {e}")
        return
    
    # Create GUI
    root = tk.Tk()
    app = DrawingApp(root, model)
    
    print("Drawing app started!")
    print("Draw a digit (0-9) on the canvas and see the prediction.")
    
    root.mainloop()

if __name__ == '__main__':
    main()