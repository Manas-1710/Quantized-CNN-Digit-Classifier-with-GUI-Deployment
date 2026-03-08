# Quantized CNN Digit Classifier with GUI

This project implements a **lightweight convolutional neural network (CNN)** for handwritten digit recognition using **PyTorch**.  
The model is optimized using **post-training static quantization** to improve inference efficiency and reduce computational overhead.

An interactive **Tkinter-based GUI** allows users to draw digits (0–9) on a canvas and receive real-time predictions along with confidence scores.

---

## Project Overview

The system allows users to draw handwritten digits and classify them using a trained neural network model.

Key features include:

- Lightweight CNN architecture
- Post-training quantization for efficient inference
- Real-time digit prediction
- Interactive drawing interface
- Probability visualization for all classes

The model is trained on the **MNIST dataset** and optimized for **CPU-based inference**.

---

## Quantization

To improve inference efficiency, the model uses **PyTorch static quantization**.

Steps performed:

1. Module fusion (Conv + BatchNorm + ReLU)
2. Quantization preparation
3. Conversion to quantized model

Benefits:

- Reduced model size
- Faster CPU inference
- Lower memory usage

---

## Graphical User Interface

A **Tkinter-based drawing interface** allows users to interact with the model.

Features:

- Canvas for drawing digits
- Automatic prediction while drawing
- Confidence score display
- Probability distribution for all digits
- Clear canvas option

The drawn image is preprocessed to **28 × 28 grayscale** before inference.

---

## Image Preprocessing

Before feeding the input to the model:

1. Canvas image resized to **28 × 28**
2. Converted to grayscale
3. Normalized using MNIST statistics
4. Converted to tensor format
Tensor Shape: [1, 1, 28, 28]


---

## Project Structure

```
digit-classifier/
│
├── model.py
├── gui_app.py
├── mnist_tiny_plus_quantized.pth
└── README.md
```
