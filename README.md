This project is a very simple neural network built from scratch in Python.  
It implements a single neuron trained using gradient descent on a small synthetic dataset.

## Overview
- Generates random 2D points `(x1, x2)`
- Assigns labels based on whether `x1 + x2 > 0`
- Uses a sigmoid activation function
- Trains weights and bias using gradient descent
- Visualizes the decision boundary and probability surface

This project is meant for learning purposes and avoids using machine learning libraries like PyTorch or TensorFlow.

## How It Works
- The model computes:  
  `z = w1*x1 + w2*x2 + b`
- Applies a sigmoid function to produce a probability
- Updates weights and bias based on prediction error
- Repeats for multiple training epochs

## Requirements
- Python 3
- NumPy
- Matplotlib

Install dependencies:
```bash
pip install numpy matplotlib