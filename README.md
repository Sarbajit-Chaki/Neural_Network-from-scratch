# Neural Network from Scratch using NumPy

A complete implementation of a **single-neuron neural network (Logistic Regression)** built entirely from scratch using **Python and NumPy**, without relying on machine learning frameworks like TensorFlow or PyTorch for training.

The objective of this project is to deeply understand how neural networks learn by implementing **forward propagation, loss calculation, gradient descent, and weight updates manually**.

---

## Project Overview

Most deep learning libraries hide the mathematics behind simple API calls.

Instead of using:

```python
model.fit(X, y)
```

this project manually implements the entire learning process:

- Forward Propagation
- Sigmoid Activation Function
- Binary Cross-Entropy Loss
- Gradient Calculation
- Gradient Descent
- Weight & Bias Updates
- Prediction

Finally, the implementation is compared against TensorFlow to verify that the learned parameters closely match those obtained using a production-grade deep learning framework.

---

## Mathematical Foundation

### Forward Propagation

Weighted Sum

```
z = w₁x₁ + w₂x₂ + ... + b
```

Sigmoid Activation

```
σ(z) = 1 / (1 + e⁻ᶻ)
```

Prediction

```
ŷ = σ(z)
```

---

### Binary Cross-Entropy Loss

```
Loss = -(1/n) Σ [y log(ŷ) + (1-y) log(1-ŷ)]
```

---

### Gradient Computation

Weight Gradient

```
dw = (1/n) Xᵀ(ŷ − y)
```

Bias Gradient

```
db = (1/n) Σ(ŷ − y)
```

---

### Gradient Descent Update

```
w = w − αdw
```

```
b = b − αdb
```

where

- α = Learning Rate

---

## Features

- Implemented entirely using **NumPy**
- No TensorFlow or PyTorch used for training
- Manual implementation of Gradient Descent
- Manual weight and bias optimization
- Binary Cross-Entropy Loss
- Sigmoid activation
- Loss visualization over epochs
- Custom Neural Network class
- Comparison with TensorFlow implementation

---

## Learning Process

The model starts with randomly initialized parameters:

```
Weights = 1
Bias = 0
```

For every epoch:

1. Compute weighted sum
2. Apply sigmoid activation
3. Calculate prediction
4. Compute Binary Cross-Entropy Loss
5. Calculate gradients
6. Update weights and bias
7. Repeat until convergence

---

## Results

The custom implementation successfully converges to nearly the same parameters learned by TensorFlow.

Example comparison:

| Parameter | TensorFlow | Custom Implementation |
|-----------|-----------:|----------------------:|
| Weight 1 | ~5.02 | ~5.00 |
| Weight 2 | ~1.20 | ~1.23 |
| Bias | ~-2.77 | ~-2.79 |

This demonstrates that the manual implementation correctly reproduces the learning behavior of a standard neural network optimizer.

---

## Loss Curve

The training loss decreases steadily over epochs, demonstrating successful optimization using Gradient Descent.

![Training Loss Curve](loss-curve.png)

---

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- TensorFlow (Only for comparison)

---

## Why This Project?

The purpose of this project is educational rather than achieving state-of-the-art accuracy.

By implementing every mathematical step manually, this project provides a deeper understanding of how neural networks actually learn, making concepts like gradient descent, weight updates, and backpropagation much easier to understand before using high-level deep learning frameworks.
