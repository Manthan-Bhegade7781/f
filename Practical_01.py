
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons

# 1. Generate dataset
X, y = make_moons(n_samples=300, noise=0.2, random_state=42)
y = y.reshape(-1, 1)

# 2. Activation function
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# 3. Decision boundary function
def plot(predict, title):
    xx, yy = np.meshgrid(
        np.linspace(-2, 3, 200),
        np.linspace(-1.5, 2, 200)
    )

    Z = predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    plt.contourf(xx, yy, Z, alpha=0.3, cmap='coolwarm')
    plt.scatter(X[:, 0], X[:, 1], c=y.ravel(), cmap='coolwarm')
    plt.title(title)
    plt.show()

# 4. Single-layer perceptron
w = np.zeros((2, 1))
b = 0.0

for i in range(1000):
    output = sigmoid(X @ w + b)
    error = output - y

    w -= 0.1 * (X.T @ error) / len(X)
    b -= 0.1 * np.mean(error)

def perceptron(X):
    return (sigmoid(X @ w + b) >= 0.5).astype(int)

plot(perceptron, "Perceptron")

# 5. Two-layer MLP
np.random.seed(42)

W1 = np.random.randn(2, 8) * 0.1
b1 = np.zeros((1, 8))

W2 = np.random.randn(8, 1) * 0.1
b2 = np.zeros((1, 1))

for i in range(3000):

    # Forward propagation
    A1 = np.tanh(X @ W1 + b1)
    A2 = sigmoid(A1 @ W2 + b2)

    # Backpropagation
    d2 = A2 - y
    d1 = (d2 @ W2.T) * (1 - A1**2)

    # Update weights and biases
    W2 -= 0.1 * (A1.T @ d2) / len(X)
    b2 -= 0.1 * np.mean(d2, axis=0)

    W1 -= 0.1 * (X.T @ d1) / len(X)
    b1 -= 0.1 * np.mean(d1, axis=0)

def mlp(X):
    A1 = np.tanh(X @ W1 + b1)
    return (sigmoid(A1 @ W2 + b2) >= 0.5).astype(int)

plot(mlp, "Two Layer MLP")
