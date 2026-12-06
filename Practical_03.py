
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
import time

# 1. Generate dataset
X, y = make_moons(n_samples=400, noise=0.2, random_state=42)
y = y.reshape(-1, 1)

# 2. Activation functions
def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

acts = {
    "Sigmoid": (
        sigmoid,
        lambda a: a * (1-a)
    ),
    "Tanh": (
        np.tanh,
        lambda a: 1-a**2
    ),
    "ReLU": (
        lambda z: np.maximum(0, z),
        lambda a: (a > 0).astype(float)
    ),
    "Leaky ReLU": (
        lambda z: np.maximum(0.01*z, z),
        lambda a: np.where(a > 0, 1, 0.01)
    )
}

# 3. Loss function
def loss(p):
    return -np.mean(y*np.log(p+1e-8)
           + (1-y)*np.log(1-p+1e-8))

# 4. Train MLP
def train(name):
    act, derivative = acts[name]

    np.random.seed(42)
    W1 = np.random.randn(2, 16)
    b1 = np.zeros((1, 16))

    W2 = np.random.randn(16, 1)*np.sqrt(2/16)
    b2 = np.zeros((1, 1))

    losses = []

    for i in range(300):

        # Forward propagation
        A1 = act(X @ W1 + b1)
        A2 = sigmoid(A1 @ W2 + b2)

        losses.append(loss(A2))

        # Backpropagation
        d2 = A2 - y
        d1 = (d2 @ W2.T)*derivative(A1)

        # Update weights and biases
        W2 -= 0.05*(A1.T @ d2)/len(X)
        b2 -= 0.05*np.mean(d2, axis=0)

        W1 -= 0.05*(X.T @ d1)/len(X)
        b1 -= 0.05*np.mean(d1, axis=0)

    return losses

# 5. Compare convergence and training time
plt.figure()

for name in acts:
    start = time.perf_counter()
    losses = train(name)
    end = time.perf_counter()

    print(name)
    print("Final Loss:", round(losses[-1], 4))
    print("Training Time:", round(end-start, 4), "seconds")

    plt.plot(range(1, 301), losses, label=name)

plt.title("Activation Function Comparison")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()

# 6. Visualize 3D loss landscape
def plot_surface(name):

    act = acts[name][0]

    np.random.seed(42)
    W1 = np.random.randn(2, 16)
    W2 = np.random.randn(16, 1)*np.sqrt(2/16)

    v1 = np.random.randn(2, 16)
    v2 = np.random.randn(2, 16)

    grid = np.linspace(-3, 3, 30)
    A, B = np.meshgrid(grid, grid)
    Z = np.zeros_like(A)

    for i in range(30):
        for j in range(30):

            W = W1 + A[i,j]*v1 + B[i,j]*v2

            A1 = act(X @ W)
            A2 = sigmoid(A1 @ W2)

            Z[i,j] = loss(A2)

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")

    ax.plot_surface(A, B, Z, cmap="viridis")

    ax.set_xlabel("Weight Direction 1")
    ax.set_ylabel("Weight Direction 2")
    ax.set_zlabel("Loss")
    ax.set_title("Loss Surface: " + name)

plot_surface("Sigmoid")
plot_surface("ReLU")

plt.show()
