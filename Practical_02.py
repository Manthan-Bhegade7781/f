
import numpy as np
import matplotlib.pyplot as plt
from torchvision.datasets import MNIST

# 1. Load MNIST dataset
train = MNIST("./data", train=True, download=True)
test = MNIST("./data", train=False, download=True)

X = train.data.numpy()[:10000].reshape(-1, 784)
X = X.astype(np.float32) / 255.0
Y = np.eye(10, dtype=np.float32)[train.targets.numpy()[:10000]]

X_test = test.data.numpy()[:2000].reshape(-1, 784)
X_test = X_test.astype(np.float32) / 255.0
y_test = test.targets.numpy()[:2000]

# 2. Softmax activation
def softmax(z):
    e = np.exp(z - np.max(z, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)

# 3. Forward propagation
def forward(X, P):
    Z1 = X @ P["W1"] + P["b1"]
    A1 = np.maximum(0, Z1)
    A2 = softmax(A1 @ P["W2"] + P["b2"])
    return A1, A2

# 4. Backpropagation
def backward(X, Y, A1, A2, P):
    n = len(X)

    d2 = A2 - Y
    d1 = (d2 @ P["W2"].T) * (A1 > 0)

    return {
        "W1": X.T @ d1 / n,
        "b1": np.mean(d1, axis=0),
        "W2": A1.T @ d2 / n,
        "b2": np.mean(d2, axis=0)
    }

# 5. Train using different optimizers
for name, lr in [("SGD", 0.1),
                 ("Momentum", 0.01),
                 ("Adam", 0.001)]:

    np.random.seed(42)

    # Initialize weights and biases
    P = {
        "W1": np.random.randn(784, 128).astype(np.float32)
              * np.sqrt(2 / 784),
        "b1": np.zeros(128, dtype=np.float32),
        "W2": np.random.randn(128, 10).astype(np.float32)
              * np.sqrt(2 / 128),
        "b2": np.zeros(10, dtype=np.float32)
    }

    m = {k: np.zeros_like(P[k]) for k in P}
    v = {k: np.zeros_like(P[k]) for k in P}

    losses = []
    t = 0

    # Training loop
    for epoch in range(5):

        idx = np.random.permutation(len(X))
        total_loss = 0

        for i in range(0, len(X), 128):

            batch = idx[i:i+128]
            xb, yb = X[batch], Y[batch]

            A1, A2 = forward(xb, P)
            G = backward(xb, yb, A1, A2, P)

            total_loss += -np.sum(yb * np.log(A2 + 1e-8))
            t += 1

            # Update parameters
            for k in P:

                if name == "SGD":
                    P[k] -= lr * G[k]

                elif name == "Momentum":
                    v[k] = 0.9 * v[k] + lr * G[k]
                    P[k] -= v[k]

                else:
                    m[k] = 0.9*m[k] + 0.1*G[k]
                    v[k] = 0.999*v[k] + 0.001*G[k]**2

                    mh = m[k] / (1 - 0.9**t)
                    vh = v[k] / (1 - 0.999**t)

                    P[k] -= lr * mh / (np.sqrt(vh) + 1e-8)

        loss = total_loss / len(X)
        losses.append(loss)

        print(name, "Epoch:", epoch+1,
              "Loss:", round(loss, 4))

    # Calculate testing accuracy
    _, pred = forward(X_test, P)
    acc = np.mean(np.argmax(pred, axis=1) == y_test)*100

    print(f"{name} Accuracy: {acc:.2f}%")

    plt.plot(range(1, 6), losses, label=name)

# 6. Display loss comparison
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Optimizer Comparison")
plt.legend()
plt.show()
