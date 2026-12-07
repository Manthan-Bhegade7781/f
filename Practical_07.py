
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits

# 1. Load dataset
data = load_digits()

X = torch.tensor(data.data / 16, dtype=torch.float32)
y = data.target

# 2. Encoder
encoder = nn.Sequential(
    nn.Linear(64, 32),
    nn.ReLU(),
    nn.Linear(32, 2)
)

# 3. Decoder
decoder = nn.Sequential(
    nn.Linear(2, 32),
    nn.ReLU(),
    nn.Linear(32, 64),
    nn.Sigmoid()
)

# 4. Autoencoder
model = nn.Sequential(encoder, decoder)

criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.003)

# 5. Training
for epoch in range(200):
    optimizer.zero_grad()

    output = model(X)
    loss = criterion(output, X)

    loss.backward()
    optimizer.step()

    if (epoch+1) % 20 == 0:
        print("Epoch:", epoch+1, "Loss:", loss.item())

# 6. Extract latent space
with torch.no_grad():
    z = encoder(X).numpy()

# 7. Visualization
plt.scatter(z[:, 0], z[:, 1], c=y, cmap="tab10", s=5)
plt.colorbar(ticks=range(10))
plt.title("2D Latent Space")
plt.xlabel("Latent Dimension 1")
plt.ylabel("Latent Dimension 2")
plt.show()
