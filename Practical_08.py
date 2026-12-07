
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T
import matplotlib.pyplot as plt
import numpy as np

# 1. Load MNIST dataset
data = torchvision.datasets.MNIST(
    "./data", train=True, download=True,
    transform=T.ToTensor()
)

# Smaller dataset for fast execution
data = torch.utils.data.Subset(data, range(10000))

loader = torch.utils.data.DataLoader(
    data, batch_size=128, shuffle=True
)

# 2. Build VAE
class VAE(nn.Module):

    def __init__(self):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 256),
            nn.ReLU()
        )

        self.mu = nn.Linear(256, 2)
        self.lv = nn.Linear(256, 2)

        self.decoder = nn.Sequential(
            nn.Linear(2, 256),
            nn.ReLU(),
            nn.Linear(256, 784),
            nn.Sigmoid()
        )

    def forward(self, x):

        h = self.encoder(x)

        mu = self.mu(h)
        lv = self.lv(h)

        # Reparameterization trick
        std = torch.exp(0.5 * lv)
        z = mu + torch.randn_like(mu) * std

        return self.decoder(z), mu, lv

# 3. Training
model = VAE()

optimizer = torch.optim.Adam(
    model.parameters(), lr=0.001
)

for epoch in range(10):

    model.train()
    total_loss = 0

    for X, _ in loader:

        output, mu, lv = model(X)

        # Reconstruction loss
        bce = nn.functional.binary_cross_entropy(
            output, X.reshape(-1, 784),
            reduction="sum"
        )

        # KL Divergence loss
        kl = -0.5 * torch.sum(
            1 + lv - mu**2 - lv.exp()
        )

        loss = bce + kl

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print("Epoch:", epoch+1,
          "Loss:", total_loss / len(data))

# 4. Generate new random images
model.eval()

with torch.no_grad():

    z = torch.randn(10, 2)
    images = model.decoder(z).reshape(10, 28, 28)

plt.figure(figsize=(10, 2))

for i in range(10):
    plt.subplot(1, 10, i+1)
    plt.imshow(images[i].numpy(), cmap="gray")
    plt.axis("off")

plt.suptitle("Generated Images")

# 5. Visualize latent manifold
grid = np.linspace(-3, 3, 15)
canvas = np.zeros((420, 420))

with torch.no_grad():

    for i, y in enumerate(grid):
        for j, x in enumerate(grid):

            z = torch.tensor(
                [[x, y]], dtype=torch.float32
            )

            img = model.decoder(z).reshape(28, 28)

            canvas[i*28:(i+1)*28,
                   j*28:(j+1)*28] = img.numpy()

plt.figure(figsize=(7, 7))
plt.imshow(canvas, cmap="gray")
plt.title("VAE Latent Manifold")
plt.axis("off")

plt.show()
